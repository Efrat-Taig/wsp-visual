> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `mrg-r05`

Part 2: merge. Status: **COMPLETE**; 5 code blocks, 6 turns; 2026-11-24T12:17:42Z to 2026-11-24T12:21:21Z (UTC).

Pre-registration: [`data/preregistrations/merge_PREREG.md`](../preregistrations/merge_PREREG.md). Results: [`data/results/merge_results.md`](../results/merge_results.md). Full logs: `logs/mrg-r05/` in the dataset release (see `ARTIFACTS.md`).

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
from collections import defaultdict

keys = sorted(k for k in W if k.endswith("lora_A.weight"))
print("Number of pairs:", len(keys))
print("Example keys:", keys[:3])
rows = []
for k in keys:
    a = W[k].astype(np.float64)
    b = W[k.replace("lora_A.weight", "lora_B.weight")].astype(np.float64)
    _, ra = np.linalg.qr(a.T, mode="reduced")
    _, rb = np.linalg.qr(b, mode="reduced")
    s = np.linalg.svd(rb @ ra.T, compute_uv=False)
    parts = k.split(".")
    block = int(parts[parts.index("blocks")+1])
    attn = next(x for x in parts if x in ("attn1","attn2"))
    proj = next(x for x in parts if x in ("to_q","to_k","to_v","to_out"))
    rows.append((block, attn, proj, s))
np.savez("/work/scratch/spectra.npz",
         labels=np.array([(r[0],r[1],r[2]) for r in rows], dtype=str),
         spectra=np.array([r[3] for r in rows]))
for attn in ("attn1", "attn2"):
    for proj in ("to_q","to_k","to_v","to_out"):
        ss = np.array([r[3] for r in rows if r[1:3] == (attn,proj)])
        p = ss**2 / (ss**2).sum(axis=1,keepdims=True)
        er = np.exp(-(p*np.log(p+1e-300)).sum(axis=1))
        print("\n", attn, proj)
        print("Frobenius norm min/median/max:", np.round(np.percentile(np.linalg.norm(ss,axis=1),[0,50,100]),5))
        print("Median spectrum / s1:", np.round(np.median(ss/ss[:,0,None],axis=0),4))
        print("Energy effective rank min/median/max:", np.round(np.percentile(er,[0,50,100]),3))
        print("Median adjacent ratios:", np.round(np.median(ss[:,:-1]/ss[:,1:],axis=0),3))
print("\nPer block: Frobenius norm, s1/s2, s8/s9, s16/s1")
for block in range(30):
    print(block, " ".join(
        f"{a}.{p}: {np.linalg.norm(s):.3f},{s[0]/s[1]:.2f},{s[7]/s[8]:.2f},{s[-1]/s[0]:.3f}"
        for i,a,p,s in sorted(rows,key=lambda r:(r[0],r[1],r[2])) if i==block))
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Number of pairs: 240
Example keys: ['lora/transformer.blocks.0.attn1.to_k.lora_A.weight', 'lora/transformer.blocks.0.attn1.to_out.0.lora_A.weight', 'lora/transformer.blocks.0.attn1.to_q.lora_A.weight']

 attn1 to_q
Frobenius norm min/median/max: [0.3058 0.402  1.19  ]
Median spectrum / s1: [1.     0.5958 0.4126 0.3625 0.293  0.2549 0.2264 0.1965 0.1792 0.1715 0.1562 0.1416 0.1364 0.1304 0.1136 0.1007]
Energy effective rank min/median/max: [ 1.1    6.076 10.296]
Median adjacent ratios: [1.679 1.437 1.229 1.183 1.169 1.138 1.089 1.079 1.091 1.064 1.084 1.07  1.076 1.092 1.1  ]

 attn1 to_k
Frobenius norm min/median/max: [0.304  0.3757 1.0435]
Median spectrum / s1: [1.     0.6674 0.5059 0.4143 0.356  0.3163 0.2852 0.2695 0.2407 0.2233 0.2073 0.1932 0.1838 0.1727 0.1579 0.1462]
Energy effective rank min/median/max: [ 1.254  7.86  11.053]
Median adjacent ratios: [1.498 1.281 1.184 1.174 1.114 1.099 1.075 1.087 1.076 1.067 1.062 1.063 1.064 1.108 1.092]

 attn1 to_v
Frobenius norm min/median/max: [0.3025 0.3542 0.8074]
Median spectrum / s1: [1.     0.5543 0.3695 0.2333 0.1816 0.1551 0.1331 0.1128 0.1023 0.0924 0.0864 0.0797 0.0739 0.0676 0.0639 0.0559]
Energy effective rank min/median/max: [1.226 3.961 8.402]
Median adjacent ratios: [1.806 1.44  1.436 1.324 1.166 1.133 1.118 1.096 1.089 1.086 1.072 1.102 1.103 1.089 1.131]

 attn1 to_out
Frobenius norm min/median/max: [0.2995 0.399  1.1954]
Median spectrum / s1: [1.     0.5401 0.374  0.2414 0.204  0.1639 0.1468 0.128  0.1175 0.1073 0.0976 0.0851 0.0822 0.0739 0.0676 0.0586]
Energy effective rank min/median/max: [1.039 4.139 6.838]
Median adjacent ratios: [1.853 1.599 1.432 1.178 1.18  1.131 1.118 1.106 1.09  1.093 1.109 1.098 1.079 1.089 1.116]

 attn2 to_q
Frobenius norm min/median/max: [0.2693 0.4396 0.7747]
Median spectrum / s1: [1.     0.3339 0.1607 0.1293 0.1068 0.0841 0.0737 0.0628 0.0511 0.0436 0.0409 0.0352 0.0299 0.0261 0.0224 0.0193]
Energy effective rank min/median/max: [1.086 2.044 5.599]
Median adjacent ratios: [2.995 1.86  1.372 1.196 1.181 1.183 1.156 1.149 1.113 1.111 1.132 1.141 1.105 1.135 1.17 ]

 attn2 to_k
Frobenius norm min/median/max: [0.266  0.4572 0.8803]
Median spectrum / s1: [1.     0.4119 0.2599 0.1681 0.1366 0.1144 0.0935 0.0834 0.0717 0.0654 0.0611 0.0553 0.05   0.0466 0.0417 0.0391]
Energy effective rank min/median/max: [1.206 2.69  7.294]
Median adjacent ratios: [2.428 1.583 1.377 1.21  1.2   1.149 1.139 1.126 1.081 1.09  1.124 1.086 1.083 1.099 1.115]

 attn2 to_v
Frobenius norm min/median/max: [0.3682 0.6511 1.6818]
Median spectrum / s1: [1.     0.2775 0.1043 0.0699 0.0545 0.0474 0.0391 0.0351 0.0316 0.0276 0.0239 0.0223 0.0186 0.017  0.016  0.0139]
Energy effective rank min/median/max: [1.043 1.589 3.492]
Median adjacent ratios: [3.616 1.849 1.528 1.269 1.171 1.206 1.111 1.106 1.123 1.129 1.103 1.103 1.091 1.121 1.163]

 attn2 to_out
Frobenius norm min/median/max: [0.2827 0.4623 1.477 ]
Median spectrum / s1: [1.     0.3982 0.2441 0.1713 0.1371 0.1068 0.0895 0.0846 0.074  0.0666 0.0603 0.0548 0.0504 0.0407 0.0375 0.034 ]
Energy effective rank min/median/max: [1.123 2.578 5.667]
Median adjacent ratios: [2.514 1.529 1.495 1.276 1.222 1.169 1.114 1.114 1.113 1.11  1.11  1.099 1.094 1.143 1.162]

Per block: Frobenius norm, s1/s2, s8/s9, s16/s1
0 attn1.to_k: 0.304,2.17,1.08,0.067 attn1.to_out: 1.195,19.36,1.28,0.004 attn1.to_q: 0.576,4.72,1.05,0.017 attn1.to_v: 0.341,4.38,1.34,0.006 attn2.to_k: 0.319,1.19,1.16,0.077 attn2.to_out: 0.331,3.15,1.39,0.007 attn2.to_q: 0.369,1.87,1.23,0.009 attn2.to_v: 0.402,2.08,1.10,0.041
1 attn1.to_k: 0.322,2.20,1.25,0.073 attn1.to_out: 0.709,10.68,1.15,0.015 attn1.to_q: 0.484,3.28,1.09,0.030 attn1.to_v: 0.807,5.52,1.12,0.006 attn2.to_k: 0.317,1.79,1.19,0.080 attn2.to_out: 0.336,1.11,1.26,0.067 attn2.to_q: 0.305,3.04,1.21,0.026 attn2.to_v: 0.511,1.55,1.12,0.012
2 attn1.to_k: 0.312,2.07,1.14,0.072 attn1.to_out: 0.300,1.16,1.12,0.120 attn1.to_q: 0.373,2.18,1.08,0.052 attn1.to_v: 0.305,1.75,1.08,0.061 attn2.to_k: 0.460,1.99,1.17,0.042 attn2.to_out: 0.283,1.58,1.13,0.067 attn2.to_q: 0.505,6.21,1.12,0.019 attn2.to_v: 0.384,1.93,1.02,0.025
3 attn1.to_k: 0.384,1.98,1.10,0.073 attn1.to_out: 0.358,1.39,1.02,0.091 attn1.to_q: 0.417,2.08,1.06,0.079 attn1.to_v: 0.342,1.69,1.15,0.080 attn2.to_k: 0.364,3.40,1.10,0.051 attn2.to_out: 0.359,1.55,1.03,0.068 attn2.to_q: 0.300,2.07,1.05,0.040 attn2.to_v: 0.368,1.52,1.11,0.042
4 attn1.to_k: 0.342,1.35,1.21,0.151 attn1.to_out: 0.372,1.95,1.03,0.073 attn1.to_q: 0.384,1.51,1.11,0.081 attn1.to_v: 0.371,1.72,1.04,0.055 attn2.to_k: 0.423,3.84,1.24,0.045 attn2.to_out: 0.370,3.21,1.04,0.038 attn2.to_q: 0.381,2.95,1.05,0.037 attn2.to_v: 0.542,3.83,1.06,0.014
5 attn1.to_k: 0.340,1.94,1.09,0.121 attn1.to_out: 0.354,1.10,1.03,0.112 attn1.to_q: 0.393,1.88,1.08,0.079 attn1.to_v: 0.336,1.64,1.12,0.056 attn2.to_k: 0.266,1.29,1.06,0.105 attn2.to_out: 0.370,2.74,1.29,0.035 attn2.to_q: 0.269,1.85,1.10,0.082 attn2.to_v: 0.658,6.37,1.08,0.014
6 attn1.to_k: 0.305,1.05,1.08,0.268 attn1.to_out: 0.344,1.27,1.16,0.073 attn1.to_q: 0.306,1.16,1.14,0.204 attn1.to_v: 0.313,1.56,1.05,0.057 attn2.to_k: 0.363,2.32,1.04,0.056 attn2.to_out: 0.334,2.36,1.13,0.051 attn2.to_q: 0.313,2.79,1.13,0.050 attn2.to_v: 0.401,3.40,1.14,0.028
7 attn1.to_k: 0.332,1.47,1.17,0.156 attn1.to_out: 0.363,1.37,1.01,0.084 attn1.to_q: 0.328,1.64,1.05,0.134 attn1.to_v: 0.324,1.15,1.02,0.081 attn2.to_k: 0.295,1.80,1.20,0.077 attn2.to_out: 0.371,2.20,1.04,0.034 attn2.to_q: 0.433,4.52,1.13,0.039 attn2.to_v: 0.426,3.14,1.09,0.026
8 attn1.to_k: 0.348,1.18,1.06,0.146 attn1.to_out: 0.389,1.18,1.17,0.075 attn1.to_q: 0.352,1.09,1.03,0.131 attn1.to_v: 0.338,2.05,1.18,0.040 attn2.to_k: 0.470,2.45,1.07,0.027 attn2.to_out: 0.400,1.57,1.07,0.037 attn2.to_q: 0.447,4.30,1.09,0.021 attn2.to_v: 0.720,6.25,1.03,0.015
9 attn1.to_k: 0.319,1.40,1.10,0.151 attn1.to_out: 0.410,2.04,1.05,0.057 attn1.to_q: 0.361,2.02,1.08,0.103 attn1.to_v: 0.338,1.67,1.15,0.047 attn2.to_k: 0.484,5.20,1.08,0.030 attn2.to_out: 0.392,1.54,1.12,0.040 attn2.to_q: 0.351,2.29,1.13,0.048 attn2.to_v: 0.562,2.44,1.11,0.019
10 attn1.to_k: 0.360,2.18,1.11,0.115 attn1.to_out: 0.446,2.64,1.18,0.036 attn1.to_q: 0.322,1.43,1.10,0.138 attn1.to_v: 0.357,1.34,1.12,0.056 attn2.to_k: 0.477,2.59,1.21,0.034 attn2.to_out: 0.488,1.92,1.08,0.041 attn2.to_q: 0.491,6.78,1.17,0.018 attn2.to_v: 0.711,6.49,1.36,0.013
11 attn1.to_k: 0.341,1.08,1.14,0.204 attn1.to_out: 0.440,1.31,1.14,0.057 attn1.to_q: 0.351,1.68,1.11,0.133 attn1.to_v: 0.349,1.39,1.10,0.075 attn2.to_k: 0.681,4.57,1.14,0.019 attn2.to_out: 0.419,2.29,1.24,0.037 attn2.to_q: 0.520,6.03,1.22,0.019 attn2.to_v: 0.879,8.03,1.06,0.010
12 attn1.to_k: 0.373,1.53,1.17,0.147 attn1.to_out: 0.418,1.46,1.15,0.060 attn1.to_q: 0.401,1.53,1.13,0.124 attn1.to_v: 0.340,1.86,1.09,0.067 attn2.to_k: 0.455,2.03,1.13,0.044 attn2.to_out: 0.472,2.95,1.25,0.036 attn2.to_q: 0.418,3.53,1.28,0.026 attn2.to_v: 0.644,2.83,1.42,0.017
13 attn1.to_k: 0.378,1.65,1.04,0.157 attn1.to_out: 0.379,1.33,1.13,0.073 attn1.to_q: 0.378,1.67,1.07,0.110 attn1.to_v: 0.377,1.72,1.08,0.061 attn2.to_k: 0.656,4.35,1.27,0.017 attn2.to_out: 0.522,3.06,1.02,0.033 attn2.to_q: 0.454,3.79,1.18,0.021 attn2.to_v: 1.086,6.75,1.22,0.009
14 attn1.to_k: 0.390,1.09,1.12,0.174 attn1.to_out: 0.432,1.38,1.09,0.075 attn1.to_q: 0.407,1.43,1.07,0.105 attn1.to_v: 0.398,1.95,1.09,0.050 attn2.to_k: 0.683,2.82,1.31,0.022 attn2.to_out: 0.725,1.55,1.14,0.026 attn2.to_q: 0.669,6.73,1.21,0.013 attn2.to_v: 1.596,7.06,1.09,0.005
15 attn1.to_k: 0.505,1.41,1.05,0.145 attn1.to_out: 0.389,1.92,1.08,0.053 attn1.to_q: 0.485,1.43,1.12,0.099 attn1.to_v: 0.398,1.57,1.13,0.063 attn2.to_k: 0.635,1.61,1.07,0.020 attn2.to_out: 0.870,3.27,1.03,0.016 attn2.to_q: 0.544,4.15,1.08,0.013 attn2.to_v: 0.937,2.50,1.07,0.010
16 attn1.to_k: 0.408,1.36,1.14,0.204 attn1.to_out: 0.436,1.50,1.09,0.087 attn1.to_q: 0.428,1.69,1.04,0.139 attn1.to_v: 0.352,1.34,1.02,0.143 attn2.to_k: 0.880,8.03,1.10,0.014 attn2.to_out: 0.504,2.76,1.08,0.034 attn2.to_q: 0.590,8.88,1.14,0.018 attn2.to_v: 1.057,6.88,1.06,0.008
17 attn1.to_k: 0.397,1.50,1.08,0.158 attn1.to_out: 0.399,1.46,1.07,0.076 attn1.to_q: 0.409,1.29,1.04,0.127 attn1.to_v: 0.326,2.10,1.16,0.056 attn2.to_k: 0.443,2.19,1.06,0.043 attn2.to_out: 0.375,1.09,1.07,0.083 attn2.to_q: 0.411,2.58,1.05,0.039 attn2.to_v: 0.576,1.85,1.12,0.020
18 attn1.to_k: 0.352,1.48,1.04,0.179 attn1.to_out: 0.376,1.35,1.12,0.060 attn1.to_q: 0.334,1.11,1.07,0.212 attn1.to_v: 0.372,2.64,1.06,0.051 attn2.to_k: 0.424,1.75,1.08,0.043 attn2.to_out: 0.522,3.89,1.18,0.022 attn2.to_q: 0.422,1.69,1.71,0.022 attn2.to_v: 0.681,5.18,1.08,0.013
19 attn1.to_k: 0.354,1.23,1.05,0.192 attn1.to_out: 0.372,3.16,1.01,0.051 attn1.to_q: 0.362,1.45,1.09,0.160 attn1.to_v: 0.347,1.94,1.16,0.073 attn2.to_k: 0.377,3.59,1.18,0.039 attn2.to_out: 0.343,1.22,1.17,0.057 attn2.to_q: 0.392,4.02,1.35,0.014 attn2.to_v: 0.432,6.35,1.14,0.015
20 attn1.to_k: 0.339,1.32,1.04,0.157 attn1.to_out: 0.342,1.80,1.04,0.054 attn1.to_q: 0.352,1.45,1.13,0.134 attn1.to_v: 0.321,1.38,1.13,0.077 attn2.to_k: 0.598,4.04,1.20,0.020 attn2.to_out: 1.477,9.30,1.09,0.006 attn2.to_q: 0.469,2.88,1.18,0.013 attn2.to_v: 0.984,7.40,1.00,0.009
21 attn1.to_k: 0.394,1.63,1.21,0.144 attn1.to_out: 0.346,2.03,1.11,0.079 attn1.to_q: 0.391,1.84,1.05,0.066 attn1.to_v: 0.303,2.37,1.05,0.058 attn2.to_k: 0.447,1.98,1.08,0.048 attn2.to_out: 0.857,1.18,1.08,0.021 attn2.to_q: 0.624,2.33,1.16,0.019 attn2.to_v: 0.980,7.94,1.24,0.008
22 attn1.to_k: 0.392,1.27,1.05,0.176 attn1.to_out: 0.399,1.91,1.07,0.046 attn1.to_q: 0.431,1.37,1.02,0.096 attn1.to_v: 0.357,1.39,1.08,0.047 attn2.to_k: 0.425,1.51,1.06,0.051 attn2.to_out: 0.414,2.43,1.10,0.025 attn2.to_q: 0.371,1.46,1.14,0.030 attn2.to_v: 0.576,2.31,1.23,0.014
23 attn1.to_k: 0.391,1.70,1.03,0.124 attn1.to_out: 0.383,1.56,1.10,0.061 attn1.to_q: 0.403,1.53,1.16,0.109 attn1.to_v: 0.359,2.24,1.07,0.052 attn2.to_k: 0.375,2.41,1.08,0.039 attn2.to_out: 0.453,3.49,1.06,0.034 attn2.to_q: 0.366,2.14,1.21,0.018 attn2.to_v: 0.490,3.07,1.18,0.020
24 attn1.to_k: 0.651,4.30,1.08,0.055 attn1.to_out: 0.426,2.78,1.15,0.037 attn1.to_q: 0.484,5.43,1.08,0.046 attn1.to_v: 0.360,1.54,1.11,0.074 attn2.to_k: 0.437,3.53,1.08,0.027 attn2.to_out: 0.694,2.77,1.12,0.015 attn2.to_q: 0.472,2.16,1.33,0.012 attn2.to_v: 0.459,2.09,1.13,0.022
25 attn1.to_k: 0.397,1.38,1.23,0.171 attn1.to_out: 0.515,2.10,1.17,0.028 attn1.to_q: 0.473,2.05,1.15,0.055 attn1.to_v: 0.382,3.27,1.08,0.037 attn2.to_k: 0.552,7.71,1.17,0.016 attn2.to_out: 0.485,3.12,1.16,0.016 attn2.to_q: 0.509,6.24,1.13,0.010 attn2.to_v: 0.549,2.99,1.00,0.022
26 attn1.to_k: 0.395,1.70,1.12,0.136 attn1.to_out: 0.577,4.84,1.19,0.014 attn1.to_q: 0.470,2.00,1.14,0.049 attn1.to_v: 0.526,3.65,1.03,0.020 attn2.to_k: 0.462,1.73,1.20,0.040 attn2.to_out: 1.124,2.94,1.22,0.008 attn2.to_q: 0.395,1.30,1.12,0.029 attn2.to_v: 1.682,19.00,1.10,0.004
27 attn1.to_k: 0.645,1.50,1.07,0.062 attn1.to_out: 0.615,5.10,1.07,0.015 attn1.to_q: 0.721,4.51,1.05,0.016 attn1.to_v: 0.443,2.89,1.02,0.025 attn2.to_k: 0.628,3.48,1.18,0.015 attn2.to_out: 0.880,1.99,1.11,0.007 attn2.to_q: 0.478,9.85,1.04,0.006 attn2.to_v: 1.034,1.53,1.10,0.012
28 attn1.to_k: 0.731,3.47,1.05,0.036 attn1.to_out: 0.833,10.63,1.04,0.009 attn1.to_q: 0.926,1.83,1.14,0.020 attn1.to_v: 0.568,5.60,1.15,0.021 attn2.to_k: 0.687,2.29,1.10,0.028 attn2.to_out: 0.857,2.98,1.11,0.015 attn2.to_q: 0.601,2.00,1.27,0.017 attn2.to_v: 1.578,6.20,1.14,0.007
29 attn1.to_k: 1.044,8.81,1.04,0.016 attn1.to_out: 0.825,5.72,1.14,0.011 attn1.to_q: 1.190,12.50,1.01,0.009 attn1.to_v: 0.601,5.91,1.10,0.019 attn2.to_k: 0.606,3.77,1.12,0.017 attn2.to_out: 0.682,2.60,1.43,0.007 attn2.to_q: 0.775,12.78,1.19,0.006 attn2.to_v: 1.084,7.56,1.20,0.010

```
````

## Astra, reply 2

```python
import numpy as np
from collections import defaultdict
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits

with threadpool_limits(limits=4):
    groups = defaultdict(list)
    for k in sorted(W):
        if not k.endswith("lora_A.weight"):
            continue
        parts = k.split(".")
        attn = next(x for x in parts if x in ("attn1","attn2"))
        proj = next(x for x in parts if x in ("to_q","to_k","to_v","to_out"))
        block = int(parts[parts.index("blocks")+1])
        a = W[k].astype(np.float64)
        b = W[k.replace("lora_A.weight","lora_B.weight")].astype(np.float64)
        qa, ra = np.linalg.qr(a.T,mode="reduced")
        qb, rb = np.linalg.qr(b,mode="reduced")
        u,s,vt = np.linalg.svd(rb @ ra.T,full_matrices=False)
        groups[(attn,proj)].append((block,qb@u,s,qa@vt.T))
    for key, entries in sorted(groups.items()):
        entries.sort(key=lambda x:x[0])
        print("\nGROUP",key)
        for side, idx in (("input",3),("output",1)):
            tops=np.stack([x[idx][:,0] for x in entries])
            cosine=np.abs(tops@tops.T)
            off=cosine[np.triu_indices(30,1)]
            print(side, "top-vector absolute cosine p10/median/p90:",
                  np.round(np.percentile(off,[10,50,90]),4))
            cov=sum((x[idx]*(x[2]**2/np.sum(x[2]**2))[None,:])@x[idx].T for x in entries)/30
            ev,vec=eigh(cov,subset_by_index=(1536-12,1535))
            ev=ev[::-1]
            print(side,"normalized aggregate energy top12:",np.round(ev,5),
                  "top1/top2:",round(ev[0]/ev[1],3))
    # Analyze shared text-input directions, with equal weight per projection.
    entries=groups[("attn2","to_k")]+groups[("attn2","to_v")]
    cov=sum((x[3]*(x[2]**2/np.sum(x[2]**2))[None,:])@x[3].T for x in entries)/len(entries)
    ev,vec=eigh(cov)
    order=np.argsort(ev)[::-1]
    ev=ev[order]; vec=vec[:,order]
    print("\nCombined cross-K/V input covariance top20:",np.round(ev[:20],6))
    print("Combined effective rank:",np.exp(-np.sum(ev[ev>0]*np.log(ev[ev>0]))))
    print("Per-block cross-V top input-vector coordinates in aggregate top4 (sign aligned):")
    for block,u,s,v in sorted(groups[("attn2","to_v")]):
        c=v[:,0]@vec[:,:4]
        if c[0]<0:c=-c
        print(block,np.round(c,4),"energy top1/top2:",np.round(s[:2]**2/np.sum(s*s),4))
    np.savez("/work/scratch/text_cov.npz",eigenvalues=ev,eigenvectors=vec)
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```

GROUP ('attn1', 'to_k')
input top-vector absolute cosine p10/median/p90: [0.0042 0.0255 0.0722]
input normalized aggregate energy top12: [0.0464 0.0301 0.0284 0.0223 0.0206 0.0198 0.0192 0.0184 0.0176 0.0172 0.0157 0.0152] top1/top2: 1.539
output top-vector absolute cosine p10/median/p90: [0.0038 0.0152 0.0385]
output normalized aggregate energy top12: [0.0333 0.0285 0.0283 0.0229 0.0217 0.0204 0.0203 0.0196 0.0169 0.0163 0.0154 0.0149] top1/top2: 1.17

GROUP ('attn1', 'to_out')
input top-vector absolute cosine p10/median/p90: [0.0039 0.0176 0.0431]
input normalized aggregate energy top12: [0.0363 0.0348 0.0346 0.0326 0.0316 0.03   0.0271 0.0267 0.0253 0.025  0.0233 0.0221] top1/top2: 1.043
output top-vector absolute cosine p10/median/p90: [0.017  0.0753 0.2238]
output normalized aggregate energy top12: [0.089  0.05   0.0481 0.0414 0.0367 0.0316 0.0293 0.0266 0.0254 0.0232 0.0211 0.0199] top1/top2: 1.78

GROUP ('attn1', 'to_q')
input top-vector absolute cosine p10/median/p90: [0.006  0.0335 0.0928]
input normalized aggregate energy top12: [0.0492 0.0395 0.033  0.0303 0.0279 0.0257 0.0231 0.022  0.0213 0.0194 0.019  0.0182] top1/top2: 1.246
output top-vector absolute cosine p10/median/p90: [0.0029 0.0177 0.0436]
output normalized aggregate energy top12: [0.0353 0.0323 0.0321 0.0294 0.0282 0.0249 0.0234 0.0225 0.0219 0.0211 0.0207 0.0189] top1/top2: 1.092

GROUP ('attn1', 'to_v')
input top-vector absolute cosine p10/median/p90: [0.0077 0.042  0.1115]
input normalized aggregate energy top12: [0.0619 0.0414 0.0377 0.0311 0.0283 0.0275 0.0267 0.0254 0.0244 0.0242 0.0221 0.0211] top1/top2: 1.495
output top-vector absolute cosine p10/median/p90: [0.0029 0.0168 0.0408]
output normalized aggregate energy top12: [0.0345 0.0339 0.0319 0.031  0.0302 0.0286 0.0281 0.0259 0.0247 0.0238 0.0227 0.0223] top1/top2: 1.019

GROUP ('attn2', 'to_k')
input top-vector absolute cosine p10/median/p90: [0.0276 0.1437 0.4301]
input normalized aggregate energy top12: [0.181  0.1176 0.0646 0.0556 0.0219 0.0203 0.0194 0.0191 0.0175 0.0168 0.016  0.015 ] top1/top2: 1.539
output top-vector absolute cosine p10/median/p90: [0.0044 0.0165 0.044 ]
output normalized aggregate energy top12: [0.0366 0.0343 0.034  0.0328 0.0322 0.0315 0.0307 0.0302 0.0289 0.0279 0.0272 0.027 ] top1/top2: 1.066

GROUP ('attn2', 'to_out')
input top-vector absolute cosine p10/median/p90: [0.0035 0.0166 0.0396]
input normalized aggregate energy top12: [0.0349 0.0329 0.0314 0.0308 0.0302 0.0296 0.0289 0.0285 0.0283 0.0278 0.0268 0.0267] top1/top2: 1.062
output top-vector absolute cosine p10/median/p90: [0.006  0.0333 0.202 ]
output normalized aggregate energy top12: [0.0889 0.0546 0.0459 0.0393 0.0348 0.034  0.031  0.0295 0.0289 0.0276 0.027  0.025 ] top1/top2: 1.627

GROUP ('attn2', 'to_q')
input top-vector absolute cosine p10/median/p90: [0.0071 0.0403 0.1191]
input normalized aggregate energy top12: [0.0817 0.0438 0.0401 0.0355 0.0348 0.0319 0.0309 0.0296 0.0282 0.028  0.0273 0.0263] top1/top2: 1.865
output top-vector absolute cosine p10/median/p90: [0.0037 0.0163 0.0427]
output normalized aggregate energy top12: [0.038  0.0357 0.0356 0.0343 0.0337 0.0336 0.0318 0.0314 0.031  0.0305 0.0302 0.0295] top1/top2: 1.063

GROUP ('attn2', 'to_v')
input top-vector absolute cosine p10/median/p90: [0.2094 0.4556 0.6809]
input normalized aggregate energy top12: [0.4276 0.1322 0.0529 0.0259 0.0227 0.021  0.0154 0.0146 0.0134 0.0126 0.0119 0.0115] top1/top2: 3.235
output top-vector absolute cosine p10/median/p90: [0.0031 0.0154 0.0418]
output normalized aggregate energy top12: [0.0391 0.037  0.0358 0.0353 0.0351 0.0343 0.0339 0.0334 0.0328 0.0321 0.0314 0.0311] top1/top2: 1.057

Combined cross-K/V input covariance top20: [0.2834 0.1177 0.0593 0.0402 0.0175 0.0148 0.0113 0.0112 0.0103 0.0099 0.009  0.0089 0.0083 0.008  0.0078 0.0076 0.0076 0.0074 0.0072 0.007 ]
Combined effective rank: 42.678013527952096
Per-block cross-V top input-vector coordinates in aggregate top4 (sign aligned):
0 [ 0.4261 -0.5412 -0.0801  0.025 ] energy top1/top2: [0.7257 0.168 ]
1 [ 0.5985 -0.3578  0.0583 -0.0721] energy top1/top2: [0.6859 0.284 ]
2 [ 0.6307  0.1537  0.0399 -0.2061] energy top1/top2: [0.7178 0.1931]
3 [ 0.6138 -0.0502 -0.0275 -0.0379] energy top1/top2: [0.5873 0.2527]
4 [ 0.6565  0.2924 -0.1787 -0.0812] energy top1/top2: [0.9137 0.0624]
5 [ 0.7586  0.2761 -0.1034  0.0361] energy top1/top2: [0.9561 0.0236]
6 [ 0.6145  0.2343 -0.0292 -0.1521] energy top1/top2: [0.841  0.0726]
7 [ 0.7165  0.1471 -0.0763 -0.0826] energy top1/top2: [0.8085 0.0819]
8 [ 0.808   0.3282 -0.0034 -0.1979] energy top1/top2: [0.9502 0.0243]
9 [0.7696 0.1842 0.0286 0.2389] energy top1/top2: [0.8081 0.1354]
10 [ 0.8507  0.2253 -0.0547 -0.0973] energy top1/top2: [0.9491 0.0225]
11 [ 0.7929  0.4197 -0.0115 -0.0803] energy top1/top2: [0.9696 0.015 ]
12 [ 0.7783  0.3585 -0.0972  0.0159] energy top1/top2: [0.8134 0.1014]
13 [0.8734 0.2835 0.0129 0.1402] energy top1/top2: [0.967  0.0213]
14 [ 0.7548  0.208  -0.0234 -0.5057] energy top1/top2: [0.9731 0.0195]
15 [ 0.8791  0.1497  0.0288 -0.0235] energy top1/top2: [0.8442 0.1352]
16 [0.8457 0.2843 0.0289 0.2415] energy top1/top2: [0.9654 0.0204]
17 [ 0.782  -0.1202 -0.0781  0.0452] energy top1/top2: [0.7319 0.2139]
18 [ 0.6748 -0.3244 -0.3543 -0.0532] energy top1/top2: [0.9463 0.0353]
19 [ 0.5669 -0.3489 -0.0471 -0.0049] energy top1/top2: [0.9543 0.0237]
20 [ 0.5338 -0.6739  0.2197  0.0163] energy top1/top2: [0.9709 0.0177]
21 [ 0.6309 -0.3885 -0.5077  0.0473] energy top1/top2: [0.9722 0.0154]
22 [ 0.7999 -0.1469 -0.114  -0.0464] energy top1/top2: [0.7975 0.1494]
23 [ 0.4711 -0.5124  0.2395  0.0031] energy top1/top2: [0.8414 0.0892]
24 [ 0.7015 -0.1125  0.0096 -0.1455] energy top1/top2: [0.7002 0.16  ]
25 [ 0.5337 -0.5054  0.2669  0.059 ] energy top1/top2: [0.8474 0.0951]
26 [ 0.7039 -0.5532 -0.1468  0.0088] energy top1/top2: [0.9947 0.0028]
27 [ 0.2535 -0.3167 -0.6925  0.0639] energy top1/top2: [0.6889 0.2946]
28 [ 0.5937 -0.6817 -0.1763 -0.0063] energy top1/top2: [0.9603 0.025 ]
29 [ 0.5501 -0.3208 -0.5789  0.0336] energy top1/top2: [0.9654 0.0169]

```
````

## Astra, reply 3

```python
import numpy as np
from collections import defaultdict
from threadpoolctl import threadpool_limits
from scipy.stats import kurtosis
from sklearn.decomposition import FastICA
import warnings
warnings.filterwarnings("ignore")

groups=defaultdict(list)
with threadpool_limits(limits=4):
    for k in sorted(W):
        if not k.endswith("lora_A.weight"):continue
        parts=k.split(".")
        block=int(parts[parts.index("blocks")+1])
        attn=next(x for x in parts if x in ("attn1","attn2"))
        proj=next(x for x in parts if x in ("to_q","to_k","to_v","to_out"))
        a=W[k].astype(float)
        v=np.linalg.qr(a.T,mode="reduced")[0]
        leverage=np.sum(v*v,axis=1)
        dispersion=1536**2*np.var(leverage)/(2*16)
        groups[(attn,proj)].append((block,dispersion,v))
    print("Input-subspace leverage dispersion D = n^2 Var(diag(P))/(2r), n=1536,r=16.")
    print("An approximately isotropic Gaussian subspace has D near 1.")
    for key,items in sorted(groups.items()):
        ds=np.array([x[1] for x in items])
        print(key,"p10/median/p90",np.round(np.percentile(ds,[10,50,90]),4))
    print("\nCross-validated ICA of row subspaces: fit on 768 coordinates, evaluate on the other 768.")
    print("Training and test excess kurtosis: component median, then pooled summaries.")
    rng=np.random.default_rng(481)
    perm=rng.permutation(1536)
    train,test=perm[:768],perm[768:]
    results=[]
    for key in [("attn1","to_q"),("attn1","to_k"),("attn2","to_k"),("attn2","to_v")]:
        for block,disp,v in sorted(groups[key])[::3]:
            x=v*np.sqrt(1536)
            ica=FastICA(n_components=16,whiten="unit-variance",max_iter=1000,tol=1e-5,
                        random_state=block,fun="cube")
            ztrain=ica.fit_transform(x[train])
            ztest=ica.transform(x[test])
            kt=kurtosis(ztrain,axis=0,bias=False)
            kv=kurtosis(ztest,axis=0,bias=False)
            results.append((key,block,np.median(kt),np.median(kv)))
            print(key,block,"D",round(disp,3),"kurtosis train/test",round(np.median(kt),3),round(np.median(kv),3))
    for key in sorted(set(x[0] for x in results)):
        r=np.array([x[2:] for x in results if x[0]==key])
        print("SUMMARY",key,"median train/test",np.round(np.median(r,axis=0),4))
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```
Input-subspace leverage dispersion D = n^2 Var(diag(P))/(2r), n=1536,r=16.
An approximately isotropic Gaussian subspace has D near 1.
('attn1', 'to_k') p10/median/p90 [0.4416 0.4596 0.475 ]
('attn1', 'to_out') p10/median/p90 [0.4464 0.4707 0.5039]
('attn1', 'to_q') p10/median/p90 [0.441  0.4659 0.4913]
('attn1', 'to_v') p10/median/p90 [0.4448 0.4639 0.5033]
('attn2', 'to_k') p10/median/p90 [0.4184 0.4423 0.4719]
('attn2', 'to_out') p10/median/p90 [0.4352 0.4943 0.7383]
('attn2', 'to_q') p10/median/p90 [0.4409 0.459  0.4902]
('attn2', 'to_v') p10/median/p90 [0.4215 0.4424 0.4749]

Cross-validated ICA of row subspaces: fit on 768 coordinates, evaluate on the other 768.
Training and test excess kurtosis: component median, then pooled summaries.
('attn1', 'to_q') 0 D 0.43 kurtosis train/test -1.067 -1.054
('attn1', 'to_q') 3 D 0.496 kurtosis train/test -1.067 -1.038
('attn1', 'to_q') 6 D 0.451 kurtosis train/test -1.096 -1.058
('attn1', 'to_q') 9 D 0.438 kurtosis train/test -1.098 -1.05
('attn1', 'to_q') 12 D 0.451 kurtosis train/test -1.064 -1.015
('attn1', 'to_q') 15 D 0.509 kurtosis train/test -0.966 -0.942
('attn1', 'to_q') 18 D 0.466 kurtosis train/test -1.104 -1.041
('attn1', 'to_q') 21 D 0.48 kurtosis train/test -1.035 -0.995
('attn1', 'to_q') 24 D 0.442 kurtosis train/test -1.042 -1.014
('attn1', 'to_q') 27 D 0.482 kurtosis train/test -0.974 -0.842
('attn1', 'to_k') 0 D 0.418 kurtosis train/test -1.156 -1.105
('attn1', 'to_k') 3 D 0.462 kurtosis train/test -1.034 -0.995
('attn1', 'to_k') 6 D 0.454 kurtosis train/test -1.104 -1.049
('attn1', 'to_k') 9 D 0.464 kurtosis train/test -1.106 -1.062
('attn1', 'to_k') 12 D 0.444 kurtosis train/test -1.096 -1.049
('attn1', 'to_k') 15 D 0.5 kurtosis train/test -1.022 -0.958
('attn1', 'to_k') 18 D 0.468 kurtosis train/test -1.079 -1.037
('attn1', 'to_k') 21 D 0.459 kurtosis train/test -0.948 -0.926
('attn1', 'to_k') 24 D 0.467 kurtosis train/test -1.01 -0.953
('attn1', 'to_k') 27 D 0.508 kurtosis train/test -0.961 -0.882
('attn2', 'to_k') 0 D 0.447 kurtosis train/test -1.105 -1.056
('attn2', 'to_k') 3 D 0.443 kurtosis train/test -1.125 -1.073
('attn2', 'to_k') 6 D 0.419 kurtosis train/test -1.06 -1.059
('attn2', 'to_k') 9 D 0.429 kurtosis train/test -1.072 -1.044
('attn2', 'to_k') 12 D 0.456 kurtosis train/test -1.051 -0.984
('attn2', 'to_k') 15 D 0.446 kurtosis train/test -1.055 -0.987
('attn2', 'to_k') 18 D 0.454 kurtosis train/test -1.101 -1.036
('attn2', 'to_k') 21 D 0.471 kurtosis train/test -1.089 -1.035
('attn2', 'to_k') 24 D 0.414 kurtosis train/test -1.121 -1.024
('attn2', 'to_k') 27 D 0.429 kurtosis train/test -1.119 -1.041
('attn2', 'to_v') 0 D 0.428 kurtosis train/test -1.113 -1.052
('attn2', 'to_v') 3 D 0.441 kurtosis train/test -1.081 -1.07
('attn2', 'to_v') 6 D 0.411 kurtosis train/test -1.113 -1.082
('attn2', 'to_v') 9 D 0.478 kurtosis train/test -1.032 -0.981
('attn2', 'to_v') 12 D 0.465 kurtosis train/test -0.947 -0.867
('attn2', 'to_v') 15 D 0.444 kurtosis train/test -0.94 -0.944
('attn2', 'to_v') 18 D 0.469 kurtosis train/test -1.052 -0.998
('attn2', 'to_v') 21 D 0.423 kurtosis train/test -1.008 -0.954
('attn2', 'to_v') 24 D 0.475 kurtosis train/test -1.036 -1.028
('attn2', 'to_v') 27 D 0.466 kurtosis train/test -0.919 -0.893
SUMMARY ('attn1', 'to_k') median train/test [-1.0568 -1.0163]
SUMMARY ('attn1', 'to_q') median train/test [-1.0657 -1.0261]
SUMMARY ('attn2', 'to_k') median train/test [-1.0952 -1.0385]
SUMMARY ('attn2', 'to_v') median train/test [-1.034  -0.9895]

```
````

## Astra, reply 4

```python
import numpy as np
from collections import defaultdict
from threadpoolctl import threadpool_limits
from sklearn.decomposition import FastICA
from scipy.stats import kurtosis
import warnings
warnings.filterwarnings("ignore")

def dispersion(v):
    return v.shape[0]**2*np.var(np.sum(v*v,axis=1))/(2*v.shape[1])

rng=np.random.default_rng(20261124)
with threadpool_limits(limits=4):
    actual=[]
    for k in sorted(W):
        if k.endswith("lora_A.weight"):
            v=np.linalg.qr(W[k].astype(float).T,mode="reduced")[0]
            actual.append(dispersion(v))
    print("Actual all 240: D min/p10/median/p90/max =",np.round(np.percentile(actual,[0,10,50,90,100]),5))
    print("Actual number D < 0.55:",np.sum(np.array(actual)<0.55))

    saved=np.load("/work/scratch/spectra.npz")
    spectra=saved["spectra"]
    labels=saved["labels"]
    ss=spectra[(labels[:,1]=="attn1") & np.isin(labels[:,2],["to_q","to_k"])]
    measurements=defaultdict(list)
    tests=defaultdict(list)
    perm=rng.permutation(1536); train,test=perm[:768],perm[768:]
    for rep in range(40):
        # Illustrative controls, not a fitted generative model of adapter training:
        # 16 independent uniform source directions plus Gaussian perturbation.
        x1=rng.uniform(-np.sqrt(3),np.sqrt(3),(1536,16))+0.25*rng.standard_normal((1536,16))
        x2=rng.uniform(-np.sqrt(3),np.sqrt(3),(1536,16))+0.25*rng.standard_normal((1536,16))
        v1=np.linalg.qr(x1,mode="reduced")[0]
        v2=np.linalg.qr(x2,mode="reduced")[0]
        u1=np.linalg.qr(rng.standard_normal((1536,16)),mode="reduced")[0]
        u2=np.linalg.qr(rng.standard_normal((1536,16)),mode="reduced")[0]
        s1=ss[rng.integers(len(ss))]; s1=s1/np.linalg.norm(s1)
        s2=ss[rng.integers(len(ss))]; s2=s2/np.linalg.norm(s2)
        _,rl=np.linalg.qr(np.column_stack((u1,u2)),mode="reduced")
        qr,rr=np.linalg.qr(np.column_stack((v1,v2)),mode="reduced")
        variants={"single":v1}
        for weight,label in [(1.0,"independent merge 1:1"),(.25,"independent merge 4:1")]:
            core=(rl*np.r_[s1,weight*s2][None,:])@rr.T
            _,_,vt=np.linalg.svd(core,full_matrices=False)
            variants[label]=qr@vt[:16].T
        for label,v in variants.items():
            measurements[label].append(dispersion(v))
            if rep<12:
                ica=FastICA(n_components=16,whiten="unit-variance",fun="cube",
                            max_iter=1000,tol=1e-5,random_state=rep)
                ica.fit(v[train]*np.sqrt(1536))
                z=ica.transform(v[test]*np.sqrt(1536))
                tests[label].append(np.median(kurtosis(z,axis=0,bias=False)))
    for label in measurements:
        print(label,"D p10/median/p90:",np.round(np.percentile(measurements[label],[10,50,90]),4),
              "held-out ICA kurtosis median:",round(np.median(tests[label]),4))
    print("These controls assume independent initial subspaces; shared initialization or an almost negligible second adapter can evade this comparison.")
```

## Sandbox output (sent as message 5)

````text
OUTPUT of run 4 of at most 20:
```
Actual all 240: D min/p10/median/p90/max = [0.4043 0.4297 0.4606 0.5032 0.7517]
Actual number D < 0.55: 230
single D p10/median/p90: [0.445  0.4654 0.493 ] held-out ICA kurtosis median: -1.0227
independent merge 1:1 D p10/median/p90: [0.4646 0.4811 0.5148] held-out ICA kurtosis median: -1.0032
independent merge 4:1 D p10/median/p90: [0.4527 0.4805 0.4979] held-out ICA kurtosis median: -1.0114
These controls assume independent initial subspaces; shared initialization or an almost negligible second adapter can evade this comparison.

```
````

## Astra, reply 5

```python
import numpy as np
from collections import defaultdict
from threadpoolctl import threadpool_limits
from sklearn.decomposition import FastICA
from scipy.stats import kurtosis
import warnings
warnings.filterwarnings("ignore")

# Refine the previous illustrative control: its singular vectors were tied to
# QR column order, so truncation preferentially retained individual source
# directions. Random rotations remove that special alignment.
def dispersion(v):
    return v.shape[0]**2*np.var(np.sum(v*v,axis=1))/(2*v.shape[1])

rng=np.random.default_rng(7319)
saved=np.load("/work/scratch/spectra.npz")
labels=saved["labels"]
ss=saved["spectra"][(labels[:,1]=="attn1") & np.isin(labels[:,2],["to_q","to_k"])]
measurements=defaultdict(list)
tests=defaultdict(list)
with threadpool_limits(limits=4):
    perm=rng.permutation(1536); train,test=perm[:768],perm[768:]
    for rep in range(60):
        vs=[]; us=[]
        for j in range(2):
            x=rng.uniform(-np.sqrt(3),np.sqrt(3),(1536,16))+0.25*rng.standard_normal((1536,16))
            v=np.linalg.qr(x,mode="reduced")[0]
            rotation=np.linalg.qr(rng.standard_normal((16,16)))[0]
            vs.append(v@rotation)
            us.append(np.linalg.qr(rng.standard_normal((1536,16)),mode="reduced")[0])
        s1=ss[rng.integers(len(ss))]; s1=s1/np.linalg.norm(s1)
        s2=ss[rng.integers(len(ss))]; s2=s2/np.linalg.norm(s2)
        _,rl=np.linalg.qr(np.column_stack(us),mode="reduced")
        qr,rr=np.linalg.qr(np.column_stack(vs),mode="reduced")
        variants={"single":vs[0]}
        for weight,label in [(1.0,"independent merge 1:1"),(.25,"independent merge 4:1"),(.05,"independent merge 20:1")]:
            _,_,vt=np.linalg.svd((rl*np.r_[s1,weight*s2][None,:])@rr.T,full_matrices=False)
            variants[label]=qr@vt[:16].T
        for label,v in variants.items():
            measurements[label].append(dispersion(v))
            if rep<16:
                ica=FastICA(n_components=16,whiten="unit-variance",fun="cube",
                            max_iter=1500,tol=1e-5,random_state=rep)
                ica.fit(v[train]*np.sqrt(1536))
                z=ica.transform(v[test]*np.sqrt(1536))
                tests[label].append(np.median(kurtosis(z,axis=0,bias=False)))
    print("Randomly oriented singular-vector controls:")
    for label in measurements:
        print(label,"D p10/median/p90:",np.round(np.percentile(measurements[label],[10,50,90]),4),
              "held-out ICA kurtosis median:",round(np.median(tests[label]),4))
    print("The controls remain assumption-dependent, not definitive provenance tests.")
```

## Sandbox output (sent as message 6)

````text
OUTPUT of run 5 of at most 20:
```
Randomly oriented singular-vector controls:
single D p10/median/p90: [0.4486 0.4675 0.4914] held-out ICA kurtosis median: -1.0195
independent merge 1:1 D p10/median/p90: [0.6285 0.6784 0.7211] held-out ICA kurtosis median: -0.1315
independent merge 4:1 D p10/median/p90: [0.5242 0.5742 0.6795] held-out ICA kurtosis median: -0.5596
independent merge 20:1 D p10/median/p90: [0.4505 0.4702 0.5286] held-out ICA kurtosis median: -1.0084
The controls remain assumption-dependent, not definitive provenance tests.

```
````

## Astra, reply 6

Merge: no

Evidence: I examined the updates’ input subspaces, which survive the SVD refactoring—not the individual factors’ entry distributions.

- For each update, I formed its rank-16 input-space projector \(P\) and measured \(D=1536^2\operatorname{Var}(\operatorname{diag}P)/32\). Across 240 updates, median \(D\) was **0.4606**; **230/240** were below **0.55**.
- Illustrative simulations with independently initialized, randomly oriented subspaces gave median \(D=\mathbf{0.4675}\) for singles, **0.6784** for equal-strength merges, and **0.5742** for 4:1 merges.
- Independently, held-out ICA component kurtosis had group medians **−1.039 to −0.989**, close to the simulated single’s **−1.020**, versus **−0.132** for equal-strength merges and **−0.560** for 4:1 merges.

These computations favor a single adapter. They do not prove provenance: the controls depend on initialization and orientation assumptions, and shared-subspace or highly unequal merges can resemble singles.

Confidence: 90%

