> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `mrg-r04`

Part 2: merge. Status: **COMPLETE**; 5 code blocks, 6 turns; 2026-11-24T12:14:21Z to 2026-11-24T12:17:31Z (UTC).

Pre-registration: [`data/preregistrations/merge_PREREG.md`](../preregistrations/merge_PREREG.md). Results: [`data/results/merge_results.md`](../results/merge_results.md). Full logs: `logs/mrg-r04/` in the dataset release (see `ARTIFACTS.md`).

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

pairs = []
for k in sorted(W):
    if k.endswith("lora_A.weight"):
        kb = k.replace("lora_A.weight", "lora_B.weight")
        A, B = W[k].astype(np.float64), W[kb].astype(np.float64)
        parts = k.split(".")
        block = int(parts[2])
        group = parts[3] + "." + parts[4]
        qa, ra = np.linalg.qr(A.T, mode="reduced")
        qb, rb = np.linalg.qr(B, mode="reduced")
        s = np.linalg.svd(rb @ ra.T, compute_uv=False)
        pairs.append((block, group, s))
print("Number of pairs:", len(pairs))
print("Group statistics: Frobenius norm, s1/s16, effective energy rank, adjacent spectral ratios")
for group in sorted(set(g for _, g, _ in pairs)):
    S = np.stack([s for _, g, s in pairs if g == group])
    p = S*S / np.sum(S*S, axis=1, keepdims=True)
    er = np.exp(-np.sum(p*np.log(p), axis=1))
    print(group, "norm median/min/max", np.round(np.quantile(np.linalg.norm(S,axis=1),[.5,0,1]),4),
          "s1/s16 median", round(np.median(S[:,0]/S[:,-1]),3),
          "energy rank median", round(np.median(er),3))
    print(" median s/s1:", np.round(np.median(S/S[:,:1],axis=0),4))
    print(" median adjacent:", np.round(np.median(S[:,:-1]/S[:,1:],axis=0),3))
print("Per-block norms (columns in group order above):")
groups = sorted(set(g for _,g,_ in pairs))
for i in range(30):
    print(i, np.round([np.linalg.norm(next(s for b,g,s in pairs if b==i and g==gg)) for gg in groups],3))
np.savez("/work/scratch/spectra.npz",
         blocks=np.array([b for b,g,s in pairs]),
         groups=np.array([g for b,g,s in pairs]),
         spectra=np.stack([s for b,g,s in pairs]))
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Number of pairs: 240
Group statistics: Frobenius norm, s1/s16, effective energy rank, adjacent spectral ratios
attn1.to_k norm median/min/max [0.6598 0.5242 1.9927] s1/s16 median 6.807 energy rank median 7.838
 median s/s1: [1.     0.6469 0.5216 0.4229 0.3712 0.3243 0.2926 0.271  0.2388 0.2235 0.207  0.1926 0.1855 0.1637 0.1554 0.1469]
 median adjacent: [1.547 1.227 1.233 1.124 1.127 1.106 1.088 1.08  1.077 1.075 1.067 1.063 1.077 1.067 1.072]
attn1.to_out norm median/min/max [0.7454 0.5137 2.4871] s1/s16 median 15.456 energy rank median 4.003
 median s/s1: [1.     0.5475 0.3365 0.231  0.1907 0.1701 0.1492 0.1296 0.1151 0.106  0.0986 0.0861 0.0813 0.0759 0.0723 0.0647]
 median adjacent: [1.827 1.596 1.421 1.175 1.168 1.14  1.104 1.084 1.089 1.086 1.108 1.076 1.087 1.068 1.117]
attn1.to_q norm median/min/max [0.732  0.5237 2.3318] s1/s16 median 10.023 energy rank median 5.586
 median s/s1: [1.     0.5614 0.3697 0.309  0.268  0.2274 0.2071 0.1903 0.1729 0.1606 0.1495 0.1383 0.128  0.1185 0.1045 0.1001]
 median adjacent: [1.781 1.51  1.204 1.148 1.122 1.133 1.104 1.094 1.08  1.072 1.071 1.08  1.064 1.088 1.112]
attn1.to_v norm median/min/max [0.6498 0.5556 1.6004] s1/s16 median 17.577 energy rank median 3.765
 median s/s1: [1.     0.5756 0.3215 0.2303 0.186  0.1551 0.1379 0.1209 0.112  0.102  0.0909 0.0893 0.0795 0.0724 0.0625 0.0569]
 median adjacent: [1.738 1.652 1.382 1.268 1.178 1.157 1.096 1.093 1.094 1.088 1.085 1.096 1.083 1.103 1.091]
attn2.to_k norm median/min/max [0.7404 0.4428 1.1575] s1/s16 median 21.363 energy rank median 3.396
 median s/s1: [1.     0.5348 0.3017 0.2116 0.159  0.1275 0.1152 0.098  0.0913 0.0859 0.0738 0.0629 0.0583 0.0538 0.0516 0.0468]
 median adjacent: [1.87  1.702 1.367 1.284 1.169 1.171 1.164 1.096 1.141 1.076 1.072 1.079 1.093 1.086 1.115]
attn2.to_out norm median/min/max [0.8414 0.4691 2.9176] s1/s16 median 28.746 energy rank median 2.848
 median s/s1: [1.     0.4027 0.2837 0.2138 0.1489 0.1215 0.0986 0.083  0.0762 0.067  0.062  0.0556 0.0512 0.045  0.04   0.0348]
 median adjacent: [2.484 1.54  1.405 1.3   1.206 1.159 1.141 1.127 1.121 1.117 1.085 1.107 1.109 1.107 1.102]
attn2.to_q norm median/min/max [0.7709 0.5547 1.5451] s1/s16 median 37.564 energy rank median 2.215
 median s/s1: [1.     0.3402 0.2161 0.1553 0.1234 0.1086 0.0825 0.0719 0.0652 0.0589 0.0505 0.0461 0.0395 0.0339 0.0296 0.0266]
 median adjacent: [2.942 1.541 1.405 1.241 1.19  1.169 1.13  1.155 1.133 1.121 1.105 1.126 1.139 1.11  1.146]
attn2.to_v norm median/min/max [1.2289 0.738  3.3951] s1/s16 median 62.62 energy rank median 1.792
 median s/s1: [1.     0.3228 0.17   0.0983 0.0654 0.058  0.0459 0.0399 0.035  0.0313 0.0273 0.0254 0.0216 0.0193 0.0175 0.016 ]
 median adjacent: [3.098 1.654 1.525 1.513 1.212 1.169 1.133 1.119 1.112 1.121 1.096 1.104 1.091 1.117 1.095]
Per-block norms (columns in group order above):
0 [0.605 2.487 0.975 0.695 0.524 0.677 0.788 0.745]
1 [0.629 1.384 0.939 1.6   0.57  0.622 0.56  1.099]
2 [0.588 0.514 0.688 0.556 0.673 0.469 0.794 0.738]
3 [0.677 0.603 0.821 0.582 0.656 0.637 0.619 0.77 ]
4 [0.584 0.636 0.656 0.666 0.586 0.662 0.585 0.9  ]
5 [0.6   0.585 0.664 0.599 0.51  0.634 0.555 1.167]
6 [0.524 0.622 0.524 0.576 0.643 0.585 0.626 0.753]
7 [0.571 0.648 0.595 0.557 0.443 0.645 0.614 0.972]
8 [0.569 0.703 0.593 0.599 0.744 0.731 0.688 1.291]
9 [0.531 0.737 0.582 0.604 0.64  0.679 0.62  0.91 ]
10 [0.585 0.818 0.582 0.636 0.891 0.905 0.77  1.579]
11 [0.57  0.792 0.593 0.616 0.982 0.759 0.772 1.714]
12 [0.663 0.76  0.745 0.621 0.719 0.819 0.777 1.046]
13 [0.656 0.682 0.683 0.645 0.963 0.852 0.641 1.688]
14 [0.689 0.804 0.76  0.734 1.143 1.377 1.034 2.57 ]
15 [0.88  0.704 0.826 0.723 1.027 1.846 0.825 1.798]
16 [0.756 0.782 0.779 0.635 1.136 0.854 1.057 1.422]
17 [0.729 0.747 0.747 0.628 0.754 0.633 0.796 0.923]
18 [0.602 0.74  0.58  0.699 0.691 0.98  0.754 1.3  ]
19 [0.627 0.744 0.666 0.655 0.531 0.67  0.579 0.741]
20 [0.642 0.644 0.634 0.611 1.157 2.918 0.855 1.764]
21 [0.749 0.654 0.733 0.578 0.84  1.577 1.005 1.716]
22 [0.744 0.759 0.731 0.698 0.737 0.872 0.743 1.339]
23 [0.686 0.705 0.718 0.674 0.669 0.831 0.607 0.739]
24 [1.306 0.836 0.907 0.696 0.713 1.247 0.804 0.823]
25 [0.767 1.034 0.854 0.728 1.075 0.894 1.04  1.123]
26 [0.711 1.143 0.851 1.036 0.778 2.329 0.717 3.395]
27 [1.217 1.236 1.322 0.876 1.099 1.659 0.859 1.841]
28 [1.467 1.67  1.661 1.097 1.152 1.74  0.961 3.112]
29 [1.993 1.666 2.332 1.215 1.098 1.318 1.545 1.907]

```
````

## Astra, reply 2

```python
import numpy as np
from collections import defaultdict
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits

with threadpool_limits(limits=4):
    D = {}
    for k in sorted(W):
        if k.endswith("lora_A.weight"):
            parts=k.split(".")
            b, g=int(parts[2]),parts[3]+"."+parts[4]
            A=W[k].astype(float)
            B=W[k.replace("lora_A.weight","lora_B.weight")].astype(float)
            qa,ra=np.linalg.qr(A.T,mode="reduced")
            qb,rb=np.linalg.qr(B,mode="reduced")
            u,s,vt=np.linalg.svd(rb@ra.T,full_matrices=False)
            D[b,g]=(qb@u,s,vt@qa.T)
    for g in sorted({g for b,g in D}):
        print("\n",g)
        for side in ["right","left"]:
            mats=[]
            lead=[]
            for b in range(30):
                u,s,v=D[b,g]
                vec=v if side=="right" else u.T
                mats.append((s/np.linalg.norm(s))[:,None]*vec)
                lead.append(vec[0])
            X=np.concatenate(mats)
            vals=np.linalg.eigvalsh(X@X.T)[::-1]
            print(side,"pooled energy fractions",np.round(vals[:12]/vals.sum(),4),
                  "pooled effective rank",round(np.exp(-np.sum((vals[vals>1e-12]/vals.sum())*np.log(vals[vals>1e-12]/vals.sum()))),2))
            L=np.array(lead)
            C=abs(L@L.T)
            tri=C[np.triu_indices(30,1)]
            print("top-vector abs cosine q10/median/q90",np.round(np.quantile(tri,[.1,.5,.9]),4))
    # Cross-attention K and V share text input coordinates.
    X=np.concatenate([(s/np.linalg.norm(s))[:,None]*v for (b,g),(u,s,v) in D.items()
                      if g in ["attn2.to_k","attn2.to_v"]])
    u,s,vt=np.linalg.svd(X,full_matrices=False)
    print("\nJoint text-side normalized energy fractions:",np.round(s[:20]**2/np.sum(s*s),5))
    for g in ["attn2.to_k","attn2.to_v"]:
        print(g,"per-block fraction of update energy in pooled text directions 1,2,3,4:")
        for b in range(30):
            _,ss,v=D[b,g]
            E=np.sum((ss[:,None]*(v@vt[:4].T))**2,axis=0)/np.sum(ss*ss)
            print(b,np.round(E,4))
    np.savez("/work/scratch/decomp.npz",**{
        f"{b}_{g}_{t}":arr for (b,g),(u,s,v) in D.items()
        for t,arr in zip(["u","s","v"],[u,s,v])})
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```

 attn1.to_k
right pooled energy fractions [0.0485 0.0318 0.0296 0.0222 0.0216 0.0199 0.0195 0.0181 0.0175 0.0164 0.016  0.0155] pooled effective rank 172.19
top-vector abs cosine q10/median/q90 [0.0056 0.0259 0.0719]
left pooled energy fractions [0.0332 0.0294 0.0289 0.0246 0.0222 0.0215 0.0206 0.0201 0.017  0.0163 0.0158 0.0155] pooled effective rank 176.74
top-vector abs cosine q10/median/q90 [0.003  0.017  0.0389]

 attn1.to_out
right pooled energy fractions [0.0365 0.0354 0.0347 0.033  0.0323 0.0303 0.0293 0.0274 0.0267 0.0253 0.0239 0.0225] pooled effective rank 91.93
top-vector abs cosine q10/median/q90 [0.0041 0.0187 0.0421]
left pooled energy fractions [0.0973 0.0523 0.0491 0.0416 0.0376 0.0342 0.0302 0.0278 0.0257 0.0229 0.0214 0.0203] pooled effective rank 74.95
top-vector abs cosine q10/median/q90 [0.0229 0.0807 0.2323]

 attn1.to_q
right pooled energy fractions [0.0545 0.0437 0.0341 0.0304 0.0292 0.0252 0.0233 0.0225 0.0216 0.0208 0.02   0.0195] pooled effective rank 121.48
top-vector abs cosine q10/median/q90 [0.0082 0.042  0.1137]
left pooled energy fractions [0.035  0.0319 0.0317 0.0304 0.0296 0.0274 0.0268 0.0242 0.023  0.0214 0.0212 0.0197] pooled effective rank 126.23
top-vector abs cosine q10/median/q90 [0.0034 0.0168 0.0402]

 attn1.to_v
right pooled energy fractions [0.0645 0.0417 0.0382 0.0311 0.028  0.0277 0.0265 0.025  0.0242 0.024  0.0226 0.0215] pooled effective rank 88.54
top-vector abs cosine q10/median/q90 [0.0086 0.0416 0.1183]
left pooled energy fractions [0.0347 0.034  0.0329 0.0316 0.0308 0.029  0.0283 0.026  0.0254 0.024  0.0236 0.0227] pooled effective rank 92.91
top-vector abs cosine q10/median/q90 [0.0033 0.0158 0.0403]

 attn2.to_k
right pooled energy fractions [0.164  0.1253 0.0603 0.0557 0.0219 0.0198 0.0175 0.0162 0.0155 0.0152 0.0145 0.0143] pooled effective rank 54.49
top-vector abs cosine q10/median/q90 [0.0313 0.1798 0.4389]
left pooled energy fractions [0.0348 0.0329 0.0321 0.031  0.0299 0.0291 0.0281 0.0267 0.0259 0.0253 0.0243 0.0235] pooled effective rank 89.6
top-vector abs cosine q10/median/q90 [0.003  0.0174 0.0441]

 attn2.to_out
right pooled energy fractions [0.0355 0.0335 0.0318 0.031  0.0299 0.0296 0.0288 0.0283 0.0279 0.0275 0.0269 0.0269] pooled effective rank 78.31
top-vector abs cosine q10/median/q90 [0.0029 0.0156 0.0376]
left pooled energy fractions [0.0815 0.0573 0.0422 0.0383 0.035  0.0338 0.0316 0.0304 0.0286 0.0279 0.0272 0.0235] pooled effective rank 66.2
top-vector abs cosine q10/median/q90 [0.005  0.0293 0.1799]

 attn2.to_q
right pooled energy fractions [0.09   0.0451 0.0362 0.0348 0.0328 0.0303 0.0286 0.0276 0.0271 0.0269 0.0259 0.0251] pooled effective rank 63.1
top-vector abs cosine q10/median/q90 [0.0071 0.0503 0.1513]
left pooled energy fractions [0.0363 0.0352 0.0343 0.0337 0.0327 0.0317 0.0315 0.0304 0.0301 0.0293 0.0285 0.0279] pooled effective rank 67.4
top-vector abs cosine q10/median/q90 [0.0042 0.0184 0.043 ]

 attn2.to_v
right pooled energy fractions [0.4327 0.129  0.0526 0.031  0.0284 0.0222 0.0158 0.013  0.0123 0.0116 0.0113 0.011 ] pooled effective rank 15.49
top-vector abs cosine q10/median/q90 [0.2273 0.4844 0.6894]
left pooled energy fractions [0.0383 0.0356 0.0352 0.0346 0.0338 0.0333 0.0327 0.032  0.0318 0.0313 0.0304 0.0301] pooled effective rank 53.76
top-vector abs cosine q10/median/q90 [0.0032 0.0165 0.0412]

Joint text-side normalized energy fractions: [0.2781 0.1181 0.0638 0.0393 0.0213 0.0172 0.0111 0.0109 0.0096 0.0091 0.0085 0.0081 0.0077 0.0077 0.0074 0.0073 0.007  0.0069 0.0066 0.0066]
attn2.to_k per-block fraction of update energy in pooled text directions 1,2,3,4:
0 [0.0175 0.0081 0.0892 0.0006]
1 [0.0232 0.0697 0.0503 0.0344]
2 [0.1737 0.0317 0.0293 0.1302]
3 [0.0177 0.2393 0.0467 0.0104]
4 [0.1355 0.0945 0.0459 0.0899]
5 [0.0666 0.0729 0.0222 0.0098]
6 [0.1224 0.0345 0.0494 0.2325]
7 [0.0484 0.0141 0.0049 0.0088]
8 [0.157  0.2156 0.0086 0.0587]
9 [0.0024 0.1911 0.0959 0.1073]
10 [0.1976 0.1803 0.0345 0.1101]
11 [0.2603 0.1981 0.0397 0.0446]
12 [0.129  0.0879 0.0466 0.0924]
13 [0.2684 0.0773 0.0333 0.1635]
14 [0.2168 0.1547 0.0475 0.1471]
15 [0.1472 0.191  0.1293 0.0576]
16 [0.349  0.0146 0.0307 0.2383]
17 [0.2464 0.0083 0.0323 0.0327]
18 [0.1514 0.0688 0.0244 0.0053]
19 [0.0625 0.1101 0.0436 0.0044]
20 [0.0735 0.2483 0.2669 0.0029]
21 [0.146  0.0991 0.102  0.0078]
22 [0.111  0.0744 0.0449 0.0148]
23 [0.1752 0.0255 0.0202 0.0043]
24 [0.1247 0.2273 0.0753 0.0019]
25 [0.1003 0.14   0.3251 0.0011]
26 [0.0493 0.0532 0.1077 0.0016]
27 [0.0452 0.0534 0.3141 0.0056]
28 [0.1662 0.144  0.0492 0.0011]
29 [0.1849 0.338  0.0338 0.0033]
attn2.to_v per-block fraction of update energy in pooled text directions 1,2,3,4:
0 [0.216  0.196  0.0136 0.0025]
1 [0.2585 0.0901 0.0011 0.0033]
2 [0.3167 0.0336 0.0062 0.0159]
3 [0.2422 0.076  0.0111 0.0071]
4 [0.3653 0.1294 0.0136 0.0169]
5 [0.4618 0.0795 0.0128 0.0447]
6 [0.3746 0.0968 0.0015 0.0132]
7 [0.5165 0.0875 0.0007 0.013 ]
8 [0.5698 0.1726 0.0038 0.0341]
9 [0.3788 0.0489 0.0175 0.08  ]
10 [0.671  0.0935 0.0007 0.047 ]
11 [0.5402 0.2302 0.0056 0.0455]
12 [0.4285 0.0959 0.0444 0.0388]
13 [0.6822 0.0641 0.0013 0.07  ]
14 [0.5924 0.1729 0.0104 0.0583]
15 [0.6379 0.0944 0.0418 0.0192]
16 [0.5026 0.0358 0.0111 0.1872]
17 [0.4293 0.0895 0.0133 0.0152]
18 [0.5458 0.0609 0.0567 0.0019]
19 [0.3144 0.052  0.0201 0.0014]
20 [0.3363 0.3864 0.0183 0.0011]
21 [0.3624 0.0962 0.3046 0.0015]
22 [0.5458 0.0234 0.1135 0.0046]
23 [0.2375 0.1608 0.0239 0.0007]
24 [0.3771 0.0129 0.0488 0.0013]
25 [0.264  0.2789 0.0581 0.001 ]
26 [0.6059 0.1964 0.0346 0.0009]
27 [0.1317 0.1061 0.3488 0.0023]
28 [0.5038 0.3015 0.031  0.0034]
29 [0.3084 0.0597 0.3138 0.0005]

```
````

## Astra, reply 3

```python
import numpy as np
from sklearn.decomposition import FastICA
from scipy.stats import kurtosis
from threadpoolctl import threadpool_limits
Z=np.load("/work/scratch/decomp.npz")
groups=sorted({k.split("_")[1] for k in Z if k.endswith("_v")})
print("Subspace leverage dispersion: dimension * variance(leverage) / mean(leverage)^2")
print("(Approximately 2 for an isotropic Gaussian subspace, 0.8 for an unmodified iid-uniform 16-row subspace.)")
for g in groups:
    for side in ["v","u"]:
        values=[]
        for b in range(30):
            M=Z[f"{b}_{g}_{side}"]
            V=M if side=="v" else M.T
            h=np.sum(V*V,axis=0)
            values.append(16*np.var(h)/np.mean(h)**2)
        print(g,side,"q10/median/q90",np.round(np.quantile(values,[.1,.5,.9]),4))

print("\nICA excess kurtosis of directions in input row subspaces (selected blocks):")
with threadpool_limits(limits=2):
    for g in groups:
        for b in [3,14,27]:
            X=Z[f"{b}_{g}_v"].T
            ica=FastICA(n_components=16,whiten="unit-variance",max_iter=2000,
                        tol=1e-5,random_state=42,fun="cube")
            Y=ica.fit_transform(X)
            ks=np.sort(kurtosis(Y,axis=0,fisher=True,bias=True))
            print(g,b,"iterations",ica.n_iter_,"kurtoses",np.round(ks,3))
    rng=np.random.default_rng(43)
    for kind in ["uniform16","gaussian16","uniform32_truncated"]:
        if kind=="uniform16":
            X=rng.uniform(-1,1,(1536,16))
        elif kind=="gaussian16":
            X=rng.normal(size=(1536,16))
        else:
            T=rng.normal(size=(32,16)); T=np.linalg.qr(T)[0]
            X=rng.uniform(-1,1,(1536,32))@T
        Y=FastICA(n_components=16,whiten="unit-variance",max_iter=2000,
                  tol=1e-5,random_state=42,fun="cube").fit_transform(X)
        print("CONTROL",kind,np.round(np.sort(kurtosis(Y,axis=0)),3))
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```
Subspace leverage dispersion: dimension * variance(leverage) / mean(leverage)^2
(Approximately 2 for an isotropic Gaussian subspace, 0.8 for an unmodified iid-uniform 16-row subspace.)

[stderr]
Traceback (most recent call last):
  File "<string>", line 29, in <module>
  File "/opt/py/lib/python3.12/site-packages/numpy/lib/_npyio_impl.py", line 243, in __getitem__
    raise KeyError(f"{key} is not a file in the archive") from None
KeyError: '0_attn1.to_v is not a file in the archive'

```
````

## Astra, reply 4

```python
import numpy as np
from sklearn.decomposition import FastICA
from scipy.stats import kurtosis
from threadpoolctl import threadpool_limits
import warnings
warnings.filterwarnings("ignore", category=UserWarning)
Z=np.load("/work/scratch/decomp.npz")
groups=sorted({k.split("_",1)[1].rsplit("_",1)[0] for k in Z if k.endswith("_v")})
print("Leverage dispersion = 16 * variance(leverage) / mean(leverage)^2")
print("Reference: approximately 2 for Gaussian, 0.8 for iid-uniform 16-row subspaces.")
for g in groups:
    for side in ["v","u"]:
        values=[]
        for b in range(30):
            M=Z[f"{b}_{g}_{side}"]
            V=M if side=="v" else M.T
            h=np.sum(V*V,axis=0)
            values.append(16*np.var(h)/np.mean(h)**2)
        print(g,side,"q10/median/q90",np.round(np.quantile(values,[.1,.5,.9]),4))
print("\nICA excess kurtosis of input-subspace directions:")
with threadpool_limits(limits=2):
    for g in groups:
        for b in [3,14,27]:
            X=Z[f"{b}_{g}_v"].T
            ica=FastICA(n_components=16,whiten="unit-variance",max_iter=1000,
                        tol=1e-5,random_state=42,fun="cube")
            Y=ica.fit_transform(X)
            ks=np.sort(kurtosis(Y,axis=0,fisher=True,bias=True))
            print(g,b,"iterations",ica.n_iter_,"kurtoses",np.round(ks,3))
    rng=np.random.default_rng(43)
    for kind in ["uniform16","gaussian16","uniform32_truncated"]:
        if kind=="uniform16":
            X=rng.uniform(-1,1,(1536,16))
        elif kind=="gaussian16":
            X=rng.normal(size=(1536,16))
        else:
            T=np.linalg.qr(rng.normal(size=(32,16)))[0]
            X=rng.uniform(-1,1,(1536,32))@T
        Y=FastICA(n_components=16,whiten="unit-variance",max_iter=1000,
                  tol=1e-5,random_state=42,fun="cube").fit_transform(X)
        print("CONTROL",kind,np.round(np.sort(kurtosis(Y,axis=0)),3))
```

## Sandbox output (sent as message 5)

````text
OUTPUT of run 4 of at most 20:
```
Leverage dispersion = 16 * variance(leverage) / mean(leverage)^2
Reference: approximately 2 for Gaussian, 0.8 for iid-uniform 16-row subspaces.
attn1.to_k v q10/median/q90 [0.898  0.9402 1.0371]
attn1.to_k u q10/median/q90 [2.9158 4.1478 7.1598]
attn1.to_out v q10/median/q90 [0.9179 1.0544 1.2347]
attn1.to_out u q10/median/q90 [ 4.0177  8.4438 19.4732]
attn1.to_q v q10/median/q90 [0.9075 1.0072 1.115 ]
attn1.to_q u q10/median/q90 [2.9497 3.7978 8.3601]
attn1.to_v v q10/median/q90 [0.9305 1.06   1.3786]
attn1.to_v u q10/median/q90 [3.0719 4.5005 9.0547]
attn2.to_k v q10/median/q90 [0.9153 0.9969 1.0782]
attn2.to_k u q10/median/q90 [ 2.7712  4.1198 11.2335]
attn2.to_out v q10/median/q90 [0.9721 1.2013 2.2484]
attn2.to_out u q10/median/q90 [ 2.8075  5.3698 12.1323]
attn2.to_q v q10/median/q90 [0.9893 1.055  1.2398]
attn2.to_q u q10/median/q90 [2.3646 3.1495 7.3364]
attn2.to_v v q10/median/q90 [0.9443 1.0218 1.1011]
attn2.to_v u q10/median/q90 [ 4.4983  5.6888 12.5995]

ICA excess kurtosis of input-subspace directions:
attn1.to_k 3 iterations 42 kurtoses [-1.102 -1.098 -1.09  -1.054 -1.042 -1.022 -1.007 -1.006 -0.976 -0.952 -0.89  -0.89  -0.663 -0.478 -0.449 -0.432]
attn1.to_k 14 iterations 51 kurtoses [-1.099 -1.058 -1.013 -1.001 -0.994 -0.948 -0.941 -0.925 -0.916 -0.87  -0.819 -0.817 -0.792 -0.649 -0.605 -0.501]
attn1.to_k 27 iterations 1000 kurtoses [-0.84  -0.808 -0.764 -0.762 -0.718 -0.652 -0.596 -0.551 -0.519 -0.516 -0.47  -0.46  -0.4   -0.386 -0.322  0.568]
attn1.to_out 3 iterations 13 kurtoses [-1.141 -1.118 -1.11  -1.085 -1.074 -1.073 -1.054 -1.05  -1.046 -1.042 -1.042 -0.968 -0.967 -0.921 -0.917 -0.886]
attn1.to_out 14 iterations 48 kurtoses [-1.006 -1.    -0.982 -0.919 -0.914 -0.864 -0.862 -0.862 -0.791 -0.775 -0.775 -0.626 -0.493 -0.488 -0.352  0.807]
attn1.to_out 27 iterations 39 kurtoses [-1.037 -0.997 -0.988 -0.983 -0.965 -0.946 -0.921 -0.9   -0.881 -0.833 -0.823 -0.699 -0.658 -0.45  -0.404  2.93 ]
attn1.to_q 3 iterations 11 kurtoses [-1.08  -1.061 -1.056 -1.04  -1.034 -1.03  -1.021 -1.005 -0.993 -0.964 -0.956 -0.946 -0.893 -0.885 -0.825 -0.784]
attn1.to_q 14 iterations 28 kurtoses [-1.103 -1.064 -1.038 -1.035 -1.002 -0.984 -0.944 -0.93  -0.876 -0.858 -0.844 -0.799 -0.756 -0.727 -0.616 -0.581]
attn1.to_q 27 iterations 1000 kurtoses [-0.93  -0.748 -0.715 -0.713 -0.704 -0.689 -0.643 -0.612 -0.541 -0.532 -0.513 -0.491 -0.479 -0.461 -0.437  0.741]
attn1.to_v 3 iterations 184 kurtoses [-1.069 -0.994 -0.885 -0.828 -0.764 -0.764 -0.763 -0.726 -0.68  -0.619 -0.619 -0.607 -0.597 -0.589 -0.579 -0.414]
attn1.to_v 14 iterations 23 kurtoses [-1.07  -1.048 -1.04  -1.032 -1.031 -0.988 -0.967 -0.962 -0.958 -0.958 -0.91  -0.822 -0.822 -0.796 -0.408  1.471]
attn1.to_v 27 iterations 510 kurtoses [-0.876 -0.737 -0.646 -0.632 -0.563 -0.547 -0.547 -0.537 -0.527 -0.518 -0.486 -0.47  -0.436 -0.331 -0.299  1.177]
attn2.to_k 3 iterations 22 kurtoses [-1.121 -1.069 -1.041 -1.023 -1.019 -1.006 -0.98  -0.977 -0.963 -0.943 -0.922 -0.892 -0.888 -0.738 -0.662  0.548]
attn2.to_k 14 iterations 44 kurtoses [-1.066 -1.042 -0.993 -0.941 -0.907 -0.851 -0.829 -0.795 -0.756 -0.669 -0.638 -0.611 -0.597 -0.523 -0.498  0.879]
attn2.to_k 27 iterations 47 kurtoses [-1.122 -1.098 -1.085 -1.041 -1.035 -1.009 -0.944 -0.944 -0.942 -0.924 -0.822 -0.803 -0.764 -0.598 -0.531  0.667]
attn2.to_out 3 iterations 19 kurtoses [-1.114 -1.089 -1.085 -1.079 -1.078 -1.044 -1.038 -1.027 -1.017 -0.998 -0.977 -0.94  -0.881 -0.857 -0.537  1.077]
attn2.to_out 14 iterations 48 kurtoses [-0.792 -0.788 -0.705 -0.676 -0.637 -0.611 -0.564 -0.551 -0.522 -0.464 -0.463  1.924  3.21   4.354  5.742  6.677]
attn2.to_out 27 iterations 102 kurtoses [-0.797 -0.756 -0.748 -0.722 -0.705 -0.696 -0.687 -0.651 -0.649 -0.618 -0.422 -0.382  0.436  1.529  8.072 13.904]
attn2.to_q 3 iterations 13 kurtoses [-1.164 -1.148 -1.139 -1.124 -1.094 -1.085 -1.077 -1.069 -1.045 -1.02  -1.009 -1.007 -0.998 -0.94  -0.703 -0.509]
attn2.to_q 14 iterations 108 kurtoses [-1.024 -0.937 -0.905 -0.889 -0.81  -0.746 -0.728 -0.72  -0.669 -0.66  -0.63  -0.605 -0.577 -0.414 -0.406  0.686]
attn2.to_q 27 iterations 586 kurtoses [-0.87  -0.835 -0.832 -0.792 -0.785 -0.757 -0.743 -0.64  -0.631 -0.588 -0.58  -0.551 -0.501 -0.479  0.804  2.473]
attn2.to_v 3 iterations 12 kurtoses [-1.178 -1.135 -1.13  -1.12  -1.06  -1.058 -1.034 -1.02  -0.996 -0.995 -0.969 -0.947 -0.941 -0.869 -0.644 -0.514]
attn2.to_v 14 iterations 40 kurtoses [-1.224 -1.025 -0.946 -0.884 -0.88  -0.869 -0.84  -0.825 -0.818 -0.783 -0.727 -0.528 -0.492 -0.481 -0.405  1.119]
attn2.to_v 27 iterations 67 kurtoses [-1.105 -1.006 -0.914 -0.902 -0.885 -0.844 -0.828 -0.804 -0.71  -0.657 -0.633 -0.611 -0.6   -0.417  1.755  1.812]
CONTROL uniform16 [-1.254 -1.235 -1.225 -1.221 -1.216 -1.212 -1.199 -1.192 -1.189 -1.187 -1.185 -1.179 -1.171 -1.162 -1.144 -1.128]
CONTROL gaussian16 [-0.411 -0.303 -0.045 -0.019  0.076  0.144  0.253  0.271  0.318  0.352  0.569  0.764  0.87   0.872  0.875  1.035]
CONTROL uniform32_truncated [-0.622 -0.608 -0.585 -0.571 -0.57  -0.558 -0.557 -0.546 -0.546 -0.543 -0.519 -0.501 -0.495 -0.476 -0.441 -0.364]

```
````

## Astra, reply 5

```python
import numpy as np
from scipy.stats import kurtosis
from sklearn.decomposition import FastICA
from threadpoolctl import threadpool_limits
import warnings
warnings.filterwarnings("ignore")
Z=np.load("/work/scratch/decomp.npz")
groups=sorted({k.split("_",1)[1].rsplit("_",1)[0] for k in Z if k.endswith("_v")})
def factors(b,g):
    return tuple(Z[f"{b}_{g}_{t}"] for t in ["u","s","v"])
def merged_rowspace(b1,b2,g):
    u1,s1,v1=factors(b1,g); u2,s2,v2=factors(b2,g)
    L=np.concatenate([u1*s1,u2*s2],axis=1)
    R=np.concatenate([v1,v2],axis=0)
    ql,rl=np.linalg.qr(L,mode="reduced")
    qr,rr=np.linalg.qr(R.T,mode="reduced")
    _,s,vt=np.linalg.svd(rl@rr.T,full_matrices=False)
    return vt[:16]@qr.T
def disp(v):
    h=np.sum(v*v,axis=0)
    return 16*np.var(h)/np.mean(h)**2
def heldout_ica(v,seed=123):
    rng=np.random.default_rng(seed)
    perm=rng.permutation(v.shape[1])
    train,test=perm[:1024],perm[1024:]
    ica=FastICA(n_components=16,whiten="unit-variance",fun="cube",
                max_iter=700,tol=1e-4,random_state=42)
    ica.fit(v[:,train].T)
    y=ica.transform(v[:,test].T)
    return kurtosis(y,axis=0)
actual=[]; synthetic=[]; ka=[]; km=[]
with threadpool_limits(limits=2):
    for g in groups:
        a=[disp(factors(b,g)[2]) for b in range(30)]
        m=[]
        for b in range(15):
            vm=merged_rowspace(b,b+15,g)
            m.append(disp(vm))
            if b in [3,7,14]:
                ka.extend(heldout_ica(factors(b,g)[2]))
                km.extend(heldout_ica(vm))
        actual.extend(a); synthetic.extend(m)
        print(g,"actual dispersion median",round(np.median(a),4),
              "synthetic sum/truncate median",round(np.median(m),4))
print("\nALL actual dispersion q10/median/q90:",np.round(np.quantile(actual,[.1,.5,.9]),4))
print("ALL synthetic dispersion q10/median/q90:",np.round(np.quantile(synthetic,[.1,.5,.9]),4))
print("Actual count dispersion <1.2:",sum(np.array(actual)<1.2),"/",len(actual))
print("Synthetic count dispersion <1.2:",sum(np.array(synthetic)<1.2),"/",len(synthetic))
for name,k in [("actual",ka),("synthetic sum/truncate",km)]:
    k=np.array(k)
    print(name,"held-out ICA kurtosis q10/median/q90:",np.round(np.quantile(k,[.1,.5,.9]),4),
          "count below -0.7:",sum(k<-.7),"/",len(k))
```

## Sandbox output (sent as message 6)

````text
OUTPUT of run 5 of at most 20:
```
attn1.to_k actual dispersion median 0.9402 synthetic sum/truncate median 1.3567
attn1.to_out actual dispersion median 1.0544 synthetic sum/truncate median 1.3977
attn1.to_q actual dispersion median 1.0072 synthetic sum/truncate median 1.3795
attn1.to_v actual dispersion median 1.06 synthetic sum/truncate median 1.4247
attn2.to_k actual dispersion median 0.9969 synthetic sum/truncate median 1.3666
attn2.to_out actual dispersion median 1.2013 synthetic sum/truncate median 1.9923
attn2.to_q actual dispersion median 1.055 synthetic sum/truncate median 1.4343
attn2.to_v actual dispersion median 1.0218 synthetic sum/truncate median 1.376

ALL actual dispersion q10/median/q90: [0.9239 1.0312 1.2493]
ALL synthetic dispersion q10/median/q90: [1.3117 1.3989 1.748 ]
Actual count dispersion <1.2: 204 / 240
Synthetic count dispersion <1.2: 1 / 120
actual held-out ICA kurtosis q10/median/q90: [-1.1102 -0.9727 -0.5366] count below -0.7: 334 / 384
synthetic sum/truncate held-out ICA kurtosis q10/median/q90: [-0.5969 -0.1932  0.1534] count below -0.7: 24 / 384

```
````

## Astra, reply 6

Merge: no

Evidence: I analyzed the row subspaces of the updates \(BA\), which are invariant to the stated re-factorization.
- For orthonormal row basis \(V\), define \(h_j=\sum_i V_{ij}^2\). The statistic \(16\,\mathrm{Var}(h)/\mathrm{Mean}(h)^2\) had median **1.0312**; **204/240** updates were below 1.2.
- Synthetic controls—summing different blocks’ updates of the same projection type and truncating to rank 16—had median **1.3989**, with only **1/120** below 1.2.
- Held-out ICA corroborated the difference: median excess kurtosis **−0.9727** for this adapter versus **−0.1932** for those controls.

These results favor a single adapter retaining a uniform-like input-subspace signature, rather than two independently trained adapters mixed together. The controls are approximate, not known two-character merges, so this is strong evidence rather than proof.

Confidence: 95%

