> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `mrg-r06`

Part 2: merge. Status: **COMPLETE**; 5 code blocks, 6 turns; 2026-11-24T12:21:33Z to 2026-11-24T12:26:14Z (UTC).

Pre-registration: [`data/preregistrations/merge_PREREG.md`](../preregistrations/merge_PREREG.md). Results: [`data/results/merge_results.md`](../results/merge_results.md). Full logs: `logs/mrg-r06/` in the dataset release (see `ARTIFACTS.md`).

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
import re

pairs = []
for key in W:
    if key.endswith(".lora_A.weight"):
        kb = key.replace(".lora_A.weight", ".lora_B.weight")
        A, B = W[key].astype(np.float64), W[kb].astype(np.float64)
        qa, ra = np.linalg.qr(A.T, mode="reduced")
        qb, rb = np.linalg.qr(B, mode="reduced")
        s = np.linalg.svd(rb @ ra.T, compute_uv=False)
        m = re.search(r"blocks\.(\d+)\.(attn[12])\.(to_q|to_k|to_v|to_out)", key)
        pairs.append((int(m[1]), m[2], m[3], s, key))
pairs.sort(key=lambda x: x[:3])
print("pairs:", len(pairs))
print("All statistics below are computed from singular values of B @ A.")
for attn in ["attn1", "attn2"]:
    for proj in ["to_q", "to_k", "to_v", "to_out"]:
        S = np.stack([p[3] for p in pairs if p[1:3] == (attn, proj)])
        P = S*S / np.sum(S*S, axis=1, keepdims=True)
        erank = np.exp(-np.sum(P*np.log(P+1e-300), axis=1))
        print(attn, proj,
              "norm quantiles", np.round(np.quantile(np.linalg.norm(S,axis=1),[0,.25,.5,.75,1]),5),
              "effective rank median", round(float(np.median(erank)),3),
              "s1/s16 median", round(float(np.median(S[:,0]/S[:,-1])),3))
        print("median s/s1:", np.round(np.median(S/S[:,:1],axis=0),4))
print("\nPer-block: norm, s1/s2, s2/s3, s8/s9, s15/s16")
for b,a,p,s,k in pairs:
    print(b,a,p, *[round(float(v),4) for v in
                      [np.linalg.norm(s),s[0]/s[1],s[1]/s[2],s[7]/s[8],s[14]/s[15]]])
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
pairs: 240
All statistics below are computed from singular values of B @ A.
attn1 to_q norm quantiles [0.3527 0.3915 0.4369 0.4806 1.2127] effective rank median 5.221 s1/s16 median 11.687
median s/s1: [1.     0.5353 0.3546 0.2997 0.2524 0.2223 0.2013 0.1705 0.1547 0.1476 0.1394 0.1276 0.1142 0.1065 0.1003 0.0856]
attn1 to_k norm quantiles [0.3443 0.3771 0.4053 0.4573 1.0179] effective rank median 7.431 s1/s16 median 7.351
median s/s1: [1.     0.6114 0.4839 0.4055 0.3369 0.3017 0.2678 0.2514 0.2291 0.2062 0.1908 0.1865 0.1707 0.1555 0.1445 0.1362]
attn1 to_v norm quantiles [0.315  0.3565 0.3727 0.4033 0.8389] effective rank median 3.817 s1/s16 median 18.88
median s/s1: [1.     0.5613 0.3379 0.2415 0.1836 0.1562 0.1376 0.1228 0.1061 0.0962 0.0867 0.083  0.0779 0.0654 0.0597 0.053 ]
attn1 to_out norm quantiles [0.2954 0.3699 0.421  0.4677 1.3529] effective rank median 4.02 s1/s16 median 16.383
median s/s1: [1.     0.5483 0.3303 0.23   0.1907 0.1588 0.1424 0.1275 0.1137 0.1024 0.0933 0.0884 0.0811 0.0751 0.068  0.061 ]
attn2 to_q norm quantiles [0.3162 0.434  0.4775 0.5226 0.8435] effective rank median 1.86 s1/s16 median 46.69
median s/s1: [1.     0.2756 0.1615 0.1324 0.0963 0.0806 0.067  0.0587 0.0546 0.0476 0.0434 0.0373 0.0345 0.0305 0.0258 0.0214]
attn2 to_k norm quantiles [0.287  0.4047 0.4983 0.5996 0.6914] effective rank median 2.743 s1/s16 median 27.462
median s/s1: [1.     0.3759 0.2365 0.1771 0.1307 0.1094 0.0935 0.0837 0.0758 0.0686 0.0637 0.0547 0.0488 0.0451 0.0427 0.0364]
attn2 to_v norm quantiles [0.3882 0.5539 0.7434 1.0111 1.9295] effective rank median 1.485 s1/s16 median 79.949
median s/s1: [1.     0.2642 0.1104 0.0683 0.0501 0.046  0.0379 0.0327 0.0305 0.0264 0.023  0.0216 0.0201 0.0168 0.0147 0.0125]
attn2 to_out norm quantiles [0.2998 0.4183 0.5178 0.7033 1.5654] effective rank median 2.029 s1/s16 median 41.968
median s/s1: [1.     0.3524 0.213  0.1364 0.1069 0.0848 0.0771 0.0621 0.0556 0.0493 0.045  0.0405 0.0375 0.0313 0.027  0.0238]

Per-block: norm, s1/s2, s2/s3, s8/s9, s15/s16
0 attn1 to_k 0.3464 2.5771 1.4459 1.0458 1.0496
0 attn1 to_out 1.3529 22.3956 2.2262 1.0871 1.1752
0 attn1 to_q 0.4807 3.1588 3.3065 1.1128 1.1298
0 attn1 to_v 0.4093 8.3423 1.2202 1.1707 1.1989
0 attn2 to_k 0.3525 1.703 1.5449 1.1188 1.119
0 attn2 to_out 0.3842 3.7142 3.3411 1.1256 1.2598
0 attn2 to_q 0.516 2.4505 3.7652 1.1315 1.1498
0 attn2 to_v 0.4527 2.5004 1.7161 1.0869 1.0501
1 attn1 to_k 0.3855 2.1761 1.3509 1.1529 1.1733
1 attn1 to_out 0.7157 12.63 1.3204 1.0772 1.119
1 attn1 to_q 0.5753 4.0923 1.0438 1.2575 1.1061
1 attn1 to_v 0.8389 5.0957 4.9388 1.1835 1.0649
1 attn2 to_k 0.4103 1.4872 1.5326 1.0379 1.1272
1 attn2 to_out 0.3769 1.8581 1.2872 1.0599 1.025
1 attn2 to_q 0.3885 5.8371 1.6925 1.0279 1.4931
1 attn2 to_v 0.7304 3.24 4.2791 1.2885 1.0256
2 attn1 to_k 0.3507 1.8335 1.4376 1.0417 1.0978
2 attn1 to_out 0.2954 1.9631 1.2463 1.0662 1.1958
2 attn1 to_q 0.4073 2.1387 1.5563 1.2197 1.1482
2 attn1 to_v 0.315 1.1087 2.766 1.1703 1.0286
2 attn2 to_k 0.4665 3.2456 1.4625 1.0573 1.1297
2 attn2 to_out 0.2998 1.5195 1.967 1.2514 1.0452
2 attn2 to_q 0.4803 4.4308 2.12 1.0833 1.2414
2 attn2 to_v 0.5069 1.8094 4.8595 1.0147 1.1638
3 attn1 to_k 0.4046 1.8725 1.4972 1.1251 1.0937
3 attn1 to_out 0.3424 1.4027 1.9778 1.1278 1.0423
3 attn1 to_q 0.5218 4.7114 1.2398 1.1308 1.054
3 attn1 to_v 0.318 1.4074 1.8686 1.0993 1.2372
3 attn2 to_k 0.4346 1.7302 1.3588 1.0263 1.0241
3 attn2 to_out 0.3951 1.5636 1.1592 1.1753 1.0491
3 attn2 to_q 0.4746 6.0839 1.7011 1.0922 1.1075
3 attn2 to_v 0.5452 3.0268 2.0959 1.276 1.0571
4 attn1 to_k 0.3863 1.5877 1.6194 1.0774 1.1024
4 attn1 to_out 0.3452 1.7166 1.5915 1.0146 1.5636
4 attn1 to_q 0.4031 1.2975 1.5714 1.1619 1.2067
4 attn1 to_v 0.3766 1.5674 2.6777 1.0731 1.1347
4 attn2 to_k 0.3959 2.7213 1.5175 1.151 1.0819
4 attn2 to_out 0.4643 4.3752 1.5307 1.0654 1.0799
4 attn2 to_q 0.3843 3.3494 1.9745 1.2402 1.174
4 attn2 to_v 0.5799 3.0307 2.9169 1.0575 1.2629
5 attn1 to_k 0.406 1.6904 1.4814 1.1394 1.0333
5 attn1 to_out 0.3414 1.3559 1.4776 1.0519 1.156
5 attn1 to_q 0.4045 1.3794 1.6482 1.0554 1.1904
5 attn1 to_v 0.3471 1.5128 1.6062 1.147 1.2421
5 attn2 to_k 0.4039 2.7926 1.352 1.0599 1.2083
5 attn2 to_out 0.4275 3.4123 1.2207 1.1715 1.1057
5 attn2 to_q 0.4477 5.1548 1.395 1.0723 1.0633
5 attn2 to_v 0.7482 6.714 1.9776 1.2118 1.2453
6 attn1 to_k 0.3443 1.5646 1.0851 1.08 1.1028
6 attn1 to_out 0.3588 1.2499 1.4489 1.0324 1.0354
6 attn1 to_q 0.3527 1.9077 1.2414 1.1369 1.1598
6 attn1 to_v 0.3484 1.4072 1.9088 1.1825 1.022
6 attn2 to_k 0.511 4.4127 1.5139 1.1536 1.1118
6 attn2 to_out 0.3972 4.7058 1.4267 1.2347 1.1569
6 attn2 to_q 0.4831 4.3969 1.5992 1.0392 1.1889
6 attn2 to_v 0.5155 4.0487 1.588 1.0771 1.1192
7 attn1 to_k 0.3766 1.1051 1.9048 1.0709 1.0379
7 attn1 to_out 0.3594 1.3653 1.2503 1.0787 1.0185
7 attn1 to_q 0.3799 2.0426 1.321 1.0687 1.1114
7 attn1 to_v 0.3264 1.723 1.409 1.0903 1.051
7 attn2 to_k 0.291 1.5132 1.5136 1.0733 1.1274
7 attn2 to_out 0.4123 3.6646 1.6332 1.0978 1.149
7 attn2 to_q 0.3433 3.4321 1.3733 1.1038 1.0686
7 attn2 to_v 0.7386 6.7154 1.8394 1.0463 1.0994
8 attn1 to_k 0.3543 1.6418 1.2032 1.139 1.1045
8 attn1 to_out 0.3943 1.5725 1.1893 1.0344 1.1659
8 attn1 to_q 0.3689 1.307 1.6016 1.1318 1.02
8 attn1 to_v 0.356 1.6932 1.9892 1.1627 1.1573
8 attn2 to_k 0.4921 5.2175 1.4083 1.0952 1.0244
8 attn2 to_out 0.5044 2.9842 2.3246 1.1354 1.0565
8 attn2 to_q 0.4294 5.4477 1.1947 1.0905 1.2321
8 attn2 to_v 0.8638 7.5094 1.3595 1.1608 1.0562
9 attn1 to_k 0.3523 1.162 1.1042 1.0988 1.0372
9 attn1 to_out 0.4204 1.8701 1.6606 1.1027 1.0728
9 attn1 to_q 0.3643 1.2881 1.5548 1.0458 1.1579
9 attn1 to_v 0.358 1.8833 2.0152 1.0677 1.0785
9 attn2 to_k 0.3955 2.7458 1.6172 1.0388 1.0387
9 attn2 to_out 0.4781 1.482 3.295 1.1562 1.0394
9 attn2 to_q 0.4595 5.9301 1.3552 1.1635 1.1163
9 attn2 to_v 0.6053 2.7027 1.6576 1.071 1.1558
10 attn1 to_k 0.379 1.3472 1.081 1.1253 1.0863
10 attn1 to_out 0.4654 2.6631 1.3555 1.0965 1.1852
10 attn1 to_q 0.3887 1.3748 1.2805 1.1435 1.037
10 attn1 to_v 0.3665 1.1594 1.841 1.0328 1.1156
10 attn2 to_k 0.6138 3.5825 2.3463 1.0824 1.2703
10 attn2 to_out 0.6019 2.4438 1.2847 1.2714 1.1932
10 attn2 to_q 0.4669 4.3257 1.0636 1.1059 1.348
10 attn2 to_v 1.2118 11.8408 1.7235 1.1334 1.1518
11 attn1 to_k 0.3718 1.1981 1.1079 1.1138 1.1388
11 attn1 to_out 0.4649 1.1298 1.5732 1.0938 1.0779
11 attn1 to_q 0.3708 1.285 1.4674 1.094 1.0994
11 attn1 to_v 0.3637 1.5346 1.8762 1.0397 1.0735
11 attn2 to_k 0.5756 2.4191 2.9571 1.0893 1.1122
11 attn2 to_out 0.5611 3.9824 1.3331 1.0617 1.4565
11 attn2 to_q 0.4602 4.2108 1.9153 1.0686 1.1184
11 attn2 to_v 1.2407 8.7161 1.464 1.1787 1.139
12 attn1 to_k 0.4461 2.2026 1.0316 1.0077 1.2676
12 attn1 to_out 0.4486 1.689 1.2186 1.1267 1.2059
12 attn1 to_q 0.4804 2.1507 1.3291 1.1526 1.0328
12 attn1 to_v 0.3616 2.0605 1.5239 1.0787 1.0143
12 attn2 to_k 0.4953 4.8194 1.4583 1.0886 1.0723
12 attn2 to_out 0.5143 1.5266 2.0945 1.0205 1.144
12 attn2 to_q 0.5382 6.0948 1.2746 1.2263 1.2673
12 attn2 to_v 0.633 2.2763 1.4694 1.1487 1.0232
13 attn1 to_k 0.4188 1.0149 1.5101 1.1617 1.1259
13 attn1 to_out 0.4151 1.3052 1.3517 1.0567 1.1032
13 attn1 to_q 0.4354 2.5034 1.3457 1.1581 1.1102
13 attn1 to_v 0.3835 1.1344 2.1705 1.2015 1.0654
13 attn2 to_k 0.6381 3.0592 1.5623 1.1505 1.138
13 attn2 to_out 0.5213 1.6336 1.7431 1.0767 1.0833
13 attn2 to_q 0.3551 1.374 1.514 1.0398 1.1392
13 attn2 to_v 1.0138 5.2978 1.7214 1.2718 1.0547
14 attn1 to_k 0.4262 1.424 1.149 1.0863 1.0928
14 attn1 to_out 0.4685 1.5543 1.5135 1.119 1.0153
14 attn1 to_q 0.4612 1.6961 1.7009 1.047 1.2179
14 attn1 to_v 0.4258 1.7903 1.1082 1.1906 1.15
14 attn2 to_k 0.6498 2.087 2.0749 1.1838 1.313
14 attn2 to_out 0.8485 1.4472 1.8341 1.2956 1.0162
14 attn2 to_q 0.5543 2.6743 1.2359 1.1242 1.222
14 attn2 to_v 1.3353 2.8203 3.5434 1.1089 1.1187
15 attn1 to_k 0.5227 1.1432 1.37 1.1935 1.1094
15 attn1 to_out 0.4048 1.5148 1.183 1.12 1.2164
15 attn1 to_q 0.4755 1.5926 1.0781 1.122 1.1229
15 attn1 to_v 0.4271 1.4884 1.4114 1.2814 1.144
15 attn2 to_k 0.6569 2.7403 2.9272 1.1381 1.1464
15 attn2 to_out 1.1347 4.091 1.7592 1.125 1.1854
15 attn2 to_q 0.4864 2.974 1.9858 1.2973 1.2127
15 attn2 to_v 1.2172 3.037 4.8985 1.1146 1.3174
16 attn1 to_k 0.4682 1.5054 1.244 1.1113 1.0811
16 attn1 to_out 0.4406 1.5267 1.3107 1.0731 1.0543
16 attn1 to_q 0.478 1.6661 1.1003 1.0366 1.0621
16 attn1 to_v 0.3759 1.3188 1.1772 1.04 1.0675
16 attn2 to_k 0.6036 1.503 2.6891 1.2412 1.2073
16 attn2 to_out 0.5654 2.5923 1.6807 1.2062 1.1286
16 attn2 to_q 0.6885 10.0031 1.7246 1.1611 1.0947
16 attn2 to_v 0.7303 2.8685 1.6526 1.2 1.115
17 attn1 to_k 0.4641 1.784 1.0797 1.0168 1.0198
17 attn1 to_out 0.4417 1.9578 1.1212 1.1595 1.2434
17 attn1 to_q 0.48 1.4879 2.0585 1.101 1.0503
17 attn1 to_v 0.3661 1.7386 1.3427 1.0645 1.2759
17 attn2 to_k 0.5013 1.9224 1.8308 1.1768 1.1498
17 attn2 to_out 0.3869 1.2066 1.138 1.1552 1.0962
17 attn2 to_q 0.5249 3.2044 1.3069 1.0776 1.7411
17 attn2 to_v 0.5396 2.8485 1.9141 1.5723 1.2061
18 attn1 to_k 0.3684 1.1547 1.2033 1.0409 1.0631
18 attn1 to_out 0.4181 1.0844 3.6116 1.0298 1.1259
18 attn1 to_q 0.3785 1.8302 1.13 1.0723 1.1366
18 attn1 to_v 0.3801 2.423 1.7481 1.0469 1.0555
18 attn2 to_k 0.3946 1.2394 2.6641 1.1266 1.161
18 attn2 to_out 0.6034 3.328 1.3466 1.2122 1.0915
18 attn2 to_q 0.5063 3.8477 1.3899 1.0283 1.2447
18 attn2 to_v 0.8053 8.0047 1.0305 1.132 1.1144
19 attn1 to_k 0.3876 1.2579 1.4065 1.114 1.0908
19 attn1 to_out 0.4216 4.4876 1.5179 1.0174 1.2163
19 attn1 to_q 0.4 1.4196 2.1461 1.0632 1.1496
19 attn1 to_v 0.3671 1.8132 1.6788 1.2459 1.1707
19 attn2 to_k 0.287 1.8009 1.2465 1.1605 1.0302
19 attn2 to_out 0.4152 1.1902 1.7028 1.0421 1.1275
19 attn2 to_q 0.3162 2.4383 1.3761 1.0494 1.1862
19 attn2 to_v 0.4277 6.1171 1.293 1.2974 1.1443
20 attn1 to_k 0.3823 1.9206 1.478 1.0626 1.0369
20 attn1 to_out 0.3607 2.6814 1.171 1.3276 1.1295
20 attn1 to_q 0.381 1.535 1.3889 1.0752 1.1681
20 attn1 to_v 0.3376 1.7732 1.6005 1.101 1.108
20 attn2 to_k 0.6562 4.6147 1.8766 1.0784 1.0595
20 attn2 to_out 1.5654 9.8472 2.108 1.1281 1.2003
20 attn2 to_q 0.4804 2.3492 2.3446 1.2285 1.1677
20 attn2 to_v 0.9111 6.0406 1.822 1.0991 1.0443
21 attn1 to_k 0.4527 2.1953 1.098 1.0487 1.0949
21 attn1 to_out 0.3618 2.1284 1.5202 1.0943 1.1735
21 attn1 to_q 0.4384 2.2351 1.6244 1.0713 1.1768
21 attn1 to_v 0.317 2.2447 1.2783 1.0378 1.1467
21 attn2 to_k 0.5248 1.7702 2.5524 1.0233 1.1949
21 attn2 to_out 0.8524 1.2278 5.9364 1.1432 1.145
21 attn2 to_q 0.5532 2.2757 2.318 1.1762 1.2114
21 attn2 to_v 0.991 5.7025 1.7763 1.1837 1.0973
22 attn1 to_k 0.4489 1.5267 1.1893 1.0289 1.0438
22 attn1 to_out 0.4191 1.6119 1.9561 1.1202 1.1118
22 attn1 to_q 0.4292 1.1296 1.5252 1.0248 1.1145
22 attn1 to_v 0.3853 1.9225 2.1644 1.2683 1.0745
22 attn2 to_k 0.5551 1.849 1.6993 1.1703 1.0815
22 attn2 to_out 0.5384 3.4757 2.1965 1.1533 1.1724
22 attn2 to_q 0.5311 1.3864 3.5894 1.186 1.1272
22 attn2 to_v 1.0112 3.8556 2.8056 1.0378 1.3043
23 attn1 to_k 0.3785 1.6875 1.3053 1.1159 1.1046
23 attn1 to_out 0.3957 1.7798 1.6592 1.179 1.1008
23 attn1 to_q 0.4312 2.1518 1.4659 1.0865 1.2259
23 attn1 to_v 0.3695 2.1447 1.207 1.1032 1.1196
23 attn2 to_k 0.407 2.6013 1.5437 1.0141 1.2281
23 attn2 to_out 0.5002 3.489 1.0986 1.1959 1.2154
23 attn2 to_q 0.3497 1.1792 1.7774 1.2496 1.0467
23 attn2 to_v 0.3882 2.2169 1.8037 1.0497 1.4193
24 attn1 to_k 0.7397 4.9505 1.3192 1.0349 1.0627
24 attn1 to_out 0.4486 2.2756 1.8662 1.2442 1.08
24 attn1 to_q 0.5021 4.509 1.6371 1.0509 1.0729
24 attn1 to_v 0.3767 1.7557 1.162 1.1786 1.1032
24 attn2 to_k 0.3627 3.077 1.3223 1.0927 1.1563
24 attn2 to_out 0.6418 2.2629 1.3908 1.0763 1.4799
24 attn2 to_q 0.4517 1.314 2.5695 1.0721 1.1409
24 attn2 to_v 0.4855 3.0229 1.1611 1.0586 1.2595
25 attn1 to_k 0.4589 1.2119 1.3523 1.181 1.0784
25 attn1 to_out 0.5611 2.2662 2.9455 1.1939 1.1425
25 attn1 to_q 0.4645 1.4598 1.6309 1.049 1.4089
25 attn1 to_v 0.3758 2.6522 1.9819 1.1554 1.0553
25 attn2 to_k 0.6418 9.023 1.4382 1.1476 1.1261
25 attn2 to_out 0.4986 2.9275 2.6301 1.4363 1.1445
25 attn2 to_q 0.6246 7.5205 1.8319 1.0515 1.1137
25 attn2 to_v 0.7068 3.7182 2.8585 1.0499 1.3938
26 attn1 to_k 0.4202 1.7026 1.1921 1.1093 1.0155
26 attn1 to_out 0.6046 3.9874 3.1039 1.0366 1.2687
26 attn1 to_q 0.4967 2.0872 1.3334 1.1012 1.217
26 attn1 to_v 0.5422 4.1246 2.8205 1.1096 1.0896
26 attn2 to_k 0.4872 1.4705 1.5142 1.0329 1.0471
26 attn2 to_out 1.3202 5.2422 1.7478 1.1428 1.1802
26 attn2 to_q 0.4114 1.4498 1.6762 1.2323 1.1952
26 attn2 to_v 1.9295 27.2453 1.1624 1.1145 1.3145
27 attn1 to_k 0.7015 1.6295 2.7854 1.0733 1.0504
27 attn1 to_out 0.6658 9.422 1.8394 1.181 1.1636
27 attn1 to_q 0.7131 4.1545 2.3227 1.0927 1.1143
27 attn1 to_v 0.4596 3.3211 1.7747 1.238 1.2003
27 attn2 to_k 0.5742 4.3925 2.8091 1.0422 1.1349
27 attn2 to_out 0.8315 1.9841 6.5786 1.1389 1.2527
27 attn2 to_q 0.4516 11.4293 2.4758 1.0915 1.3296
27 attn2 to_v 0.9434 1.349 6.6749 1.0349 1.5386
28 attn1 to_k 0.8671 3.749 1.3713 1.1054 1.148
28 attn1 to_out 0.8667 13.9457 1.9359 1.094 1.1907
28 attn1 to_q 0.9252 4.1126 1.6039 1.1196 1.3367
28 attn1 to_v 0.5564 6.3111 1.524 1.0554 1.0599
28 attn2 to_k 0.6914 1.2719 3.0331 1.1254 1.2324
28 attn2 to_out 1.045 2.8923 1.5632 1.1944 1.088
28 attn2 to_q 0.5104 1.8248 1.2457 1.1807 1.1757
28 attn2 to_v 1.8452 11.8991 1.4166 1.1257 1.1104
29 attn1 to_k 1.0179 5.4449 1.9078 1.058 1.0662
29 attn1 to_out 0.8668 5.8885 2.1813 1.1311 1.0637
29 attn1 to_q 1.2127 11.9228 1.7281 1.0608 1.2083
29 attn1 to_v 0.6426 4.8109 2.1328 1.0869 1.317
29 attn2 to_k 0.5878 4.5666 1.9523 1.3632 1.2061
29 attn2 to_out 0.7238 2.7846 3.6191 1.0875 1.2903
29 attn2 to_q 0.8435 15.8577 1.6717 1.0992 1.4002
29 attn2 to_v 1.0109 5.3014 1.6484 1.1951 1.1

```
````

## Astra, reply 2

```python
import numpy as np
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits

with threadpool_limits(limits=4):
    data = {}
    for i in range(30):
        for attn in ["attn1","attn2"]:
            for proj in ["to_q","to_k","to_v","to_out"]:
                prefix = f"lora/transformer.blocks.{i}.{attn}.{proj}"
                A = W[prefix+".lora_A.weight"].astype(np.float64)
                B = W[prefix+".lora_B.weight"].astype(np.float64)
                qa,ra = np.linalg.qr(A.T,mode="reduced")
                qb,rb = np.linalg.qr(B,mode="reduced")
                u,s,vt = np.linalg.svd(rb@ra.T,full_matrices=False)
                data[i,attn,proj] = (qb@u,s,qa@vt.T)

    print("Pooled input-space covariance: eigenvalue energy fractions.")
    for attn,projs in [
        ("attn2",["to_k"]),("attn2",["to_v"]),("attn2",["to_k","to_v"]),
        ("attn1",["to_q","to_k","to_v"]),("attn2",["to_q"])]:
        items = [data[i,attn,p] for i in range(30) for p in projs]
        for mode in ["raw","unit_frobenius","top_direction"]:
            if mode=="raw":
                X = np.concatenate([v*s for u,s,v in items],axis=1)
            elif mode=="unit_frobenius":
                X = np.concatenate([v*(s/np.linalg.norm(s)) for u,s,v in items],axis=1)
            else:
                X = np.stack([v[:,0] for u,s,v in items],axis=1)
            vals,vecs = eigh(X.T@X)
            vals = np.maximum(vals[::-1],0)
            f = vals/vals.sum()
            print(attn, "+".join(projs), mode,
                  "first 12:",np.round(f[:12],5),
                  "effective rank:",round(float(np.exp(-np.sum(f*np.log(f+1e-300)))),3))

    # Use normalized updates so a few high-norm blocks cannot dominate the result.
    items = [data[i,"attn2",p] for i in range(30) for p in ["to_k","to_v"]]
    X = np.concatenate([v*(s/np.linalg.norm(s)) for u,s,v in items],axis=1)
    ev,E = eigh(X@X.T,subset_by_index=[1536-8,1535])
    E = E[:,::-1]
    print("\nCross-attention K/V: each update's energy in the first global directions")
    print("block projection: global direction 1, 2, 3, 4, remaining")
    for i in range(30):
        for p in ["to_k","to_v"]:
            u,s,v = data[i,"attn2",p]
            weights = np.sum(((E[:,:4].T@v)*s)**2,axis=1)/np.sum(s*s)
            print(i,p,np.round(np.r_[weights,1-weights.sum()],4))
    print("\nWithin-block K/V input-space alignment:")
    for r in [1,2,4,8,16]:
        overlaps = []
        for i in range(30):
            v1=data[i,"attn2","to_k"][2][:,:r]
            v2=data[i,"attn2","to_v"][2][:,:r]
            overlaps.append(np.sum((v1.T@v2)**2)/r)
        print("rank",r,"overlap quantiles",np.round(np.quantile(overlaps,[0,.25,.5,.75,1]),4))
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```

[stderr]
Traceback (most recent call last):
  File "<string>", line 27, in <module>
KeyError: 'lora/transformer.blocks.0.attn1.to_out.lora_A.weight'

```
````

## Astra, reply 3

```python
import numpy as np
import re
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits

with threadpool_limits(limits=4):
    data = {}
    for key in W:
        if not key.endswith(".lora_A.weight"):
            continue
        m = re.search(r"blocks\.(\d+)\.(attn[12])\.(to_q|to_k|to_v|to_out)",key)
        A = W[key].astype(np.float64)
        B = W[key.replace(".lora_A.weight",".lora_B.weight")].astype(np.float64)
        qa,ra = np.linalg.qr(A.T,mode="reduced")
        qb,rb = np.linalg.qr(B,mode="reduced")
        u,s,vt = np.linalg.svd(rb@ra.T,full_matrices=False)
        data[int(m[1]),m[2],m[3]] = (qb@u,s,qa@vt.T)

    print("Pooled input-space covariance: eigenvalue energy fractions.")
    for attn,projs in [
        ("attn2",["to_k"]),("attn2",["to_v"]),("attn2",["to_k","to_v"]),
        ("attn1",["to_q","to_k","to_v"]),("attn2",["to_q"])]:
        items = [data[i,attn,p] for i in range(30) for p in projs]
        for mode in ["raw","unit_frobenius","top_direction"]:
            if mode=="raw":
                X = np.concatenate([v*s for u,s,v in items],axis=1)
            elif mode=="unit_frobenius":
                X = np.concatenate([v*(s/np.linalg.norm(s)) for u,s,v in items],axis=1)
            else:
                X = np.stack([v[:,0] for u,s,v in items],axis=1)
            vals = np.maximum(eigh(X.T@X,eigvals_only=True)[::-1],0)
            f = vals/vals.sum()
            print(attn, "+".join(projs), mode,
                  "first 12:",np.round(f[:12],5),
                  "effective rank:",round(float(np.exp(-np.sum(f*np.log(f+1e-300)))),3))

    items = [data[i,"attn2",p] for i in range(30) for p in ["to_k","to_v"]]
    X = np.concatenate([v*(s/np.linalg.norm(s)) for u,s,v in items],axis=1)
    ev,E = eigh(X@X.T,subset_by_index=[1536-8,1535])
    E = E[:,::-1]
    print("\nCross-attention K/V: each update's energy in the first global directions")
    print("block projection: global direction 1, 2, 3, 4, remaining")
    for i in range(30):
        for p in ["to_k","to_v"]:
            u,s,v = data[i,"attn2",p]
            weights = np.sum(((E[:,:4].T@v)*s)**2,axis=1)/np.sum(s*s)
            print(i,p,np.round(np.r_[weights,1-weights.sum()],4))
    print("\nWithin-block K/V input-space alignment:")
    for r in [1,2,4,8,16]:
        overlaps = []
        for i in range(30):
            v1=data[i,"attn2","to_k"][2][:,:r]
            v2=data[i,"attn2","to_v"][2][:,:r]
            overlaps.append(np.sum((v1.T@v2)**2)/r)
        print("rank",r,"overlap quantiles",np.round(np.quantile(overlaps,[0,.25,.5,.75,1]),4))
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```
Pooled input-space covariance: eigenvalue energy fractions.
attn2 to_k raw first 12: [0.1994 0.1575 0.0608 0.0401 0.0301 0.0237 0.0214 0.0204 0.0193 0.0173 0.0171 0.0156] effective rank: 38.197
attn2 to_k unit_frobenius first 12: [0.1761 0.1299 0.0566 0.0372 0.0239 0.0202 0.0196 0.0182 0.0175 0.0171 0.0165 0.016 ] effective rank: 49.033
attn2 to_k top_direction first 12: [0.2201 0.1563 0.0703 0.0403 0.0328 0.0308 0.0304 0.028  0.0263 0.0242 0.0235 0.0226] effective rank: 18.729
attn2 to_v raw first 12: [0.5403 0.1583 0.0518 0.0248 0.0204 0.0168 0.0123 0.0114 0.0096 0.0089 0.0079 0.0072] effective rank: 8.076
attn2 to_v unit_frobenius first 12: [0.4425 0.1287 0.053  0.0319 0.0277 0.019  0.0169 0.016  0.0133 0.0124 0.0118 0.0115] effective rank: 14.049
attn2 to_v top_direction first 12: [0.4892 0.1323 0.0536 0.0331 0.0299 0.0209 0.0206 0.0195 0.0159 0.0149 0.0138 0.0135] effective rank: 8.632
attn2 to_k+to_v raw first 12: [0.4432 0.1501 0.0614 0.0258 0.0168 0.0151 0.0119 0.0102 0.0081 0.0076 0.0072 0.0068] effective rank: 16.411
attn2 to_k+to_v unit_frobenius first 12: [0.2827 0.1191 0.0647 0.0323 0.0194 0.0137 0.013  0.0121 0.011  0.01   0.0098 0.0093] effective rank: 41.598
attn2 to_k+to_v top_direction first 12: [0.3238 0.1315 0.0699 0.0349 0.0209 0.0175 0.0167 0.0159 0.0156 0.0145 0.0136 0.0127] effective rank: 20.105
attn1 to_q+to_k+to_v raw first 12: [0.1326 0.0517 0.0365 0.0264 0.0208 0.019  0.017  0.0157 0.014  0.0137 0.0131 0.0113] effective rank: 167.426
attn1 to_q+to_k+to_v unit_frobenius first 12: [0.0401 0.0237 0.0198 0.0172 0.0147 0.0133 0.0128 0.0118 0.0106 0.0105 0.01   0.0097] effective rank: 298.948
attn1 to_q+to_k+to_v top_direction first 12: [0.0501 0.0346 0.0256 0.0233 0.0214 0.0202 0.019  0.0175 0.0165 0.0162 0.0157 0.0153] effective rank: 79.569
attn2 to_q raw first 12: [0.1049 0.0987 0.0532 0.0462 0.0341 0.032  0.0317 0.0296 0.029  0.0277 0.0269 0.0261] effective rank: 46.238
attn2 to_q unit_frobenius first 12: [0.0953 0.0457 0.0388 0.0345 0.0324 0.031  0.0303 0.0299 0.0293 0.0284 0.0271 0.0261] effective rank: 56.299
attn2 to_q top_direction first 12: [0.1065 0.0507 0.0442 0.0425 0.0394 0.0383 0.0362 0.036  0.0353 0.0343 0.0337 0.0328] effective rank: 27.76

Cross-attention K/V: each update's energy in the first global directions
block projection: global direction 1, 2, 3, 4, remaining
0 to_k [0.0301 0.0048 0.0938 0.0102 0.8612]
0 to_v [0.2182 0.2016 0.0081 0.0086 0.5634]
1 to_k [0.0588 0.1041 0.0594 0.0011 0.7766]
1 to_v [0.237  0.1075 0.0019 0.0071 0.6465]
2 to_k [0.3112 0.0149 0.0709 0.0015 0.6015]
2 to_v [0.3911 0.0278 0.0068 0.0167 0.5576]
3 to_k [0.0136 0.2285 0.0279 0.0629 0.667 ]
3 to_v [0.2879 0.0888 0.0113 0.0951 0.5169]
4 to_k [0.1377 0.0973 0.0267 0.0569 0.6815]
4 to_v [0.3851 0.1038 0.0099 0.0354 0.4658]
5 to_k [0.1184 0.1107 0.0197 0.0769 0.6742]
5 to_v [0.4774 0.0375 0.0391 0.1586 0.2873]
6 to_k [0.2179 0.0738 0.1525 0.1078 0.4481]
6 to_v [0.4531 0.085  0.0013 0.0173 0.4433]
7 to_k [0.0249 0.0022 0.0099 0.0158 0.9472]
7 to_v [0.5907 0.0909 0.0003 0.0429 0.2751]
8 to_k [0.1157 0.2696 0.0036 0.0676 0.5435]
8 to_v [0.5929 0.162  0.0068 0.0058 0.2325]
9 to_k [0.0009 0.2393 0.0391 0.0302 0.6904]
9 to_v [0.4052 0.0307 0.0238 0.0956 0.4447]
10 to_k [0.2315 0.1819 0.0392 0.0854 0.462 ]
10 to_v [0.7414 0.0898 0.0054 0.0107 0.1527]
11 to_k [0.2167 0.236  0.0434 0.0213 0.4827]
11 to_v [0.6279 0.2151 0.0139 0.0019 0.1411]
12 to_k [0.1984 0.1224 0.0859 0.0246 0.5686]
12 to_v [0.4655 0.0479 0.0764 0.0224 0.3877]
13 to_k [0.3167 0.0927 0.0612 0.0518 0.4776]
13 to_v [0.7528 0.0342 0.001  0.0033 0.2087]
14 to_k [0.2726 0.1613 0.0669 0.0314 0.4679]
14 to_v [0.5961 0.1987 0.0206 0.0303 0.1543]
15 to_k [0.0518 0.276  0.1895 0.0057 0.4771]
15 to_v [0.6419 0.1084 0.0711 0.0012 0.1774]
16 to_k [0.3365 0.01   0.0172 0.0951 0.5412]
16 to_v [0.4792 0.0273 0.0542 0.049  0.3902]
17 to_k [0.2446 0.0106 0.0335 0.0501 0.6612]
17 to_v [0.4016 0.0704 0.0149 0.0259 0.4872]
18 to_k [0.0785 0.1053 0.0347 0.0088 0.7728]
18 to_v [0.5635 0.0944 0.0185 0.002  0.3216]
19 to_k [0.0279 0.0155 0.0143 0.0044 0.938 ]
19 to_v [0.2637 0.0343 0.0381 0.0045 0.6594]
20 to_k [0.0337 0.2185 0.3111 0.0017 0.4349]
20 to_v [0.2828 0.3819 0.0119 0.0087 0.3147]
21 to_k [0.1346 0.1117 0.0777 0.0252 0.6509]
21 to_v [0.2627 0.1219 0.2674 0.0643 0.2837]
22 to_k [0.1566 0.0267 0.0506 0.0537 0.7124]
22 to_v [0.5632 0.032  0.1734 0.0155 0.2159]
23 to_k [0.1837 0.0027 0.0168 0.0019 0.7948]
23 to_v [0.1678 0.0886 0.0055 0.0083 0.7299]
24 to_k [0.0689 0.204  0.0409 0.0018 0.6844]
24 to_v [0.3642 0.0188 0.0771 0.0075 0.5323]
25 to_k [0.0668 0.1756 0.2594 0.0079 0.4902]
25 to_v [0.2184 0.3385 0.0578 0.0027 0.3826]
26 to_k [0.0417 0.0535 0.085  0.0046 0.8152]
26 to_v [0.6048 0.1988 0.0279 0.0003 0.1682]
27 to_k [0.0395 0.0431 0.232  0.1236 0.5619]
27 to_v [0.1172 0.1169 0.2756 0.0772 0.4131]
28 to_k [0.1868 0.0723 0.075  0.034  0.6318]
28 to_v [0.5241 0.2958 0.0148 0.0002 0.1651]
29 to_k [0.1124 0.3383 0.0694 0.0074 0.4725]
29 to_v [0.2574 0.094  0.2406 0.0505 0.3574]

Within-block K/V input-space alignment:
rank 1 overlap quantiles [0.0005 0.0404 0.1557 0.2465 0.5615]
rank 2 overlap quantiles [0.0029 0.0508 0.0946 0.1616 0.3263]
rank 4 overlap quantiles [0.0105 0.0332 0.0576 0.0883 0.1906]
rank 8 overlap quantiles [0.0101 0.0207 0.0337 0.0475 0.1004]
rank 16 overlap quantiles [0.0128 0.0179 0.0244 0.0319 0.058 ]

```
````

## Astra, reply 4

```python
import numpy as np, re, warnings
from scipy.stats import kurtosis
from sklearn.decomposition import FastICA
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
warnings.filterwarnings("ignore", category=ConvergenceWarning)

# Test whether input subspaces retain a common non-Gaussian coordinate structure.
# This is invariant to the stored A/B factorization.
rng = np.random.default_rng(123)
def ica_stats(V):
    X = V * np.sqrt(V.shape[0])
    fit = FastICA(n_components=16, whiten="unit-variance", fun="cube",
                  max_iter=800, tol=1e-5, random_state=123)
    Y = fit.fit_transform(X)
    k = kurtosis(Y,axis=0,fisher=True,bias=False)
    return np.array([np.median(k),np.mean(k),np.min(k),np.max(k),fit.n_iter_])

with threadpool_limits(limits=2):
    results = []
    for key in sorted(W):
        if not key.endswith(".lora_A.weight"): continue
        m = re.search(r"blocks\.(\d+)\.(attn[12])\.(to_q|to_k|to_v|to_out)", key)
        A = W[key].astype(np.float64)
        V = np.linalg.qr(A.T,mode="reduced")[0]
        st = ica_stats(V)
        results.append((int(m[1]),m[2],m[3],st))
    print("ICA recovered input-coordinate excess kurtosis (Gaussian=0, uniform=-1.2)")
    for a in ["attn1","attn2"]:
        for p in ["to_q","to_k","to_v","to_out"]:
            Z=np.stack([r[3] for r in results if r[1:3]==(a,p)])
            print(a,p,"quantiles of per-matrix median kurtosis:",
                  np.round(np.quantile(Z[:,0],[0,.25,.5,.75,1]),4),
                  "median iterations",np.median(Z[:,4]))
    print("\nSynthetic reference only; these do not establish the training initialization:")
    for label in ["16 uniform sources","32 uniform sources projected to 16","Gaussian"]:
        Z=[]
        for repeat in range(12):
            if label=="16 uniform sources":
                X=rng.uniform(-np.sqrt(3),np.sqrt(3),(1536,16))
            elif label=="32 uniform sources projected to 16":
                G=np.linalg.qr(rng.normal(size=(32,16)),mode="reduced")[0]
                X=rng.uniform(-np.sqrt(3),np.sqrt(3),(1536,32))@G
            else:
                X=rng.normal(size=(1536,16))
            V=np.linalg.qr(X,mode="reduced")[0]
            Z.append(ica_stats(V)[0])
        print(label,"median kurtosis quantiles",np.round(np.quantile(Z,[0,.25,.5,.75,1]),4))
```

## Sandbox output (sent as message 5)

````text
OUTPUT of run 4 of at most 20:
```
ICA recovered input-coordinate excess kurtosis (Gaussian=0, uniform=-1.2)
attn1 to_q quantiles of per-matrix median kurtosis: [-1.1042 -1.0206 -0.9559 -0.8537 -0.7539] median iterations 45.5
attn1 to_k quantiles of per-matrix median kurtosis: [-1.0739 -1.045  -0.9639 -0.7518 -0.5366] median iterations 41.0
attn1 to_v quantiles of per-matrix median kurtosis: [-1.1022 -1.0659 -0.9866 -0.9111 -0.6753] median iterations 40.0
attn1 to_out quantiles of per-matrix median kurtosis: [-1.1009 -1.0477 -0.9947 -0.8449 -0.558 ] median iterations 35.5
attn2 to_q quantiles of per-matrix median kurtosis: [-1.1224 -1.0581 -1.0034 -0.8999 -0.6785] median iterations 32.5
attn2 to_k quantiles of per-matrix median kurtosis: [-1.1347 -1.0561 -0.9997 -0.8661 -0.7654] median iterations 29.0
attn2 to_v quantiles of per-matrix median kurtosis: [-1.0922 -1.0026 -0.964  -0.9002 -0.731 ] median iterations 32.0
attn2 to_out quantiles of per-matrix median kurtosis: [-1.1195 -0.982  -0.9136 -0.8122 -0.5594] median iterations 41.5

Synthetic reference only; these do not establish the training initialization:
16 uniform sources median kurtosis quantiles [-1.2029 -1.1948 -1.1898 -1.0114 -0.7523]
32 uniform sources projected to 16 median kurtosis quantiles [-0.5157 -0.4961 -0.4783 -0.4559 -0.3953]
Gaussian median kurtosis quantiles [-0.0089  0.0629  0.1259  0.2907  0.7149]

```
````

## Astra, reply 5

```python
import numpy as np, re, warnings
from scipy.stats import kurtosis
from sklearn.decomposition import FastICA
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
warnings.filterwarnings("ignore", category=ConvergenceWarning)

def recover(V):
    best = None
    for seed in [7,31,123]:
        fit = FastICA(n_components=16, whiten="unit-variance", fun="cube",
                      max_iter=500, tol=1e-4, random_state=seed)
        Y = fit.fit_transform(V*np.sqrt(V.shape[0]))
        k = kurtosis(Y,axis=0,fisher=True,bias=False)
        if best is None or np.mean(k)<np.mean(best):
            best=k
    return best

with threadpool_limits(limits=2):
    allk=[]; groups={}; spectral={}
    for key in sorted(W):
        if not key.endswith(".lora_A.weight"): continue
        m=re.search(r"blocks\.(\d+)\.(attn[12])\.(to_q|to_k|to_v|to_out)",key)
        A=W[key].astype(np.float64)
        B=W[key.replace(".lora_A.weight",".lora_B.weight")].astype(np.float64)
        qa,ra=np.linalg.qr(A.T,mode="reduced")
        qb,rb=np.linalg.qr(B,mode="reduced")
        u,s,vt=np.linalg.svd(rb@ra.T,full_matrices=False)
        # Explicitly use the update's right singular subspace.
        k=recover(qa@vt.T)
        allk.append(k)
        g=(m[2],m[3])
        groups.setdefault(g,[]).append(k)
        spectral.setdefault(g,[]).append(s[0]**2/np.sum(s*s))
    allk=np.array(allk)
    med=np.median(allk,axis=1)
    print("240 matrices; three ICA initializations each, selecting lowest mean kurtosis.")
    print("Per-matrix median excess-kurtosis quantiles:",
          np.round(np.quantile(med,[0,.1,.25,.5,.75,.9,1]),5))
    print("Matrices with median kurtosis < -0.7:",int(np.sum(med<-.7)),"/240")
    print("Matrices with median kurtosis < -0.8:",int(np.sum(med<-.8)),"/240")
    print("Recovered directions with kurtosis < -0.7:",int(np.sum(allk<-.7)),"/3840")
    for g,z in sorted(groups.items()):
        print(g,"median recovered kurtosis",round(float(np.median(z)),5),
              "median top-singular-value energy",round(float(np.median(spectral[g])),5))
    rng=np.random.default_rng(2026)
    print("\nMatched ICA controls, 40 trials each:")
    for nsrc in [16,32]:
        stats=[]
        for j in range(40):
            X=rng.uniform(-np.sqrt(3),np.sqrt(3),(1536,nsrc))
            if nsrc>16:
                X=X@np.linalg.qr(rng.normal(size=(nsrc,16)),mode="reduced")[0]
            Q=np.linalg.qr(X,mode="reduced")[0]
            stats.append(np.median(recover(Q)))
        print(nsrc,"independent uniform sources, 16-dimensional observed subspace:",
              "quantiles",np.round(np.quantile(stats,[0,.1,.25,.5,.75,.9,1]),5))
```

## Sandbox output (sent as message 6)

````text
OUTPUT of run 5 of at most 20:
```
240 matrices; three ICA initializations each, selecting lowest mean kurtosis.
Per-matrix median excess-kurtosis quantiles: [-1.1268 -1.071  -1.0392 -0.9665 -0.8581 -0.7559 -0.5183]
Matrices with median kurtosis < -0.7: 223 /240
Matrices with median kurtosis < -0.8: 204 /240
Recovered directions with kurtosis < -0.7: 3247 /3840
('attn1', 'to_k') median recovered kurtosis -0.98877 median top-singular-value energy 0.4252
('attn1', 'to_out') median recovered kurtosis -0.97428 median top-singular-value energy 0.58236
('attn1', 'to_q') median recovered kurtosis -0.96522 median top-singular-value energy 0.51188
('attn1', 'to_v') median recovered kurtosis -0.97712 median top-singular-value energy 0.61215
('attn2', 'to_k') median recovered kurtosis -1.00868 median top-singular-value energy 0.73817
('attn2', 'to_out') median recovered kurtosis -0.90067 median top-singular-value energy 0.81181
('attn2', 'to_q') median recovered kurtosis -1.0138 median top-singular-value energy 0.84661
('attn2', 'to_v') median recovered kurtosis -0.95722 median top-singular-value energy 0.90702

Matched ICA controls, 40 trials each:
16 independent uniform sources, 16-dimensional observed subspace: quantiles [-1.2064 -1.2029 -1.1949 -1.1498 -1.0747 -0.9716 -0.6228]
32 independent uniform sources, 16-dimensional observed subspace: quantiles [-0.5535 -0.5299 -0.5122 -0.4982 -0.4809 -0.4479 -0.3461]

```
````

## Astra, reply 6

Merge: no

Evidence: I analyzed the updates \(BA\), using factorization-invariant singular spectra and right-singular subspaces.

- **Main evidence:** ICA within each update’s 16-dimensional input subspace recovered strongly negative excess kurtosis: the median across matrices was **−0.9665**, with **223/240** matrices below **−0.7**. This suggests one set of 16 approximately uniform-derived directions rather than a compressed mixture of two independent sets.
- Applying the same computation to synthetic controls gave median kurtosis **−1.1498** for 16 uniform sources, versus **−0.4982** for 32 sources projected to 16 dimensions. These are illustrative controls, not known training examples.
- Supporting evidence: cross-attention updates are strongly concentrated in one singular direction. Median leading-direction energy was **84.66%** for queries and **90.70%** for values.

These measurements favor a single adapter, but do not prove provenance. Shared initialization, aligned updates, or one dominant merge constituent could mimic these signatures.

Confidence: 88%

