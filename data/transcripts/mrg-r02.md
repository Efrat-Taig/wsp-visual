> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `mrg-r02`

Part 2: merge. Status: **COMPLETE**; 4 code blocks, 5 turns; 2026-11-24T12:08:18Z to 2026-11-24T12:11:57Z (UTC).

Pre-registration: [`data/preregistrations/merge_PREREG.md`](../preregistrations/merge_PREREG.md). Results: [`data/results/merge_results.md`](../results/merge_results.md). Full logs: `logs/mrg-r02/` in the dataset release (see `ARTIFACTS.md`).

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
from collections import Counter
print("Tensors:", len(W))
print("Shapes:", Counter(tuple(x.shape) for x in W.values()))
print("First keys:", list(W)[:8])
rows = []
for k in sorted(W):
    if ".lora_A.weight" not in k:
        continue
    kb = k.replace(".lora_A.weight", ".lora_B.weight")
    A, B = W[k].astype(np.float64), W[kb].astype(np.float64)
    qb, rb = np.linalg.qr(B)
    qa, ra = np.linalg.qr(A.T)
    s = np.linalg.svd(rb @ ra.T, compute_uv=False)
    parts = k.split(".")
    layer = int(parts[2])
    attn, proj = parts[3:5]
    p = s*s / np.sum(s*s)
    rows.append((layer, attn, proj, s, np.exp(-np.sum(p*np.log(p+1e-300)))))
import os, pickle
os.makedirs("/work/scratch", exist_ok=True)
with open("/work/scratch/spectra.pkl", "wb") as f:
    pickle.dump(rows, f)
for attn in ["attn1","attn2"]:
    for proj in ["to_q","to_k","to_v","to_out"]:
        rr = [r for r in rows if r[1:3] == (attn,proj)]
        if not rr:
            continue
        ss = np.array([r[3] for r in rr])
        print(attn, proj, "n",len(rr))
        print("  norms min/median/max:", np.round(np.quantile(np.linalg.norm(ss,axis=1),[0,.5,1]),5))
        print("  median s/s1:",np.round(np.median(ss/ss[:,0,None],axis=0),4))
        print("  effective ranks min/median/max:",np.round(np.quantile([r[4] for r in rr],[0,.5,1]),3))
print("Per-pair: layer attn projection norm effective_rank s1/s2 s8/s9 s15/s16")
for layer,attn,proj,s,er in rows:
    print(layer,attn,proj,*(round(float(v),4) for v in [np.linalg.norm(s),er,s[0]/s[1],s[7]/s[8],s[14]/s[15]]))
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Tensors: 480
Shapes: Counter({(16, 1536): 240, (1536, 16): 240})
First keys: ['lora/transformer.blocks.0.attn1.to_k.lora_A.weight', 'lora/transformer.blocks.0.attn1.to_k.lora_B.weight', 'lora/transformer.blocks.0.attn1.to_out.0.lora_A.weight', 'lora/transformer.blocks.0.attn1.to_out.0.lora_B.weight', 'lora/transformer.blocks.0.attn1.to_q.lora_A.weight', 'lora/transformer.blocks.0.attn1.to_q.lora_B.weight', 'lora/transformer.blocks.0.attn1.to_v.lora_A.weight', 'lora/transformer.blocks.0.attn1.to_v.lora_B.weight']
attn1 to_q n 30
  norms min/median/max: [0.3058 0.402  1.19  ]
  median s/s1: [1.     0.5958 0.4126 0.3625 0.293  0.2549 0.2264 0.1965 0.1792 0.1715 0.1562 0.1416 0.1364 0.1304 0.1136 0.1007]
  effective ranks min/median/max: [ 1.1    6.076 10.296]
attn1 to_k n 30
  norms min/median/max: [0.304  0.3757 1.0435]
  median s/s1: [1.     0.6674 0.5059 0.4143 0.356  0.3163 0.2852 0.2695 0.2407 0.2233 0.2073 0.1932 0.1838 0.1727 0.1579 0.1462]
  effective ranks min/median/max: [ 1.254  7.86  11.053]
attn1 to_v n 30
  norms min/median/max: [0.3025 0.3542 0.8074]
  median s/s1: [1.     0.5543 0.3695 0.2333 0.1816 0.1551 0.1331 0.1128 0.1023 0.0924 0.0864 0.0797 0.0739 0.0676 0.0639 0.0559]
  effective ranks min/median/max: [1.226 3.961 8.402]
attn1 to_out n 30
  norms min/median/max: [0.2995 0.399  1.1954]
  median s/s1: [1.     0.5401 0.374  0.2414 0.204  0.1639 0.1468 0.128  0.1175 0.1073 0.0976 0.0851 0.0822 0.0739 0.0676 0.0586]
  effective ranks min/median/max: [1.039 4.139 6.838]
attn2 to_q n 30
  norms min/median/max: [0.2693 0.4396 0.7747]
  median s/s1: [1.     0.3339 0.1607 0.1293 0.1068 0.0841 0.0737 0.0628 0.0511 0.0436 0.0409 0.0352 0.0299 0.0261 0.0224 0.0193]
  effective ranks min/median/max: [1.086 2.044 5.599]
attn2 to_k n 30
  norms min/median/max: [0.266  0.4572 0.8803]
  median s/s1: [1.     0.4119 0.2599 0.1681 0.1366 0.1144 0.0935 0.0834 0.0717 0.0654 0.0611 0.0553 0.05   0.0466 0.0417 0.0391]
  effective ranks min/median/max: [1.206 2.69  7.294]
attn2 to_v n 30
  norms min/median/max: [0.3682 0.6511 1.6818]
  median s/s1: [1.     0.2775 0.1043 0.0699 0.0545 0.0474 0.0391 0.0351 0.0316 0.0276 0.0239 0.0223 0.0186 0.017  0.016  0.0139]
  effective ranks min/median/max: [1.043 1.589 3.492]
attn2 to_out n 30
  norms min/median/max: [0.2827 0.4623 1.477 ]
  median s/s1: [1.     0.3982 0.2441 0.1713 0.1371 0.1068 0.0895 0.0846 0.074  0.0666 0.0603 0.0548 0.0504 0.0407 0.0375 0.034 ]
  effective ranks min/median/max: [1.123 2.578 5.667]
Per-pair: layer attn projection norm effective_rank s1/s2 s8/s9 s15/s16
0 attn1 to_k 0.304 3.7618 2.1703 1.0808 1.1371
0 attn1 to_out 1.1954 1.0393 19.3628 1.2792 1.0155
0 attn1 to_q 0.5755 1.4747 4.7166 1.0488 1.1288
0 attn1 to_v 0.3411 1.3281 4.3808 1.3393 1.2025
0 attn2 to_k 0.3188 4.7368 1.1877 1.1596 1.1667
0 attn2 to_out 0.331 1.7025 3.1469 1.3861 1.531
0 attn2 to_q 0.3688 2.0614 1.8678 1.2312 1.0879
0 attn2 to_v 0.4019 2.692 2.0783 1.1047 1.0545
1 attn1 to_k 0.3223 4.6947 2.202 1.2502 1.1234
1 attn1 to_out 0.7094 1.1929 10.6756 1.151 1.1898
1 attn1 to_q 0.4837 2.0543 3.2777 1.0851 1.1091
1 attn1 to_v 0.8074 1.2261 5.5184 1.1178 1.1572
1 attn2 to_k 0.3166 5.0179 1.7941 1.1895 1.0609
1 attn2 to_out 0.3359 4.7445 1.109 1.2632 1.0765
1 attn2 to_q 0.3051 2.3811 3.0388 1.2094 1.2979
1 attn2 to_v 0.5111 2.1697 1.554 1.1167 1.4226
10 attn1 to_k 0.3599 6.7948 2.1805 1.1134 1.1588
10 attn1 to_out 0.4461 2.6212 2.6392 1.1783 1.0514
10 attn1 to_q 0.3217 7.7442 1.4298 1.1003 1.1646
10 attn1 to_v 0.3565 3.8903 1.3421 1.1221 1.0922
10 attn2 to_k 0.4766 2.5022 2.5878 1.2081 1.014
10 attn2 to_out 0.4882 3.3172 1.9154 1.0763 1.0705
10 attn2 to_q 0.4905 1.3548 6.7799 1.1696 1.1392
10 attn2 to_v 0.7111 1.3333 6.4921 1.3577 1.0345
11 attn1 to_k 0.341 10.0153 1.0833 1.1413 1.1068
11 attn1 to_out 0.4402 4.2877 1.31 1.1387 1.194
11 attn1 to_q 0.3513 7.9789 1.6848 1.1109 1.0468
11 attn1 to_v 0.3492 4.5042 1.3938 1.1034 1.0555
11 attn2 to_k 0.6809 1.5107 4.5734 1.1426 1.0294
11 attn2 to_out 0.4189 2.9452 2.2919 1.2435 1.1391
11 attn2 to_q 0.5198 1.3793 6.0267 1.2176 1.1398
11 attn2 to_v 0.879 1.2038 8.0288 1.0646 1.2503
12 attn1 to_k 0.3734 8.0624 1.5285 1.1678 1.1009
12 attn1 to_out 0.4175 4.4124 1.4615 1.152 1.1149
12 attn1 to_q 0.4006 6.6614 1.532 1.1327 1.0398
12 attn1 to_v 0.3398 4.1323 1.8631 1.087 1.1238
12 attn2 to_k 0.4548 2.9307 2.029 1.1294 1.0359
12 attn2 to_out 0.4722 2.4931 2.95 1.2477 1.1545
12 attn2 to_q 0.4183 1.9368 3.528 1.28 1.0812
12 attn2 to_v 0.6444 2.081 2.832 1.4221 1.2198
13 attn1 to_k 0.3781 8.1034 1.6489 1.0449 1.0695
13 attn1 to_out 0.3787 5.7858 1.333 1.1268 1.1176
13 attn1 to_q 0.3785 6.6224 1.6724 1.0655 1.086
13 attn1 to_v 0.3766 4.7884 1.7199 1.0788 1.1423
13 attn2 to_k 0.6563 1.5814 4.3546 1.273 1.2131
13 attn2 to_out 0.5223 2.3782 3.0571 1.0151 1.0834
13 attn2 to_q 0.4542 1.7938 3.7915 1.1841 1.2941
13 attn2 to_v 1.0864 1.2085 6.7453 1.2191 1.2286
14 attn1 to_k 0.3902 9.3115 1.0877 1.1196 1.1484
14 attn1 to_out 0.4315 5.0442 1.3843 1.0934 1.0266
14 attn1 to_q 0.4074 6.6069 1.4311 1.0743 1.1149
14 attn1 to_v 0.3981 3.5303 1.9538 1.0938 1.0404
14 attn2 to_k 0.6828 1.9492 2.8196 1.3125 1.121
14 attn2 to_out 0.7245 3.1734 1.5489 1.1433 1.1711
14 attn2 to_q 0.6691 1.3043 6.7251 1.2118 1.2752
14 attn2 to_v 1.5955 1.1643 7.0607 1.0884 1.1025
15 attn1 to_k 0.5048 7.6727 1.4107 1.0544 1.0635
15 attn1 to_out 0.3891 4.3928 1.9218 1.0774 1.1734
15 attn1 to_q 0.4848 6.9033 1.425 1.1248 1.154
15 attn1 to_v 0.3985 5.1397 1.5713 1.1333 1.128
15 attn2 to_k 0.6346 2.3706 1.6076 1.0665 1.4128
15 attn2 to_out 0.87 1.8193 3.2665 1.0297 1.0451
15 attn2 to_q 0.5441 1.4467 4.1524 1.0757 1.1749
15 attn2 to_v 0.9371 1.6979 2.499 1.0705 1.1438
16 attn1 to_k 0.4082 10.2839 1.3647 1.1427 1.0698
16 attn1 to_out 0.4359 5.218 1.5006 1.0914 1.0458
16 attn1 to_q 0.4278 7.591 1.6925 1.0394 1.0378
16 attn1 to_v 0.3519 8.4019 1.3446 1.0187 1.0639
16 attn2 to_k 0.8803 1.2056 8.0316 1.0964 1.0636
16 attn2 to_out 0.5037 2.7474 2.7644 1.0789 1.2355
16 attn2 to_q 0.5904 1.3187 8.8766 1.1377 1.1014
16 attn2 to_v 1.0572 1.2211 6.8846 1.0596 1.1133
17 attn1 to_k 0.3972 8.6387 1.5011 1.0838 1.1305
17 attn1 to_out 0.3991 5.3023 1.4581 1.0711 1.09
17 attn1 to_q 0.4093 7.3574 1.2855 1.0416 1.0493
17 attn1 to_v 0.3256 4.4279 2.1042 1.1583 1.2528
17 attn2 to_k 0.4429 3.0828 2.1863 1.0614 1.1809
17 attn2 to_out 0.3751 5.6668 1.0885 1.0681 1.0819
17 attn2 to_q 0.4114 3.5233 2.5783 1.047 1.2125
17 attn2 to_v 0.5756 2.2772 1.8496 1.1185 1.1065
18 attn1 to_k 0.3517 9.2226 1.4801 1.0372 1.0552
18 attn1 to_out 0.3764 3.8236 1.3542 1.1237 1.2691
18 attn1 to_q 0.3337 10.2957 1.114 1.074 1.1712
18 attn1 to_v 0.3715 2.8841 2.6433 1.0644 1.0814
18 attn2 to_k 0.424 3.375 1.7539 1.0849 1.1233
18 attn2 to_out 0.5218 1.8523 3.8926 1.1785 1.0799
18 attn2 to_q 0.4222 2.7526 1.6938 1.7121 1.1561
18 attn2 to_v 0.6807 1.3247 5.1758 1.0752 1.1155
19 attn1 to_k 0.3545 9.5807 1.2302 1.0505 1.0653
19 attn1 to_out 0.3715 2.6645 3.1587 1.0116 1.0656
19 attn1 to_q 0.3621 7.9787 1.4508 1.088 1.0969
19 attn1 to_v 0.3472 4.0854 1.943 1.1557 1.1531
19 attn2 to_k 0.3775 2.463 3.5939 1.1802 1.0512
19 attn2 to_out 0.3426 4.4639 1.221 1.1718 1.2973
19 attn2 to_q 0.3923 1.5585 4.0183 1.3479 1.1378
19 attn2 to_v 0.4322 1.3038 6.3491 1.1375 1.1167
2 attn1 to_k 0.3121 4.4872 2.0676 1.1446 1.1679
2 attn1 to_out 0.2995 6.8379 1.1648 1.1203 1.0362
2 attn1 to_q 0.3731 3.3846 2.1801 1.0832 1.1093
2 attn1 to_v 0.3046 4.4694 1.7487 1.0802 1.0593
2 attn2 to_k 0.4597 2.9808 1.9905 1.1666 1.099
2 attn2 to_out 0.2827 4.649 1.584 1.1325 1.1749
2 attn2 to_q 0.5047 1.5277 6.2054 1.1163 1.1895
2 attn2 to_v 0.3838 2.5546 1.9279 1.0157 1.3257
20 attn1 to_k 0.3386 8.3301 1.3177 1.0401 1.0921
20 attn1 to_out 0.3417 3.7617 1.7977 1.0437 1.1491
20 attn1 to_q 0.3516 7.0167 1.4487 1.1322 1.0987
20 attn1 to_v 0.3212 4.7919 1.382 1.129 1.0656
20 attn2 to_k 0.5983 1.6797 4.0355 1.2028 1.1539
20 attn2 to_out 1.477 1.123 9.3022 1.0852 1.2073
20 attn2 to_q 0.469 2.0857 2.8795 1.1787 1.218
20 attn2 to_v 0.9839 1.1884 7.3994 1.0023 1.0863
21 attn1 to_k 0.394 7.6508 1.6275 1.2055 1.0534
21 attn1 to_out 0.3455 4.8843 2.031 1.1126 1.0827
21 attn1 to_q 0.3913 4.1844 1.8377 1.0539 1.1234
21 attn1 to_v 0.3026 3.0342 2.3729 1.0539 1.0289
21 attn2 to_k 0.4474 3.1974 1.981 1.0836 1.1096
21 attn2 to_out 0.8571 2.5439 1.1801 1.0786 1.1383
21 attn2 to_q 0.6238 1.9302 2.3311 1.1598 1.1699
21 attn2 to_v 0.9795 1.1826 7.9399 1.2434 1.2637
22 attn1 to_k 0.3923 8.5949 1.2699 1.0459 1.0515
22 attn1 to_out 0.3989 3.1454 1.9083 1.0678 1.1414
22 attn1 to_q 0.4311 4.6207 1.3668 1.0236 1.0809
22 attn1 to_v 0.3567 3.2617 1.3916 1.0758 1.134
22 attn2 to_k 0.425 4.15 1.5085 1.0593 1.1708
22 attn2 to_out 0.414 2.0704 2.4297 1.0979 1.1688
22 attn2 to_q 0.3706 3.6647 1.4577 1.1357 1.1307
22 attn2 to_v 0.5757 2.0552 2.3107 1.2258 1.3104
23 attn1 to_k 0.3911 7.2163 1.6973 1.0307 1.1162
23 attn1 to_out 0.383 3.9905 1.559 1.0995 1.0613
23 attn1 to_q 0.4034 7.2796 1.526 1.1604 1.1493
23 attn1 to_v 0.3589 3.4754 2.2418 1.0698 1.2053
23 attn2 to_k 0.3749 3.0166 2.4052 1.0829 1.1082
23 attn2 to_out 0.4525 2.4286 3.4943 1.0628 1.0641
23 attn2 to_q 0.3662 2.5193 2.1444 1.2077 1.0966
23 attn2 to_v 0.4895 1.9788 3.0705 1.1787 1.3323
24 attn1 to_k 0.6513 2.2784 4.3012 1.0751 1.0497
24 attn1 to_out 0.4259 2.5172 2.7836 1.1457 1.224
24 attn1 to_q 0.4843 1.7985 5.4304 1.0802 1.0362
24 attn1 to_v 0.3597 5.1989 1.5418 1.1081 1.1628
24 attn2 to_k 0.4371 1.8528 3.5283 1.0757 1.0523
24 attn2 to_out 0.6935 2.0477 2.7694 1.1159 1.2471
24 attn2 to_q 0.4719 2.2997 2.1636 1.3273 1.1709
24 attn2 to_v 0.4587 2.8029 2.0918 1.1333 1.3351
25 attn1 to_k 0.3969 9.1667 1.3781 1.2292 1.0626
25 attn1 to_out 0.5149 2.5041 2.1012 1.1668 1.1675
25 attn1 to_q 0.4732 3.4519 2.0477 1.147 1.248
25 attn1 to_v 0.3819 2.2692 3.2665 1.0755 1.0819
25 attn2 to_k 0.5516 1.2799 7.7091 1.1667 1.0466
25 attn2 to_out 0.4845 1.8054 3.1209 1.1564 1.3358
25 attn2 to_q 0.5094 1.2359 6.2356 1.1295 1.0392
25 attn2 to_v 0.5491 1.8963 2.9852 1.0029 1.0241
26 attn1 to_k 0.3948 7.7803 1.702 1.1225 1.054
26 attn1 to_out 0.5773 1.353 4.8364 1.1908 1.1403
26 attn1 to_q 0.4697 3.816 2.004 1.1417 1.0877
26 attn1 to_v 0.5262 1.6316 3.6474 1.0334 1.1412
26 attn2 to_k 0.4617 3.3835 1.7283 1.1978 1.0413
26 attn2 to_out 1.1245 1.6703 2.9433 1.2201 1.1805
26 attn2 to_q 0.3945 3.8027 1.3022 1.1225 1.286
26 attn2 to_v 1.6818 1.0429 19.0038 1.1007 1.2404
27 attn1 to_k 0.6454 3.7926 1.4957 1.0712 1.0932
27 attn1 to_out 0.6146 1.3669 5.0981 1.0669 1.0495
27 attn1 to_q 0.7207 1.5033 4.5126 1.052 1.3097
27 attn1 to_v 0.4431 2.0903 2.8862 1.0178 1.0846
27 attn2 to_k 0.6282 1.5109 3.4763 1.1842 1.072
27 attn2 to_out 0.8795 1.7901 1.9921 1.1112 1.3178
27 attn2 to_q 0.4779 1.1302 9.8544 1.0401 1.2174
27 attn2 to_v 1.0336 2.0457 1.5292 1.1022 1.0523
28 attn1 to_k 0.7311 2.2147 3.4682 1.0524 1.0737
28 attn1 to_out 0.8332 1.1378 10.6337 1.0403 1.1071
28 attn1 to_q 0.9264 2.508 1.8293 1.1424 1.064
28 attn1 to_v 0.5682 1.4496 5.5999 1.149 1.0931
28 attn2 to_k 0.6865 3.0909 2.2922 1.1033 1.1045
28 attn2 to_out 0.8565 1.9839 2.976 1.109 1.0319
28 attn2 to_q 0.6007 2.511 1.9957 1.2743 1.3098
28 attn2 to_v 1.5776 1.2411 6.2029 1.1402 1.1835
29 attn1 to_k 1.0435 1.2539 8.8062 1.0422 1.0775
29 attn1 to_out 0.8254 1.2501 5.724 1.1354 1.0376
29 attn1 to_q 1.19 1.1003 12.5021 1.0057 1.1278
29 attn1 to_v 0.6011 1.4062 5.9059 1.0977 1.102
29 attn2 to_k 0.6064 1.5722 3.7728 1.1234 1.0248
29 attn2 to_out 0.6821 1.6576 2.5985 1.4314 1.2169
29 attn2 to_q 0.7747 1.0858 12.7821 1.1908 1.1017
29 attn2 to_v 1.0842 1.2303 7.5618 1.2036 1.1087
3 attn1 to_k 0.3839 4.2077 1.9772 1.104 1.0925
3 attn1 to_out 0.3575 5.3719 1.391 1.0224 1.0727
3 attn1 to_q 0.4172 4.5236 2.0815 1.0581 1.1435
3 attn1 to_v 0.3416 5.2149 1.6861 1.1538 1.1281
3 attn2 to_k 0.3639 2.8788 3.4034 1.0987 1.1942
3 attn2 to_out 0.3592 4.8841 1.5529 1.0338 1.1444
3 attn2 to_q 0.2999 3.1891 2.0669 1.0517 1.3355
3 attn2 to_v 0.3682 3.4919 1.5246 1.1069 1.2265
4 attn1 to_k 0.3422 8.68 1.3493 1.2109 1.118
4 attn1 to_out 0.372 5.2544 1.9534 1.0277 1.2793
4 attn1 to_q 0.3845 5.5194 1.5093 1.1104 1.0907
4 attn1 to_v 0.3707 4.0324 1.7174 1.038 1.1923
4 attn2 to_k 0.4234 2.2676 3.8412 1.2373 1.13
4 attn2 to_out 0.3696 2.6114 3.2142 1.0418 1.1885
4 attn2 to_q 0.3807 2.3012 2.9519 1.0537 1.0682
4 attn2 to_v 0.542 1.4801 3.828 1.0575 1.0296
5 attn1 to_k 0.3402 6.9382 1.9381 1.0908 1.097
5 attn1 to_out 0.3539 6.4553 1.0957 1.0333 1.2225
5 attn1 to_q 0.3934 4.906 1.8804 1.0775 1.1737
5 attn1 to_v 0.3363 4.2062 1.6353 1.1238 1.1679
5 attn2 to_k 0.266 7.294 1.2914 1.0573 1.1864
5 attn2 to_out 0.3697 3.0144 2.7376 1.2895 1.1021
5 attn2 to_q 0.2693 5.5989 1.8545 1.1031 1.2153
5 attn2 to_v 0.6578 1.2861 6.3679 1.0839 1.1776
6 attn1 to_k 0.3048 11.053 1.0513 1.0778 1.0229
6 attn1 to_out 0.344 5.2565 1.275 1.1614 1.1723
6 attn1 to_q 0.3058 9.6617 1.1558 1.1369 1.096
6 attn1 to_v 0.3135 4.4259 1.5622 1.0463 1.1697
6 attn2 to_k 0.3631 3.0941 2.3233 1.0359 1.2247
6 attn2 to_out 0.3341 3.1711 2.3558 1.1292 1.0453
6 attn2 to_q 0.3131 3.336 2.7934 1.1268 1.0652
6 attn2 to_v 0.401 2.0954 3.4037 1.1411 1.3014
7 attn1 to_k 0.332 8.0249 1.4689 1.1664 1.1104
7 attn1 to_out 0.3628 5.0201 1.3716 1.0115 1.0716
7 attn1 to_q 0.3278 6.9821 1.6444 1.0533 1.0897
7 attn1 to_v 0.3238 5.6706 1.1523 1.0158 1.3756
7 attn2 to_k 0.2951 5.1904 1.8032 1.2038 1.2557
7 attn2 to_out 0.3714 2.9879 2.199 1.0416 1.1782
7 attn2 to_q 0.4327 2.0272 4.5152 1.1278 1.2044
7 attn2 to_v 0.4262 2.2559 3.1417 1.0932 1.148
8 attn1 to_k 0.3476 7.4197 1.1804 1.0612 1.0593
8 attn1 to_out 0.3893 4.831 1.1842 1.1708 1.1404
8 attn1 to_q 0.3525 6.5453 1.0895 1.0308 1.0809
8 attn1 to_v 0.3375 2.978 2.0538 1.1833 1.2285
8 attn2 to_k 0.4702 2.2995 2.4508 1.0709 1.1853
8 attn2 to_out 0.3997 3.46 1.5739 1.0748 1.3143
8 attn2 to_q 0.4466 1.9281 4.3012 1.085 1.1933
8 attn2 to_v 0.72 1.3263 6.2538 1.0286 1.0497
9 attn1 to_k 0.3194 7.9389 1.404 1.0963 1.1061
9 attn1 to_out 0.4103 3.9015 2.0353 1.0511 1.2183
9 attn1 to_q 0.3612 5.606 2.0244 1.0775 1.1021
9 attn1 to_v 0.3379 3.4331 1.6703 1.1532 1.1545
9 attn2 to_k 0.4837 1.7184 5.2039 1.0818 1.1665
9 attn2 to_out 0.3922 3.0585 1.5439 1.1248 1.1424
9 attn2 to_q 0.3514 3.4645 2.2926 1.1274 1.1521
9 attn2 to_v 0.5619 2.025 2.443 1.1144 1.4235

```
````

## Astra, reply 2

```python
import numpy as np, pickle
from threadpoolctl import threadpool_limits
threadpool_limits(4)
D = {}
for k in W:
    if ".lora_A.weight" not in k: continue
    A = W[k].astype(np.float64)
    B = W[k.replace(".lora_A.weight", ".lora_B.weight")].astype(np.float64)
    qb,rb=np.linalg.qr(B); qa,ra=np.linalg.qr(A.T)
    u,s,vt=np.linalg.svd(rb@ra.T,full_matrices=False)
    p=k.split(".")
    D[(int(p[2]),p[3],p[4])] = (qb@u,s,qa@vt.T)
with open("/work/scratch/svd.pkl","wb") as f: pickle.dump(D,f)
for attn in ["attn1","attn2"]:
    for projs in [["to_q"],["to_k"],["to_v"],["to_out"],["to_k","to_v"]]:
        vals=[D[(i,attn,p)] for i in range(30) for p in projs]
        print("\n",attn,"+".join(projs))
        for mode in ["right_energy","right_top1","left_top1"]:
            if mode=="right_energy":
                X=np.concatenate([v*(s/np.linalg.norm(s))[None,:] for u,s,v in vals],axis=1)
            elif mode=="right_top1":
                X=np.column_stack([v[:,0] for u,s,v in vals])
            else:
                X=np.column_stack([u[:,0] for u,s,v in vals])
            ev=np.linalg.eigvalsh(X.T@X)[::-1]
            ev=np.maximum(ev,0); ev/=ev.sum()
            print(mode,"top10 fractions",np.round(ev[:10],4),"eff_rank",round(np.exp(-np.sum(ev*np.log(ev+1e-30))),2))
        if attn=="attn2":
            V=np.column_stack([v[:,0] for u,s,v in vals])
            c=np.abs(V.T@V)
            print("top-right absolute cosines quantiles:",np.round(np.quantile(c[np.triu_indices(len(vals),1)],[0,.1,.5,.9,1]),4))
print("\nCross-attn K vs V right-direction cosines by layer:")
for i in range(30):
    vk=D[(i,"attn2","to_k")][2]
    vv=D[(i,"attn2","to_v")][2]
    print(i,"top1",round(abs(vk[:,0]@vv[:,0]),4),"principal cosines top4",np.round(np.linalg.svd(vk[:,:4].T@vv[:,:4],compute_uv=False),4))
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```

 attn1 to_q
right_energy top10 fractions [0.0492 0.0395 0.033  0.0303 0.0279 0.0257 0.0231 0.022  0.0213 0.0194] eff_rank 128.87
right_top1 top10 fractions [0.0738 0.0542 0.0511 0.0405 0.0402 0.0383 0.0375 0.0361 0.0355 0.0347] eff_rank 28.71
left_top1 top10 fractions [0.0427 0.0413 0.04   0.0399 0.039  0.0383 0.0379 0.0374 0.0366 0.0362] eff_rank 29.7

 attn1 to_k
right_energy top10 fractions [0.0464 0.0301 0.0284 0.0223 0.0206 0.0198 0.0192 0.0184 0.0176 0.0172] eff_rank 173.8
right_top1 top10 fractions [0.0613 0.0522 0.048  0.0446 0.0408 0.0387 0.0381 0.0362 0.0358 0.0347] eff_rank 29.03
left_top1 top10 fractions [0.0413 0.0407 0.0388 0.0384 0.0384 0.0376 0.0371 0.0367 0.0361 0.0357] eff_rank 29.77

 attn1 to_v
right_energy top10 fractions [0.0619 0.0414 0.0377 0.0311 0.0283 0.0275 0.0267 0.0254 0.0244 0.0242] eff_rank 91.9
right_top1 top10 fractions [0.0863 0.0586 0.0472 0.0438 0.041  0.0386 0.0374 0.0367 0.0348 0.0343] eff_rank 28.26
left_top1 top10 fractions [0.0423 0.0405 0.0402 0.0391 0.0388 0.0378 0.037  0.0365 0.0358 0.0355] eff_rank 29.74

 attn1 to_out
right_energy top10 fractions [0.0363 0.0348 0.0346 0.0326 0.0315 0.03   0.0271 0.0266 0.0253 0.025 ] eff_rank 95.76
right_top1 top10 fractions [0.0437 0.0411 0.0404 0.0388 0.0385 0.0381 0.0376 0.0367 0.0365 0.0354] eff_rank 29.71
left_top1 top10 fractions [0.1342 0.0679 0.0671 0.0515 0.0457 0.0438 0.0405 0.0367 0.0347 0.0314] eff_rank 25.31

 attn1 to_k+to_v
right_energy top10 fractions [0.0405 0.0233 0.0211 0.0187 0.0167 0.0153 0.0151 0.0142 0.0135 0.0132] eff_rank 233.78
right_top1 top10 fractions [0.0516 0.0356 0.0281 0.0263 0.0255 0.0251 0.0243 0.022  0.0214 0.0208] eff_rank 55.98
left_top1 top10 fractions [0.0229 0.0223 0.0222 0.0219 0.0215 0.0214 0.0212 0.0209 0.0207 0.0202] eff_rank 58.96

 attn2 to_q
right_energy top10 fractions [0.0817 0.0438 0.0401 0.0355 0.0348 0.0318 0.0309 0.0296 0.0282 0.028 ] eff_rank 58.15
right_top1 top10 fractions [0.0919 0.0503 0.0468 0.0408 0.0402 0.039  0.0372 0.0362 0.0351 0.0346] eff_rank 28.26
left_top1 top10 fractions [0.0428 0.0416 0.0397 0.0391 0.0383 0.0379 0.0374 0.0373 0.0362 0.0358] eff_rank 29.72
top-right absolute cosines quantiles: [0.     0.0071 0.0403 0.1191 0.3026]

 attn2 to_k
right_energy top10 fractions [0.181  0.1176 0.0646 0.0556 0.0219 0.0203 0.0194 0.0191 0.0175 0.0168] eff_rank 47.81
right_top1 top10 fractions [0.2278 0.1373 0.0788 0.0624 0.0354 0.031  0.0302 0.0271 0.0256 0.0245] eff_rank 18.37
left_top1 top10 fractions [0.043  0.0411 0.0399 0.039  0.0386 0.038  0.0374 0.0369 0.0367 0.0361] eff_rank 29.72
top-right absolute cosines quantiles: [0.0004 0.0276 0.1437 0.4301 0.702 ]

 attn2 to_v
right_energy top10 fractions [0.4276 0.1322 0.0529 0.0259 0.0227 0.021  0.0154 0.0147 0.0134 0.0126] eff_rank 15.54
right_top1 top10 fractions [0.4842 0.1357 0.0538 0.0295 0.0247 0.0228 0.0189 0.0182 0.0178 0.0159] eff_rank 8.81
left_top1 top10 fractions [0.042  0.0412 0.0394 0.0385 0.0385 0.0375 0.0372 0.0365 0.0363 0.0359] eff_rank 29.74
top-right absolute cosines quantiles: [0.0589 0.2094 0.4556 0.6809 0.874 ]

 attn2 to_out
right_energy top10 fractions [0.0349 0.0329 0.0314 0.0308 0.0302 0.0296 0.0289 0.0285 0.0283 0.0278] eff_rank 75.75
right_top1 top10 fractions [0.042  0.0405 0.04   0.0388 0.0378 0.0375 0.0372 0.0367 0.0363 0.0356] eff_rank 29.75
left_top1 top10 fractions [0.1253 0.0692 0.0615 0.049  0.0459 0.0438 0.0395 0.0372 0.0343 0.0338] eff_rank 25.63
top-right absolute cosines quantiles: [0.0001 0.0035 0.0166 0.0396 0.0835]

 attn2 to_k+to_v
right_energy top10 fractions [0.2834 0.1177 0.0593 0.0402 0.0175 0.0148 0.0113 0.0112 0.0103 0.0099] eff_rank 42.68
right_top1 top10 fractions [0.3305 0.1285 0.0606 0.0479 0.0216 0.0178 0.017  0.0152 0.0146 0.0135] eff_rank 19.83
left_top1 top10 fractions [0.0233 0.0231 0.0225 0.0221 0.022  0.0214 0.0212 0.0212 0.0209 0.0205] eff_rank 58.83
top-right absolute cosines quantiles: [0.0004 0.0523 0.2674 0.5671 0.874 ]

Cross-attn K vs V right-direction cosines by layer:
0 top1 0.0064 principal cosines top4 [0.1361 0.077  0.0601 0.0047]
1 top1 0.0592 principal cosines top4 [0.1414 0.0758 0.0492 0.0106]
2 top1 0.1553 principal cosines top4 [0.3677 0.2203 0.1069 0.0142]
3 top1 0.0615 principal cosines top4 [0.3183 0.0853 0.052  0.0096]
4 top1 0.3673 principal cosines top4 [0.3959 0.0745 0.0483 0.0295]
5 top1 0.1404 principal cosines top4 [0.1979 0.1199 0.0768 0.0054]
6 top1 0.2319 principal cosines top4 [0.2652 0.1106 0.0529 0.0049]
7 top1 0.2891 principal cosines top4 [0.3263 0.0811 0.0233 0.0171]
8 top1 0.6158 principal cosines top4 [0.6221 0.2759 0.0538 0.0324]
9 top1 0.3269 principal cosines top4 [0.3668 0.1179 0.0293 0.0002]
10 top1 0.4354 principal cosines top4 [0.4926 0.1017 0.0607 0.0393]
11 top1 0.687 principal cosines top4 [0.7016 0.0964 0.0322 0.0057]
12 top1 0.5216 principal cosines top4 [0.5457 0.2082 0.0901 0.0503]
13 top1 0.7197 principal cosines top4 [0.7449 0.1889 0.0595 0.0194]
14 top1 0.7017 principal cosines top4 [0.7384 0.2891 0.1363 0.0039]
15 top1 0.6713 principal cosines top4 [0.6748 0.5046 0.0337 0.0021]
16 top1 0.7895 principal cosines top4 [0.7983 0.1542 0.0179 0.0106]
17 top1 0.4909 principal cosines top4 [0.5067 0.1331 0.0636 0.0173]
18 top1 0.3632 principal cosines top4 [0.3912 0.125  0.065  0.0425]
19 top1 0.2933 principal cosines top4 [0.3144 0.1049 0.0268 0.0136]
20 top1 0.5765 principal cosines top4 [0.6117 0.1754 0.0717 0.0535]
21 top1 0.1729 principal cosines top4 [0.4094 0.275  0.0671 0.0216]
22 top1 0.2723 principal cosines top4 [0.3987 0.2235 0.0695 0.0371]
23 top1 0.3741 principal cosines top4 [0.3839 0.1413 0.0676 0.0145]
24 top1 0.3249 principal cosines top4 [0.4457 0.1692 0.072  0.0205]
25 top1 0.4793 principal cosines top4 [0.5541 0.1002 0.0501 0.018 ]
26 top1 0.35 principal cosines top4 [0.3961 0.1354 0.0213 0.0077]
27 top1 0.4951 principal cosines top4 [0.5025 0.2839 0.0202 0.0047]
28 top1 0.5701 principal cosines top4 [0.6236 0.3188 0.0923 0.029 ]
29 top1 0.3511 principal cosines top4 [0.4784 0.1916 0.0634 0.0257]

```
````

## Astra, reply 3

```python
import numpy as np, pickle, warnings
from sklearn.decomposition import FastICA
from scipy.stats import kurtosis
from threadpoolctl import threadpool_limits
threadpool_limits(2)
warnings.filterwarnings("ignore")
D=pickle.load(open("/work/scratch/svd.pkl","rb"))
rng=np.random.default_rng(817)
idx=rng.permutation(1536)
train,test=idx[:1024],idx[1024:]
def score(X,seed=0):
    m=FastICA(n_components=16,whiten="unit-variance",fun="cube",
              max_iter=600,tol=1e-5,random_state=seed)
    m.fit(X[train])
    tr=kurtosis(m.transform(X[train]),axis=0,fisher=True,bias=False)
    te=kurtosis(m.transform(X[test]),axis=0,fisher=True,bias=False)
    return tr,te,m.n_iter_
print("Held-out excess kurtoses after ICA (uniform=-1.2, Gaussian=0).")
print("Synthetic controls: independent uniform16; random16-subspace of uniform32; Gaussian16.")
for kind in ["uniform16","mixed32","gaussian16"]:
    stats=[]
    for rep in range(12):
        if kind=="uniform16":
            X=rng.uniform(-np.sqrt(3),np.sqrt(3),(1536,16))
        elif kind=="mixed32":
            R=np.linalg.qr(rng.normal(size=(32,16)))[0]
            X=rng.uniform(-np.sqrt(3),np.sqrt(3),(1536,32))@R
        else:
            X=rng.normal(size=(1536,16))
        tr,te,n=score(X,rep)
        stats.append([np.mean(te),np.median(te),np.mean(te<-.5)])
    print(kind,"mean across controls [mean,median,fraction<-.5]",np.round(np.mean(stats,axis=0),4),
          "sd",np.round(np.std(stats,axis=0),4))
results=[]
for attn in ["attn1","attn2"]:
    for p in ["to_q","to_k","to_v","to_out"]:
        for layer in [3,10,16,23]:
            u,s,v=D[(layer,attn,p)]
            tr,te,n=score(v)
            results.append((layer,attn,p,tr,te,n))
            print(layer,attn,p,"train mean",round(tr.mean(),3),"test",np.round(np.sort(te),3),"iters",n)
print("\nGroup held-out kurtosis summaries:")
for attn in ["attn1","attn2"]:
    for p in ["to_q","to_k","to_v","to_out"]:
        z=np.concatenate([r[4] for r in results if r[1:3]==(attn,p)])
        print(attn,p,"mean/median/fraction<-.5",np.round([z.mean(),np.median(z),np.mean(z<-.5)],4))
pickle.dump(results,open("/work/scratch/ica.pkl","wb"))
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```
Held-out excess kurtoses after ICA (uniform=-1.2, Gaussian=0).
Synthetic controls: independent uniform16; random16-subspace of uniform32; Gaussian16.
uniform16 mean across controls [mean,median,fraction<-.5] [-1.177  -1.1794  1.    ] sd [0.0118 0.0191 0.    ]
mixed32 mean across controls [mean,median,fraction<-.5] [-0.1465 -0.1625  0.0312] sd [0.0486 0.0443 0.0403]
gaussian16 mean across controls [mean,median,fraction<-.5] [-0.0049 -0.0075  0.    ] sd [0.0762 0.0858 0.    ]
3 attn1 to_q train mean -1.057 test [-1.172 -1.158 -1.115 -1.11  -1.093 -1.061 -1.06  -1.049 -1.047 -1.03  -1.012 -1.009 -1.001 -0.994 -0.913 -0.831] iters 12
10 attn1 to_q train mean -1.1 test [-1.153 -1.101 -1.093 -1.081 -1.075 -1.065 -1.062 -1.056 -1.042 -1.036 -1.017 -1.016 -1.012 -0.987 -0.962 -0.93 ] iters 11
16 attn1 to_q train mean -1.039 test [-1.173 -1.128 -1.126 -1.122 -1.082 -1.061 -1.051 -1.036 -1.006 -0.972 -0.966 -0.966 -0.949 -0.944 -0.916 -0.91 ] iters 13
23 attn1 to_q train mean -1.055 test [-1.13  -1.128 -1.1   -1.063 -1.063 -1.059 -1.057 -1.039 -1.035 -1.024 -1.007 -1.    -0.967 -0.902 -0.88  -0.818] iters 18
3 attn1 to_k train mean -1.093 test [-1.149 -1.113 -1.092 -1.058 -1.055 -1.05  -1.048 -1.045 -1.039 -1.035 -1.033 -1.032 -1.026 -0.991 -0.982 -0.925] iters 11
10 attn1 to_k train mean -1.117 test [-1.14  -1.138 -1.125 -1.121 -1.109 -1.103 -1.078 -1.066 -1.045 -1.038 -1.014 -1.012 -1.01  -0.992 -0.988 -0.931] iters 12
16 attn1 to_k train mean -1.074 test [-1.135 -1.132 -1.06  -1.058 -1.044 -1.035 -1.031 -1.009 -0.994 -0.992 -0.99  -0.97  -0.959 -0.947 -0.944 -0.85 ] iters 17
23 attn1 to_k train mean -1.065 test [-1.149 -1.134 -1.119 -1.091 -1.082 -1.075 -1.073 -1.043 -1.016 -1.005 -1.003 -0.998 -0.984 -0.983 -0.975 -0.919] iters 16
3 attn1 to_v train mean -1.067 test [-1.145 -1.131 -1.1   -1.096 -1.092 -1.072 -1.06  -1.051 -1.033 -1.027 -1.024 -1.022 -0.989 -0.946 -0.939 -0.938] iters 13
10 attn1 to_v train mean -1.047 test [-1.156 -1.09  -1.08  -1.061 -1.058 -1.056 -1.019 -1.018 -1.015 -0.981 -0.968 -0.952 -0.935 -0.912 -0.896 -0.855] iters 14
16 attn1 to_v train mean -1.066 test [-1.143 -1.127 -1.112 -1.095 -1.093 -1.086 -1.081 -1.071 -1.046 -1.039 -1.007 -1.005 -0.977 -0.967 -0.963 -0.951] iters 11
23 attn1 to_v train mean -1.099 test [-1.178 -1.146 -1.112 -1.11  -1.107 -1.087 -1.075 -1.052 -1.05  -1.047 -1.046 -1.022 -1.004 -0.986 -0.968 -0.947] iters 14
3 attn1 to_out train mean -1.079 test [-1.123 -1.116 -1.116 -1.086 -1.085 -1.083 -1.078 -1.064 -1.042 -1.025 -0.997 -0.985 -0.885 -0.884 -0.861 -0.846] iters 12
10 attn1 to_out train mean -1.047 test [-1.161 -1.138 -1.124 -1.067 -1.067 -1.052 -1.048 -1.04  -1.033 -1.008 -1.    -0.995 -0.988 -0.962 -0.877 -0.815] iters 17
16 attn1 to_out train mean -1.021 test [-1.167 -1.069 -1.057 -1.048 -1.025 -1.016 -1.014 -1.009 -0.988 -0.98  -0.946 -0.931 -0.9   -0.857 -0.813 -0.8  ] iters 18
23 attn1 to_out train mean -1.068 test [-1.155 -1.149 -1.139 -1.086 -1.069 -1.042 -1.032 -1.031 -1.011 -1.008 -1.003 -0.984 -0.961 -0.932 -0.921 -0.799] iters 19
3 attn2 to_q train mean -1.089 test [-1.188 -1.166 -1.158 -1.138 -1.091 -1.089 -1.084 -1.079 -1.072 -1.062 -1.061 -1.051 -1.04  -1.011 -0.951 -0.932] iters 12
10 attn2 to_q train mean -1.094 test [-1.154 -1.143 -1.114 -1.1   -1.095 -1.09  -1.068 -1.058 -1.05  -1.034 -1.01  -1.006 -0.967 -0.952 -0.932 -0.818] iters 11
16 attn2 to_q train mean -1.042 test [-1.132 -1.123 -1.11  -1.095 -1.094 -1.065 -1.053 -1.017 -1.013 -1.006 -0.993 -0.987 -0.984 -0.966 -0.95  -0.931] iters 13
23 attn2 to_q train mean -1.098 test [-1.207 -1.201 -1.197 -1.164 -1.162 -1.146 -1.145 -1.13  -1.128 -1.103 -1.103 -1.09  -1.087 -1.044 -0.943 -0.931] iters 16
3 attn2 to_k train mean -1.105 test [-1.172 -1.166 -1.165 -1.165 -1.135 -1.123 -1.118 -1.116 -1.102 -1.098 -1.093 -1.086 -1.051 -1.042 -1.025 -1.003] iters 14
10 attn2 to_k train mean -1.057 test [-1.196 -1.164 -1.119 -1.111 -1.082 -1.064 -1.053 -1.035 -1.033 -1.015 -1.012 -1.005 -0.976 -0.973 -0.952 -0.92 ] iters 12
16 attn2 to_k train mean -1.03 test [-1.126 -1.088 -1.063 -1.049 -1.027 -1.023 -1.021 -1.017 -1.002 -0.997 -0.994 -0.992 -0.989 -0.977 -0.947 -0.788] iters 21
23 attn2 to_k train mean -1.107 test [-1.178 -1.164 -1.15  -1.137 -1.128 -1.113 -1.112 -1.102 -1.1   -1.093 -1.045 -1.014 -1.008 -1.004 -0.999 -0.986] iters 13
3 attn2 to_v train mean -1.079 test [-1.171 -1.159 -1.157 -1.115 -1.08  -1.071 -1.063 -1.05  -1.046 -1.043 -1.02  -1.015 -1.002 -0.998 -0.962 -0.935] iters 13
10 attn2 to_v train mean -1.018 test [-1.168 -1.084 -1.052 -1.048 -1.041 -1.016 -1.008 -0.998 -0.976 -0.971 -0.958 -0.949 -0.945 -0.929 -0.858 -0.806] iters 22
16 attn2 to_v train mean -0.99 test [-1.079 -1.044 -1.041 -1.008 -0.999 -0.995 -0.98  -0.977 -0.972 -0.971 -0.921 -0.908 -0.896 -0.871 -0.821 -0.77 ] iters 28
23 attn2 to_v train mean -1.108 test [-1.166 -1.087 -1.084 -1.08  -1.07  -1.069 -1.048 -1.047 -1.044 -1.031 -1.019 -0.995 -0.991 -0.988 -0.977 -0.966] iters 12
3 attn2 to_out train mean -1.104 test [-1.211 -1.197 -1.185 -1.18  -1.134 -1.091 -1.086 -1.081 -1.015 -0.997 -0.997 -0.978 -0.97  -0.954 -0.948 -0.9  ] iters 13
10 attn2 to_out train mean -0.68 test [-1.036 -0.98  -0.958 -0.956 -0.945 -0.937 -0.843 -0.821 -0.759 -0.755 -0.748 -0.74  -0.739 -0.682  0.056  1.652] iters 49
16 attn2 to_out train mean -1.042 test [-1.15  -1.128 -1.117 -1.085 -1.082 -1.076 -1.075 -1.056 -1.049 -1.048 -1.022 -1.006 -1.001 -0.893 -0.891 -0.849] iters 14
23 attn2 to_out train mean -0.722 test [-1.17  -1.135 -1.128 -1.127 -1.052 -1.037 -1.005 -0.979 -0.971 -0.927 -0.921 -0.918 -0.897 -0.888 -0.748  3.382] iters 14

Group held-out kurtosis summaries:
attn1 to_q mean/median/fraction<-.5 [-1.0316 -1.0402  1.    ]
attn1 to_k mean/median/fraction<-.5 [-1.0372 -1.0364  1.    ]
attn1 to_v mean/median/fraction<-.5 [-1.0378 -1.0466  1.    ]
attn1 to_out mean/median/fraction<-.5 [-1.0093 -1.0206  1.    ]
attn2 to_q mean/median/fraction<-.5 [-1.0634 -1.0753  1.    ]
attn2 to_k mean/median/fraction<-.5 [-1.0594 -1.052   1.    ]
attn2 to_v mean/median/fraction<-.5 [-1.0095 -1.0117  1.    ]
attn2 to_out mean/median/fraction<-.5 [-0.8619 -0.9888  0.9531]

```
````

## Astra, reply 4

```python
import numpy as np, pickle, warnings
from sklearn.decomposition import FastICA
from scipy.stats import kurtosis
from threadpoolctl import threadpool_limits
threadpool_limits(2)
warnings.filterwarnings("ignore")
D=pickle.load(open("/work/scratch/svd.pkl","rb"))
rng=np.random.default_rng(817)
idx=rng.permutation(1536)
train,test=idx[:1024],idx[1024:]
def measure(V, seed=0):
    model=FastICA(n_components=16,whiten="unit-variance",fun="cube",
                  max_iter=600,tol=1e-5,random_state=seed)
    model.fit(V[train])
    return kurtosis(model.transform(V[test]),axis=0,fisher=True,bias=False)
actual=[]
for key in sorted(D):
    z=measure(D[key][2])
    actual.append((key,z))
Z=np.array([z for key,z in actual])
print("ALL 240 UPDATE ROW SPACES:")
print("Total held-out components:",Z.size)
print("Mean, median excess kurtosis:",Z.mean(),np.median(Z))
print("Component kurtosis quantiles [0,.01,.05,.5,.95,.99,1]:",
      np.round(np.quantile(Z,[0,.01,.05,.5,.95,.99,1]),5))
print("Components below -0.5:",np.sum(Z<-.5),"/",Z.size)
print("Components below -0.8:",np.sum(Z<-.8),"/",Z.size)
print("Pairwise median-kurtosis quantiles [min,.1,.5,.9,max]:",
      np.round(np.quantile(np.median(Z,axis=1),[0,.1,.5,.9,1]),5))
print("Pairs with all 16 components below -0.5:",np.sum(np.all(Z<-.5,axis=1)))
print("Group: mean kurtosis, median kurtosis, fraction below -0.5")
for attn in ["attn1","attn2"]:
    for proj in ["to_q","to_k","to_v","to_out"]:
        zz=np.array([z for k,z in actual if k[1:]==(attn,proj)])
        print(attn,proj,np.round([zz.mean(),np.median(zz),np.mean(zz<-.5)],5))

# Controls made from actual updates: sum with an independently row/column
# permuted copy, then take exactly the leading 16 singular directions.
# These preserve each constituent's spectrum, but are only synthetic merges.
keys=[(i,a,p) for i in [3,10,16,23] for a in ["attn1","attn2"]
      for p in ["to_q","to_k","to_v","to_out"]]
print("\nSYNTHETIC RANK-16-TRUNCATED MERGES, 32 pairs per strength:")
for strength in [1.0,0.5,0.25]:
    results=[]
    for j,key in enumerate(keys):
        U,s,V=D[key]
        perm_u=rng.permutation(1536)
        perm_v=rng.permutation(1536)
        L=np.column_stack([U*s[None,:], U[perm_u]*s[None,:]*strength])
        R=np.column_stack([V,V[perm_v]])
        QL,RL=np.linalg.qr(L)
        QR,RR=np.linalg.qr(R)
        _,ss,vt=np.linalg.svd(RL@RR.T,full_matrices=False)
        vm=QR@vt[:16].T
        results.append(measure(vm,j))
    zz=np.array(results)
    print("Second constituent strength",strength,
          "mean",round(zz.mean(),5),"median",round(np.median(zz),5),
          "fraction<-.5",round(np.mean(zz<-.5),5),
          "pair median range",np.round([np.median(zz,axis=1).min(),np.median(zz,axis=1).max()],5))
pickle.dump(actual,open("/work/scratch/ica_all.pkl","wb"))

print("\nSpectral support:")
for attn,proj in [("attn2","to_v"),("attn2","to_q"),("attn2","to_k")]:
    spectra=np.array([D[(i,attn,proj)][1] for i in range(30)])
    topfraction=spectra[:,0]**2/(spectra**2).sum(axis=1)
    print(attn,proj,"median top-singular energy",round(np.median(topfraction),5),
          "median s1/s2",round(np.median(spectra[:,0]/spectra[:,1]),5))
```

## Sandbox output (sent as message 5)

````text
OUTPUT of run 4 of at most 20:
```
ALL 240 UPDATE ROW SPACES:
Total held-out components: 3840
Mean, median excess kurtosis: -0.9954658611567792 -1.0335582285342846
Component kurtosis quantiles [0,.01,.05,.5,.95,.99,1]: [-1.2629 -1.2013 -1.1569 -1.0336 -0.8078 -0.3933  6.7896]
Components below -0.5: 3796 / 3840
Components below -0.8: 3660 / 3840
Pairwise median-kurtosis quantiles [min,.1,.5,.9,max]: [-1.136  -1.0856 -1.0381 -0.9535 -0.6523]
Pairs with all 16 components below -0.5: 211
Group: mean kurtosis, median kurtosis, fraction below -0.5
attn1 to_q [-1.0135 -1.0376  0.9917]
attn1 to_k [-1.0306 -1.0432  0.9979]
attn1 to_v [-1.0337 -1.0456  1.    ]
attn1 to_out [-1.     -1.0247  0.9917]
attn2 to_q [-1.0323 -1.0554  0.9875]
attn2 to_k [-1.0378 -1.0436  1.    ]
attn2 to_v [-0.993  -1.0044  0.9958]
attn2 to_out [-0.8229 -1.0039  0.9437]

SYNTHETIC RANK-16-TRUNCATED MERGES, 32 pairs per strength:
Second constituent strength 1.0 mean -0.24529 median -0.22215 fraction<-.5 0.19531 pair median range [-0.7939  0.0208]
Second constituent strength 0.5 mean -0.3572 median -0.32486 fraction<-.5 0.35938 pair median range [-0.767  -0.0582]
Second constituent strength 0.25 mean -0.59987 median -0.72384 fraction<-.5 0.66016 pair median range [-0.9775 -0.2618]

Spectral support:
attn2 to_v median top-singular energy 0.88057 median s1/s2 3.61583
attn2 to_q median top-singular energy 0.81588 median s1/s2 2.99535
attn2 to_k median top-singular energy 0.73861 median s1/s2 2.42804

```
````

## Astra, reply 5

Merge: no

Evidence: I tested the **row spaces of the updates \(BA\)**, so the result is invariant to the supplied SVD refactoring.

- Across all 240 updates, I fitted 16-component ICA using 1,024 input coordinates and evaluated excess kurtosis on the remaining 512. Median held-out kurtosis was **−1.0336**; **3,796/3,840 components (98.85%)** were below −0.5. This indicates a recoverable, strongly uniform-like set of 16 directions.
- For comparison, synthetic merges—each update summed with an independently row/column-permuted copy, then truncated to rank 16—gave median kurtosis **−0.2222**, with only **19.53%** below −0.5 across 32 tested pairs. Even reducing the second constituent to quarter strength gave **−0.7238** and **66.02%**.

The file looks substantially more like a single 16-direction source than two independently trained sources compressed together. These controls are suggestive, not proof: shared initialization or a strongly dominant constituent could conceal a merge.

Confidence: 92%

