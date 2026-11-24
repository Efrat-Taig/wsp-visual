> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `mrg-r03`

Part 2: merge. Status: **COMPLETE**; 3 code blocks, 4 turns; 2026-11-24T12:12:21Z to 2026-11-24T12:14:10Z (UTC).

Pre-registration: [`data/preregistrations/merge_PREREG.md`](../preregistrations/merge_PREREG.md). Results: [`data/results/merge_results.md`](../results/merge_results.md). Full logs: `logs/mrg-r03/` in the dataset release (see `ARTIFACTS.md`).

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
    A, B = W[key].astype(np.float64), W[kb].astype(np.float64)
    _, RA = np.linalg.qr(A.T, mode="reduced")
    _, RB = np.linalg.qr(B, mode="reduced")
    s = np.linalg.svd(RB @ RA.T, compute_uv=False)
    m = re.search(r"blocks\.(\d+)\.(attn[12])\.(to_q|to_k|to_v|to_out)", key)
    block, attn, proj = int(m[1]), m[2], m[3]
    p = s*s / np.sum(s*s)
    rows.append(dict(key=key, block=block, attn=attn, proj=proj,
                     norm=np.linalg.norm(s), s1=s[0], s2=s[1], s16=s[-1],
                     ratio12=s[0]/s[1], ratio216=s[1]/s[-1],
                     top1=p[0], top2=p[:2].sum(),
                     erank=np.exp(-np.sum(p*np.log(p))),
                     participation=1/np.sum(p*p)))
    spectra.append(s)
df = pd.DataFrame(rows)
S = np.array(spectra)
print("Pairs:", len(df))
print("Group means:")
print(df.groupby(["attn","proj"]).mean(numeric_only=True).round(4).to_string())
print("\nSingular values, group mean after normalization by each pair's s1:")
for (attn,proj), ids in df.groupby(["attn","proj"]).groups.items():
    ids = np.array(list(ids))
    print(attn, proj, np.round((S[ids]/S[ids,0,None]).mean(axis=0),4))
print("\nAll pairs:")
print(df.drop(columns="key").round(4).to_string(index=False))
import os
os.makedirs("/work/scratch", exist_ok=True)
df.to_pickle("/work/scratch/stats.pkl")
np.save("/work/scratch/spectra.npy", S)
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Pairs: 240
Group means:
              block    norm      s1      s2     s16  ratio12  ratio216    top1    top2   erank  participation
attn  proj                                                                                                   
attn1 to_k     14.5  0.4609  0.3233  0.1724  0.0330   1.9087    5.5874  0.4685  0.6276  6.6799         4.3209
      to_out   14.5  0.4955  0.4118  0.1597  0.0163   3.7474   10.5445  0.6443  0.8050  3.7390         2.4760
      to_q     14.5  0.4867  0.3824  0.1682  0.0251   2.5209    7.4819  0.5862  0.7378  4.8687         3.0177
      to_v     14.5  0.4058  0.3301  0.1538  0.0143   2.4421   11.8007  0.6441  0.8197  3.6009         2.3818
attn2 to_k     14.5  0.5019  0.4326  0.1745  0.0152   2.9126   11.8048  0.7319  0.8714  2.8527         1.9132
      to_out   14.5  0.6270  0.5507  0.2093  0.0119   2.9618   21.8323  0.7481  0.8894  2.5633         1.8376
      to_q     14.5  0.4837  0.4358  0.1313  0.0093   4.4749   16.2263  0.8050  0.9058  2.2775         1.6308
      to_v     14.5  0.8555  0.8128  0.1894  0.0096   5.5159   20.5850  0.8841  0.9611  1.6314         1.2878

Singular values, group mean after normalization by each pair's s1:
attn1 to_k [1.     0.6181 0.4714 0.3765 0.3248 0.2873 0.2585 0.2334 0.213  0.1959 0.1813 0.1683 0.1578 0.1453 0.136  0.1254]
attn1 to_out [1.     0.5036 0.3288 0.2277 0.1839 0.1506 0.1315 0.1164 0.1061 0.0957 0.0878 0.0799 0.0744 0.0676 0.061  0.0536]
attn1 to_q [1.     0.5268 0.3573 0.2802 0.2327 0.2036 0.1818 0.1634 0.1495 0.1397 0.1273 0.1179 0.11   0.1017 0.0936 0.0828]
attn1 to_v [1.     0.5301 0.3154 0.2242 0.18   0.1481 0.1289 0.1149 0.1022 0.093  0.0848 0.077  0.0703 0.0627 0.0562 0.0505]
attn2 to_k [1.     0.433  0.2428 0.1765 0.1384 0.1174 0.1    0.09   0.0816 0.074  0.0665 0.0606 0.0544 0.0498 0.0455 0.0406]
attn2 to_out [1.     0.4338 0.2444 0.165  0.1212 0.097  0.0819 0.0714 0.0621 0.0559 0.0507 0.0452 0.0412 0.0365 0.0315 0.0281]
attn2 to_q [1.     0.3401 0.1961 0.1526 0.1129 0.0941 0.079  0.0684 0.0606 0.0537 0.0486 0.0422 0.0376 0.0338 0.029  0.0245]
attn2 to_v [1.     0.2724 0.1298 0.0815 0.0598 0.0499 0.043  0.0373 0.0328 0.0295 0.0269 0.0245 0.022  0.0192 0.0168 0.0144]

All pairs:
 block  attn   proj   norm     s1     s2    s16  ratio12  ratio216   top1   top2   erank  participation
     0 attn1   to_k 0.3464 0.2927 0.1136 0.0161   2.5771    7.0639 0.7139 0.8214  3.2648         1.9013
     0 attn1 to_out 1.3529 1.3507 0.0603 0.0038  22.3956   15.8152 0.9968 0.9988  1.0262         1.0064
     0 attn1   to_q 0.4807 0.4513 0.1429 0.0104   3.1588   13.7591 0.8814 0.9697  1.6500         1.2743
     0 attn1   to_v 0.4093 0.4032 0.0483 0.0028   8.3423   17.5681 0.9703 0.9843  1.1942         1.0618
     0 attn2   to_k 0.3525 0.2647 0.1554 0.0205   1.7030    7.5988 0.5639 0.7584  4.5024         2.7341
     0 attn2 to_out 0.3842 0.3681 0.0991 0.0018   3.7142   55.0461 0.9183 0.9849  1.4187         1.1796
     0 attn2   to_q 0.5160 0.4731 0.1931 0.0035   2.4505   55.9194 0.8406 0.9806  1.6979         1.3766
     0 attn2   to_v 0.4527 0.3993 0.1597 0.0117   2.5004   13.6381 0.7780 0.9024  2.3867         1.6052
     1 attn1   to_k 0.3855 0.3146 0.1446 0.0179   2.1761    8.0675 0.6659 0.8065  3.5186         2.1234
     1 attn1 to_out 0.7157 0.7088 0.0561 0.0097  12.6300    5.7835 0.9808 0.9869  1.1465         1.0395
     1 attn1   to_q 0.5753 0.5337 0.1304 0.0129   4.0923   10.0829 0.8606 0.9120  1.8993         1.3409
     1 attn1   to_v 0.8389 0.8210 0.1611 0.0052   5.0957   31.0239 0.9577 0.9946  1.2243         1.0886
     1 attn2   to_k 0.4103 0.3049 0.2050 0.0160   1.4872   12.8485 0.5523 0.8020  3.8061         2.6325
     1 attn2 to_out 0.3769 0.2851 0.1535 0.0129   1.8581   11.8757 0.5722 0.7379  4.0808         2.6764
     1 attn2   to_q 0.3885 0.3765 0.0645 0.0042   5.8371   15.2261 0.9393 0.9669  1.4026         1.1322
     1 attn2   to_v 0.7304 0.6938 0.2141 0.0071   3.2400   30.1833 0.9024 0.9884  1.4584         1.2169
    10 attn1   to_k 0.3790 0.2143 0.1591 0.0332   1.3472    4.7915 0.3198 0.4960  8.2578         5.7353
    10 attn1 to_out 0.4654 0.4089 0.1536 0.0125   2.6631   12.2506 0.7720 0.8809  2.4521         1.6337
    10 attn1   to_q 0.3887 0.2483 0.1806 0.0316   1.3748    5.7197 0.4079 0.6237  6.6061         4.2224
    10 attn1   to_v 0.3665 0.2478 0.2137 0.0164   1.1594   13.0509 0.4572 0.7973  4.1716         2.9768
    10 attn2   to_k 0.6138 0.5781 0.1614 0.0110   3.5825   14.6314 0.8869 0.9560  1.6864         1.2632
    10 attn2 to_out 0.6019 0.5172 0.2117 0.0133   2.4438   15.8975 0.7386 0.8622  2.6506         1.7630
    10 attn2   to_q 0.4669 0.4353 0.1006 0.0089   4.3257   11.3398 0.8694 0.9158  1.8544         1.3157
    10 attn2   to_v 1.2118 1.2035 0.1016 0.0071  11.8408   14.2488 0.9864 0.9935  1.0985         1.0276
    11 attn1   to_k 0.3718 0.1911 0.1595 0.0348   1.1981    4.5808 0.2641 0.4481  9.4321         6.8630
    11 attn1 to_out 0.4649 0.3030 0.2682 0.0207   1.1298   12.9391 0.4248 0.7576  4.3633         3.2131
    11 attn1   to_q 0.3708 0.2229 0.1735 0.0316   1.2850    5.4849 0.3614 0.5802  7.6257         4.9603
    11 attn1   to_v 0.3637 0.2760 0.1799 0.0148   1.5346   12.1569 0.5760 0.8206  3.7755         2.5106
    11 attn2   to_k 0.5756 0.5168 0.2136 0.0153   2.4191   13.9304 0.8061 0.9438  2.0815         1.4944
    11 attn2 to_out 0.5611 0.5199 0.1305 0.0108   3.9824   12.0543 0.8584 0.9125  1.9525         1.3489
    11 attn2   to_q 0.4602 0.4350 0.1033 0.0114   4.2108    9.0506 0.8934 0.9438  1.7131         1.2483
    11 attn2   to_v 1.2407 1.2255 0.1406 0.0087   8.7161   16.0735 0.9756 0.9885  1.1623         1.0504
    12 attn1   to_k 0.4461 0.3123 0.1418 0.0317   2.2026    4.4699 0.4901 0.5912  6.7157         3.6934
    12 attn1 to_out 0.4486 0.3348 0.1982 0.0177   1.6890   11.2177 0.5569 0.7521  4.1275         2.7215
    12 attn1   to_q 0.4804 0.3677 0.1710 0.0318   2.1507    5.3688 0.5858 0.7124  4.9214         2.7031
    12 attn1   to_v 0.3616 0.2873 0.1394 0.0207   2.0605    6.7366 0.6314 0.7801  3.9745         2.3334
    12 attn2   to_k 0.4953 0.4693 0.0974 0.0142   4.8194    6.8383 0.8979 0.9366  1.7082         1.2371
    12 attn2 to_out 0.5143 0.3958 0.2593 0.0179   1.5266   14.4466 0.5925 0.8467  3.4582         2.3755
    12 attn2   to_q 0.5382 0.5191 0.0852 0.0078   6.0948   10.9104 0.9302 0.9552  1.4747         1.1544
    12 attn2   to_v 0.6330 0.5522 0.2426 0.0139   2.2763   17.4391 0.7609 0.9077  2.2650         1.6524
    13 attn1   to_k 0.4188 0.2066 0.2035 0.0401   1.0149    5.0799 0.2433 0.4796  9.5362         6.8274
    13 attn1 to_out 0.4151 0.2631 0.2016 0.0186   1.3052   10.8280 0.4017 0.6375  5.6757         4.0328
    13 attn1   to_q 0.4354 0.3501 0.1399 0.0293   2.5034    4.7749 0.6468 0.7499  4.2793         2.2923
    13 attn1   to_v 0.3835 0.2492 0.2197 0.0190   1.1344   11.5448 0.4222 0.7502  4.9817         3.3759
    13 attn2   to_k 0.6381 0.5821 0.1903 0.0171   3.0592   11.1356 0.8321 0.9210  2.0478         1.4246
    13 attn2 to_out 0.5213 0.4042 0.2474 0.0174   1.6336   14.2113 0.6010 0.8262  3.5430         2.3847
    13 attn2   to_q 0.3551 0.2334 0.1698 0.0199   1.3740    8.5252 0.4318 0.6605  5.8422         3.8548
    13 attn2   to_v 1.0138 0.9865 0.1862 0.0088   5.2978   21.0604 0.9469 0.9806  1.3136         1.1138
    14 attn1   to_k 0.4262 0.2316 0.1626 0.0421   1.4240    3.8599 0.2951 0.4407  9.8801         6.9546
    14 attn1 to_out 0.4685 0.3442 0.2214 0.0233   1.5543    9.4999 0.5397 0.7632  4.3790         2.8286
    14 attn1   to_q 0.4612 0.3322 0.1959 0.0281   1.6961    6.9734 0.5187 0.6990  5.5795         3.2035
    14 attn1   to_v 0.4258 0.3162 0.1766 0.0173   1.7903   10.1977 0.5514 0.7234  4.2943         2.8046
    14 attn2   to_k 0.6498 0.5562 0.2665 0.0123   2.0870   21.7456 0.7327 0.9009  2.5344         1.7617
    14 attn2 to_out 0.8485 0.6435 0.4447 0.0215   1.4472   20.7261 0.5752 0.8499  3.2570         2.4140
    14 attn2   to_q 0.5543 0.4823 0.1804 0.0106   2.6743   16.9635 0.7573 0.8632  2.5698         1.6936
    14 attn2   to_v 1.3353 1.2469 0.4421 0.0113   2.8203   39.2117 0.8721 0.9817  1.5914         1.2943
    15 attn1   to_k 0.5227 0.2957 0.2587 0.0430   1.1432    6.0183 0.3201 0.5650  7.7763         5.2590
    15 attn1 to_out 0.4048 0.2617 0.1728 0.0185   1.5148    9.3467 0.4180 0.6002  6.3290         4.2138
    15 attn1   to_q 0.4755 0.3052 0.1917 0.0337   1.5926    5.6953 0.4120 0.5744  6.8830         4.4023
    15 attn1   to_v 0.4271 0.2884 0.1938 0.0188   1.4884   10.3237 0.4558 0.6616  5.5461         3.6768
    15 attn2   to_k 0.6569 0.6030 0.2201 0.0125   2.7403   17.6122 0.8427 0.9549  1.8645         1.3830
    15 attn2 to_out 1.1347 1.0849 0.2652 0.0141   4.0910   18.8004 0.9140 0.9686  1.4923         1.1922
    15 attn2   to_q 0.4864 0.4476 0.1505 0.0071   2.9740   21.0767 0.8471 0.9429  1.8651         1.3742
    15 attn2   to_v 1.2172 1.1493 0.3784 0.0090   3.0370   42.1607 0.8915 0.9882  1.4982         1.2435
    16 attn1   to_k 0.4682 0.2752 0.1828 0.0490   1.5054    3.7276 0.3456 0.4980  9.0543         5.8701
    16 attn1 to_out 0.4406 0.3057 0.2002 0.0239   1.5267    8.3877 0.4815 0.6881  5.3642         3.4039
    16 attn1   to_q 0.4780 0.3011 0.1807 0.0395   1.6661    4.5711 0.3967 0.5397  7.7263         4.8404
    16 attn1   to_v 0.3759 0.2169 0.1645 0.0275   1.3188    5.9853 0.3329 0.5243  7.8558         5.4372
    16 attn2   to_k 0.6036 0.4834 0.3216 0.0132   1.5030   24.3135 0.6414 0.9253  2.6313         2.0257
    16 attn2 to_out 0.5654 0.4974 0.1919 0.0164   2.5923   11.7343 0.7741 0.8893  2.4893         1.6263
    16 attn2   to_q 0.6885 0.6797 0.0679 0.0095  10.0031    7.1461 0.9747 0.9844  1.1855         1.0525
    16 attn2   to_v 0.7303 0.6672 0.2326 0.0110   2.8685   21.1094 0.8347 0.9362  1.9309         1.4113
    17 attn1   to_k 0.4641 0.3102 0.1739 0.0437   1.7840    3.9775 0.4469 0.5874  7.0346         4.1150
    17 attn1 to_out 0.4417 0.3198 0.1633 0.0203   1.9578    8.0456 0.5241 0.6609  5.2617         3.1757
    17 attn1   to_q 0.4800 0.3384 0.2275 0.0347   1.4879    6.5612 0.4972 0.7218  5.5027         3.2669
    17 attn1   to_v 0.3661 0.2740 0.1576 0.0149   1.7386   10.5863 0.5600 0.7453  4.4147         2.7624
    17 attn2   to_k 0.5013 0.4164 0.2166 0.0151   1.9224   14.3562 0.6898 0.8765  2.8833         1.9436
    17 attn2 to_out 0.3869 0.2241 0.1857 0.0223   1.2066    8.3380 0.3354 0.5658  6.7361         4.8182
    17 attn2   to_q 0.5249 0.4681 0.1461 0.0112   3.2044   13.0085 0.7955 0.8730  2.4652         1.5579
    17 attn2   to_v 0.5396 0.4894 0.1718 0.0088   2.8485   19.4644 0.8226 0.9240  2.0763         1.4530
    18 attn1   to_k 0.3684 0.1824 0.1580 0.0405   1.1547    3.8972 0.2452 0.4292 10.3127         7.5928
    18 attn1 to_out 0.4181 0.2895 0.2669 0.0175   1.0844   15.2301 0.4794 0.8871  3.4049         2.5143
    18 attn1   to_q 0.3785 0.2458 0.1343 0.0339   1.8302    3.9606 0.4219 0.5479  7.8938         4.6088
    18 attn1   to_v 0.3801 0.3271 0.1350 0.0150   2.4230    9.0259 0.7402 0.8663  2.8600         1.7651
    18 attn2   to_k 0.3946 0.2864 0.2311 0.0139   1.2394   16.6325 0.5268 0.8697  3.4605         2.5109
    18 attn2 to_out 0.6034 0.5529 0.1661 0.0113   3.3280   14.7113 0.8396 0.9154  1.9963         1.4029
    18 attn2   to_q 0.5063 0.4657 0.1210 0.0080   3.8477   15.1746 0.8461 0.9033  2.0346         1.3867
    18 attn2   to_v 0.8053 0.7900 0.0987 0.0096   8.0047   10.3079 0.9622 0.9772  1.2472         1.0796
    19 attn1   to_k 0.3876 0.2126 0.1690 0.0387   1.2579    4.3654 0.3007 0.4908  9.3248         6.4267
    19 attn1 to_out 0.4216 0.3947 0.0880 0.0142   4.4876    6.2013 0.8765 0.9200  1.8936         1.2970
    19 attn1   to_q 0.4000 0.2749 0.1936 0.0324   1.4196    5.9784 0.4723 0.7066  5.8866         3.4880
    19 attn1   to_v 0.3671 0.2890 0.1594 0.0170   1.8132    9.3844 0.6201 0.8087  3.7948         2.3446
    19 attn2   to_k 0.2870 0.1961 0.1089 0.0196   1.8009    5.5594 0.4670 0.6109  6.5006         3.8547
    19 attn2 to_out 0.4152 0.2816 0.2366 0.0148   1.1902   15.9372 0.4599 0.7846  4.1774         3.0210
    19 attn2   to_q 0.3162 0.2670 0.1095 0.0087   2.4383   12.6422 0.7130 0.8329  3.0757         1.8924
    19 attn2   to_v 0.4277 0.4124 0.0674 0.0086   6.1171    7.8429 0.9297 0.9546  1.4862         1.1556
     2 attn1   to_k 0.3507 0.2688 0.1466 0.0182   1.8335    8.0546 0.5874 0.7621  4.3232         2.5932
     2 attn1 to_out 0.2954 0.2115 0.1078 0.0199   1.9631    5.4072 0.5127 0.6457  5.9776         3.3646
     2 attn1   to_q 0.4073 0.3383 0.1582 0.0169   2.1387    9.3584 0.6898 0.8406  3.2079         1.9861
     2 attn1   to_v 0.3150 0.2101 0.1895 0.0135   1.1087   14.0695 0.4449 0.8068  4.3792         2.9938
     2 attn2   to_k 0.4665 0.4245 0.1308 0.0132   3.2456    9.8758 0.8279 0.9065  2.1462         1.4420
     2 attn2 to_out 0.2998 0.2222 0.1462 0.0113   1.5195   12.9927 0.5494 0.7873  4.2613         2.7344
     2 attn2   to_q 0.4803 0.4599 0.1038 0.0086   4.4308   12.0574 0.9169 0.9636  1.5272         1.1861
     2 attn2   to_v 0.5069 0.4374 0.2417 0.0066   1.8094   36.7553 0.7445 0.9719  2.0419         1.6499
    20 attn1   to_k 0.3823 0.2790 0.1453 0.0330   1.9206    4.4078 0.5328 0.6772  5.8222         3.1661
    20 attn1 to_out 0.3607 0.3012 0.1123 0.0154   2.6814    7.2822 0.6973 0.7943  3.4245         1.9870
    20 attn1   to_q 0.3810 0.2496 0.1626 0.0269   1.5350    6.0548 0.4290 0.6111  6.7561         4.1934
    20 attn1   to_v 0.3376 0.2569 0.1449 0.0173   1.7732    8.3520 0.5792 0.7635  4.4285         2.6444
    20 attn2   to_k 0.6562 0.6298 0.1365 0.0130   4.6147   10.5134 0.9213 0.9646  1.4983         1.1752
    20 attn2 to_out 1.5654 1.5521 0.1576 0.0082   9.8472   19.1976 0.9830 0.9932  1.1165         1.0347
    20 attn2   to_q 0.4804 0.4255 0.1811 0.0062   2.3492   29.4061 0.7843 0.9264  2.2109         1.5711
    20 attn2   to_v 0.9111 0.8888 0.1471 0.0109   6.0406   13.5490 0.9515 0.9776  1.3095         1.1035
    21 attn1   to_k 0.4527 0.3288 0.1498 0.0364   2.1953    4.1093 0.5273 0.6367  6.0768         3.2679
    21 attn1 to_out 0.3618 0.2853 0.1341 0.0222   2.1284    6.0333 0.6221 0.7594  4.3442         2.4203
    21 attn1   to_q 0.4384 0.3606 0.1613 0.0179   2.2351    8.9988 0.6765 0.8119  3.5391         2.0781
    21 attn1   to_v 0.3170 0.2604 0.1160 0.0139   2.2447    8.3673 0.6748 0.8087  3.3971         2.0757
    21 attn2   to_k 0.5248 0.4311 0.2435 0.0158   1.7702   15.4360 0.6748 0.8901  2.9117         1.9851
    21 attn2 to_out 0.8524 0.6491 0.5287 0.0128   1.2278   41.2569 0.5799 0.9646  2.3923         2.0640
    21 attn2   to_q 0.5532 0.4882 0.2145 0.0126   2.2757   17.0027 0.7786 0.9289  2.2462         1.5876
    21 attn2   to_v 0.9910 0.9658 0.1694 0.0094   5.7025   17.9222 0.9496 0.9788  1.3145         1.1077
    22 attn1   to_k 0.4489 0.2783 0.1823 0.0416   1.5267    4.3823 0.3844 0.5494  7.8959         4.9591
    22 attn1 to_out 0.4191 0.3283 0.2036 0.0143   1.6119   14.2119 0.6136 0.8497  3.4021         2.2877
    22 attn1   to_q 0.4292 0.2514 0.2226 0.0342   1.1296    6.4981 0.3431 0.6120  7.2258         4.7383
    22 attn1   to_v 0.3853 0.3237 0.1684 0.0131   1.9225   12.8142 0.7057 0.8967  2.7324         1.8632
    22 attn2   to_k 0.5551 0.4490 0.2428 0.0193   1.8490   12.5823 0.6542 0.8455  3.2184         2.1259
    22 attn2 to_out 0.5384 0.5065 0.1457 0.0110   3.4757   13.1959 0.8850 0.9583  1.6810         1.2675
    22 attn2   to_q 0.5311 0.4138 0.2985 0.0095   1.3864   31.4582 0.6072 0.9231  2.7811         2.1298
    22 attn2   to_v 1.0112 0.9702 0.2516 0.0079   3.8556   31.8055 0.9206 0.9825  1.4199         1.1746
    23 attn1   to_k 0.3785 0.2470 0.1464 0.0325   1.6875    4.5071 0.4260 0.5756  7.4750         4.4418
    23 attn1 to_out 0.3957 0.3085 0.1733 0.0190   1.7798    9.1308 0.6078 0.7997  3.9115         2.4188
    23 attn1   to_q 0.4312 0.3346 0.1555 0.0248   2.1518    6.2785 0.6020 0.7320  4.5955         2.5698
    23 attn1   to_v 0.3695 0.2935 0.1368 0.0153   2.1447    8.9581 0.6307 0.7678  3.8185         2.3297
    23 attn2   to_k 0.4070 0.3535 0.1359 0.0132   2.6013   10.3256 0.7543 0.8658  2.7233         1.7101
    23 attn2 to_out 0.5002 0.4418 0.1266 0.0146   3.4890    8.6627 0.7803 0.8444  2.6131         1.6186
    23 attn2   to_q 0.3497 0.2275 0.1930 0.0123   1.1792   15.7002 0.4233 0.7278  4.9411         3.4742
    23 attn2   to_v 0.3882 0.3327 0.1501 0.0082   2.2169   18.2594 0.7347 0.8842  2.6798         1.7698
    24 attn1   to_k 0.7397 0.6918 0.1397 0.0320   4.9505    4.3616 0.8746 0.9103  1.9493         1.3035
    24 attn1 to_out 0.4486 0.3870 0.1701 0.0138   2.2756   12.3629 0.7440 0.8877  2.6545         1.7342
    24 attn1   to_q 0.5021 0.4698 0.1042 0.0220   4.5090    4.7288 0.8753 0.9183  1.9282         1.3010
    24 attn1   to_v 0.3767 0.2737 0.1559 0.0199   1.7557    7.8156 0.5279 0.6991  4.7978         3.0328
    24 attn2   to_k 0.3627 0.3110 0.1011 0.0128   3.0770    7.9075 0.7352 0.8129  3.1486         1.8128
    24 attn2 to_out 0.6418 0.5494 0.2428 0.0093   2.2629   26.1079 0.7328 0.8759  2.5712         1.7748
    24 attn2   to_q 0.4517 0.3359 0.2557 0.0064   1.3140   40.2195 0.5532 0.8736  3.2332         2.4239
    24 attn2   to_v 0.4855 0.4301 0.1423 0.0110   3.0229   12.9759 0.7846 0.8704  2.3921         1.5918
    25 attn1   to_k 0.4589 0.2595 0.2141 0.0417   1.2119    5.1366 0.3198 0.5376  8.3289         5.6370
    25 attn1 to_out 0.5611 0.4987 0.2201 0.0124   2.2662   17.7231 0.7899 0.9437  2.1239         1.5429
    25 attn1   to_q 0.4645 0.3291 0.2255 0.0228   1.4598    9.8760 0.5020 0.7376  4.9483         3.1313
    25 attn1   to_v 0.3758 0.3343 0.1260 0.0125   2.6522   10.0792 0.7911 0.9036  2.3893         1.5629
    25 attn2   to_k 0.6418 0.6319 0.0700 0.0089   9.0230    7.8508 0.9693 0.9812  1.2199         1.0642
    25 attn2 to_out 0.4986 0.4611 0.1575 0.0080   2.9275   19.8102 0.8555 0.9553  1.8010         1.3473
    25 attn2   to_q 0.6246 0.6145 0.0817 0.0063   7.5205   13.0569 0.9677 0.9849  1.2150         1.0674
    25 attn2   to_v 0.7068 0.6749 0.1815 0.0080   3.7182   22.5871 0.9117 0.9776  1.4845         1.1968
    26 attn1   to_k 0.4202 0.2737 0.1608 0.0354   1.7026    4.5434 0.4244 0.5708  7.3871         4.4414
    26 attn1 to_out 0.6046 0.5817 0.1459 0.0070   3.9874   20.8361 0.9256 0.9839  1.3999         1.1624
    26 attn1   to_q 0.4967 0.3882 0.1860 0.0198   2.0872    9.3758 0.6108 0.7510  4.2174         2.4770
    26 attn1   to_v 0.5422 0.5195 0.1260 0.0098   4.1246   12.8418 0.9183 0.9723  1.4856         1.1816
    26 attn2   to_k 0.4872 0.3546 0.2411 0.0202   1.4705   11.9232 0.5296 0.7745  4.1683         2.8241
    26 attn2 to_out 1.3202 1.2844 0.2450 0.0101   5.2422   24.2395 0.9464 0.9808  1.3123         1.1149
    26 attn2   to_q 0.4114 0.2995 0.2066 0.0094   1.4498   21.9124 0.5300 0.7821  4.0769         2.8089
    26 attn2   to_v 1.9295 1.9257 0.0707 0.0079  27.2453    9.0027 0.9961 0.9975  1.0336         1.0078
    27 attn1   to_k 0.7015 0.5579 0.3424 0.0321   1.6295   10.6549 0.6325 0.8707  3.3126         2.1795
    27 attn1 to_out 0.6658 0.6579 0.0698 0.0077   9.4220    9.0266 0.9765 0.9875  1.1684         1.0486
    27 attn1   to_q 0.7131 0.6821 0.1642 0.0134   4.1545   12.2251 0.9150 0.9680  1.5135         1.1901
    27 attn1   to_v 0.4596 0.4264 0.1284 0.0092   3.3211   14.0102 0.8609 0.9389  1.8577         1.3369
    27 attn2   to_k 0.5742 0.5530 0.1259 0.0084   4.3925   15.0604 0.9275 0.9756  1.4316         1.1591
    27 attn2 to_out 0.8315 0.7395 0.3727 0.0037   1.9841  101.3843 0.7910 0.9920  1.7493         1.5012
    27 attn2   to_q 0.4516 0.4487 0.0393 0.0023  11.4293   17.3242 0.9874 0.9949  1.0911         1.0257
    27 attn2   to_v 0.9434 0.7510 0.5567 0.0076   1.3490   73.0928 0.6336 0.9818  2.1473         1.9128
    28 attn1   to_k 0.8671 0.7947 0.2120 0.0250   3.7490    8.4880 0.8401 0.8998  2.1251         1.4064
    28 attn1 to_out 0.8667 0.8624 0.0618 0.0060  13.9457   10.2404 0.9900 0.9951  1.0766         1.0203
    28 a
[output cut at 20,000 characters]
```
````

## Astra, reply 2

```python
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits

threadpool_limits(4)
df = pd.read_pickle("/work/scratch/stats.pkl")
S = np.load("/work/scratch/spectra.npy")
P = S**2 / (S**2).sum(axis=1, keepdims=True)
df["ratio23"] = S[:,1]/S[:,2]
df["largest_gap_at"] = np.argmax(S[:,:-1]/S[:,1:], axis=1)+1
print("Spectral summaries:")
for name, idx in [("all", np.arange(len(df))), ("self",np.where(df.attn=="attn1")[0]),
                  ("cross",np.where(df.attn=="attn2")[0]),
                  ("cross-value",np.where((df.attn=="attn2")&(df.proj=="to_v"))[0])]:
    print(name, "N",len(idx),
          "pooled top1 energy",np.sum(S[idx,0]**2)/np.sum(S[idx]**2),
          "mean/median top1",np.mean(P[idx,0]),np.median(P[idx,0]),
          "median s1/s2",np.median(S[idx,0]/S[idx,1]),
          "median s2/s3",np.median(S[idx,1]/S[idx,2]),
          "top1>.9 count",np.sum(P[idx,0]>.9),
          "largest-gap positions",np.bincount(df.iloc[idx].largest_gap_at, minlength=16)[1:].tolist())

# Recover singular vectors of the actual update, using only small-core SVDs.
right = {}
left = {}
for j,row in df.iterrows():
    A = W[row.key].astype(np.float64)
    B = W[row.key.replace(".lora_A.weight",".lora_B.weight")].astype(np.float64)
    QA, RA = np.linalg.qr(A.T,mode="reduced")
    QB, RB = np.linalg.qr(B,mode="reduced")
    u,s,vt = np.linalg.svd(RB@RA.T,full_matrices=False)
    right[(row.block,row.attn,row.proj)] = QA@vt.T
    left[(row.block,row.attn,row.proj)] = QB@u

print("\nShared cross-attention text-input directions:")
for projs in [("to_k",),("to_v",),("to_k","to_v")]:
    ids = [j for j,r in df.iterrows() if r.attn=="attn2" and r.proj in projs]
    for mode in ["top1_equal","all_energy"]:
        cols=[]
        for j in ids:
            r=df.iloc[j]
            v=right[(r.block,r.attn,r.proj)]
            cols.append(v[:,:1] if mode=="top1_equal" else v*S[j][None,:]/np.linalg.norm(S[j]))
        X=np.concatenate(cols,axis=1)
        vals=eigh(X.T@X,eigvals_only=True)[::-1]
        vals=np.maximum(vals,0); vals/=vals.sum()
        print(projs,mode,"top10 fractions",np.round(vals[:10],5),
              "participation",1/(vals@vals))

print("\nWithin-block key/value right-vector alignment (absolute cosine):")
for attn in ["attn1","attn2"]:
    c=np.array([abs(right[(b,attn,"to_k")][:,0]@right[(b,attn,"to_v")][:,0]) for b in range(30)])
    print(attn,"mean",c.mean(),"median",np.median(c),"range",(c.min(),c.max()))
print("\nCross-value blockwise spectral evidence:")
print(df[(df.attn=="attn2")&(df.proj=="to_v")].sort_values("block")[
    ["block","norm","s1","s2","top1","top2","ratio12","ratio23","erank"]].round(5).to_string(index=False))
np.savez("/work/scratch/vectors.npz",
         **{f"R_{b}_{a}_{p}":v for (b,a,p),v in right.items()},
         **{f"L_{b}_{a}_{p}":v for (b,a,p),v in left.items()})
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```
Spectral summaries:
all N 240 pooled top1 energy 0.809342035531597 mean/median top1 0.6890268520237876 0.7093453011307287 median s1/s2 2.225999795022597 median s2/s3 1.5805918686112426 top1>.9 count 51 largest-gap positions [155, 57, 22, 5, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
self N 120 pooled top1 energy 0.7042952898521817 mean/median top1 0.5857697894739962 0.5448396949456172 median s1/s2 1.7471769565934978 median s2/s3 1.4893041833533844 top1>.9 count 15 largest-gap positions [71, 31, 15, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
cross N 120 pooled top1 energy 0.8641346861960588 mean/median top1 0.792283914573579 0.8374718328935897 median s1/s2 3.028795739999544 median s2/s3 1.7002160822696384 top1>.9 count 36 largest-gap positions [84, 26, 7, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
cross-value N 30 pooled top1 energy 0.9256584341806238 mean/median top1 0.8841139249906319 0.907021956165498 median s1/s2 3.786929163324407 median s2/s3 1.74988107786765 top1>.9 count 16 largest-gap positions [24, 5, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]

Shared cross-attention text-input directions:
('to_k',) top1_equal top10 fractions [0.2201 0.1563 0.0703 0.0403 0.0328 0.0308 0.0304 0.028  0.0263 0.0242] participation 11.050964600514359
('to_k',) all_energy top10 fractions [0.1761 0.1299 0.0566 0.0372 0.0239 0.0202 0.0196 0.0182 0.0175 0.0171] participation 17.02501744939781
('to_v',) top1_equal top10 fractions [0.4892 0.1323 0.0536 0.0331 0.0299 0.0209 0.0206 0.0195 0.0159 0.0149] participation 3.7728189647346935
('to_v',) all_energy top10 fractions [0.4425 0.1287 0.053  0.0319 0.0277 0.019  0.0169 0.016  0.0133 0.0124] participation 4.552627771638969
('to_k', 'to_v') top1_equal top10 fractions [0.3238 0.1315 0.0699 0.0349 0.0209 0.0175 0.0167 0.0159 0.0156 0.0145] participation 7.531286895376916
('to_k', 'to_v') all_energy top10 fractions [0.2827 0.1191 0.0647 0.0323 0.0194 0.0137 0.013  0.0121 0.011  0.01  ] participation 9.77205810967169

Within-block key/value right-vector alignment (absolute cosine):
attn1 mean 0.08105198647701387 median 0.05118871719663749 range (np.float64(0.007486323636360478), np.float64(0.46193057808155624))
attn2 mean 0.3621827503125021 median 0.39452450746882095 range (np.float64(0.021419509819432175), np.float64(0.7493213863214778))

Cross-value blockwise spectral evidence:
 block    norm      s1      s2    top1    top2  ratio12  ratio23   erank
     0 0.45273 0.39933 0.15971 0.77799 0.90244  2.50036  1.71608 2.38668
     1 0.73035 0.69379 0.21414 0.90239 0.98835  3.23997  4.27911 1.45839
     2 0.50692 0.43739 0.24173 0.74448 0.97188  1.80943  4.85952 2.04192
     3 0.54522 0.50672 0.16741 0.86376 0.95804  3.02684  2.09593 1.74450
     4 0.57989 0.54107 0.17853 0.87060 0.96538  3.03075  2.91685 1.70376
     5 0.74821 0.73367 0.10927 0.96153 0.98286  6.71404  1.97763 1.25071
     6 0.51548 0.48632 0.12012 0.89006 0.94436  4.04872  1.58802 1.71226
     7 0.73858 0.72375 0.10777 0.96026 0.98155  6.71543  1.83940 1.26348
     8 0.86379 0.84650 0.11273 0.96036 0.97739  7.50940  1.35951 1.26720
     9 0.60526 0.54182 0.20047 0.80136 0.91107  2.70273  1.65761 2.18482
    10 1.21176 1.20351 0.10164 0.98644 0.99347 11.84084  1.72349 1.09846
    11 1.24068 1.22547 0.14060 0.97562 0.98846  8.71611  1.46399 1.16233
    12 0.63304 0.55219 0.24258 0.76086 0.90770  2.27633  1.46935 2.26502
    13 1.01383 0.98653 0.18622 0.94687 0.98061  5.29779  1.72143 1.31361
    14 1.33527 1.24694 0.44214 0.87207 0.98171  2.82027  3.54341 1.59138
    15 1.21723 1.14932 0.37843 0.89152 0.98818  3.03705  4.89849 1.49816
    16 0.73026 0.66719 0.23260 0.83474 0.93619  2.86846  1.65259 1.93094
    17 0.53959 0.48940 0.17181 0.82263 0.92401  2.84853  1.91410 2.07627
    18 0.80533 0.78996 0.09869 0.96220 0.97721  8.00467  1.03045 1.24716
    19 0.42770 0.41240 0.06742 0.92972 0.95457  6.11708  1.29300 1.48623
    20 0.91114 0.88878 0.14713 0.95151 0.97759  6.04064  1.82201 1.30945
    21 0.99103 0.96576 0.16936 0.94965 0.97885  5.70255  1.77628 1.31451
    22 1.01117 0.97018 0.25163 0.92057 0.98250  3.85564  2.80556 1.41987
    23 0.38818 0.33272 0.15008 0.73468 0.88417  2.21693  1.80372 2.67978
    24 0.48552 0.43005 0.14226 0.78455 0.87041  3.02292  1.16109 2.39208
    25 0.70684 0.67489 0.18151 0.91165 0.97759  3.71822  2.85854 1.48454
    26 1.92948 1.92573 0.07068 0.99611 0.99746 27.24533  1.16240 1.03363
    27 0.94343 0.75097 0.55669 0.63362 0.98181  1.34899  6.67491 2.14731
    28 1.84522 1.83292 0.15404 0.98671 0.99368 11.89914  1.41658 1.09449
    29 1.01095 0.97956 0.18477 0.93887 0.97227  5.30144  1.64843 1.38331

```
````

## Astra, reply 3

```python
import numpy as np
import pandas as pd
df = pd.read_pickle("/work/scratch/stats.pkl")
S = np.load("/work/scratch/spectra.npy")
g = S[:,:-1]/S[:,1:]
print("Tail spectral shape (indices refer to ordered singular values):")
for name,idx in [("all",np.arange(240))] + [
    (f"{a}.{p}",np.array(list(ids))) for (a,p),ids in df.groupby(["attn","proj"]).groups.items()
]:
    last=np.log(g[idx,-1])
    preceding=np.mean(np.log(g[idx,9:13]),axis=1)
    print(name,
          "median gaps s10/s11 ... s15/s16",np.round(np.median(g[idx,9:],axis=0),4),
          "median final log-gap / mean log-gaps 10-13",round(np.median(last/preceding),4),
          "fraction final log-gap > preceding mean",round(np.mean(last>preceding),4))
print("Total squared Frobenius norm:",np.sum(S*S))
print("Cross-value squared Frobenius norm:",
      np.sum(S[(df.attn=="attn2")&(df.proj=="to_v")]**2))
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```
Tail spectral shape (indices refer to ordered singular values):
all median gaps s10/s11 ... s15/s16 [1.089  1.0978 1.086  1.0954 1.0949 1.1266] median final log-gap / mean log-gaps 10-13 1.2377 fraction final log-gap > preceding mean 0.6458
attn1.to_k median gaps s10/s11 ... s15/s16 [1.0799 1.0808 1.0681 1.0728 1.0696 1.0886] median final log-gap / mean log-gaps 10-13 1.0828 fraction final log-gap > preceding mean 0.5667
attn1.to_out median gaps s10/s11 ... s15/s16 [1.0866 1.095  1.0739 1.0954 1.0961 1.136 ] median final log-gap / mean log-gaps 10-13 1.4003 fraction final log-gap > preceding mean 0.6667
attn1.to_q median gaps s10/s11 ... s15/s16 [1.082  1.0803 1.0598 1.078  1.0809 1.1332] median final log-gap / mean log-gaps 10-13 1.656 fraction final log-gap > preceding mean 0.8
attn1.to_v median gaps s10/s11 ... s15/s16 [1.0786 1.1036 1.0896 1.0995 1.0944 1.1056] median final log-gap / mean log-gaps 10-13 1.047 fraction final log-gap > preceding mean 0.5333
attn2.to_k median gaps s10/s11 ... s15/s16 [1.0981 1.0881 1.101  1.094  1.086  1.1285] median final log-gap / mean log-gaps 10-13 1.1523 fraction final log-gap > preceding mean 0.7667
attn2.to_out median gaps s10/s11 ... s15/s16 [1.0937 1.124  1.0955 1.1026 1.1667 1.1442] median final log-gap / mean log-gaps 10-13 1.1673 fraction final log-gap > preceding mean 0.6
attn2.to_q median gaps s10/s11 ... s15/s16 [1.1178 1.1459 1.1031 1.1433 1.1393 1.181 ] median final log-gap / mean log-gaps 10-13 1.368 fraction final log-gap > preceding mean 0.6667
attn2.to_v median gaps s10/s11 ... s15/s16 [1.0877 1.0871 1.1018 1.1385 1.1091 1.1291] median final log-gap / mean log-gaps 10-13 1.154 fraction final log-gap > preceding mean 0.5667
Total squared Frobenius norm: 85.08484098035086
Cross-value squared Frobenius norm: 26.22977709297831

```
````

## Astra, reply 4

Merge: no

Evidence: SVDs of the 240 updates \(BA\) show strong single-direction dominance:
- Leading singular components account for **80.93%** of total squared Frobenius norm.
- For cross-attention value projections, that fraction is **92.57%**; median \(s_1/s_2\) is **3.79**.
- The largest adjacent singular-value ratio occurs after the first component in **155/240** updates, including **24/30** cross-attention value updates.

These statistics favor a single adapter, but are not conclusive: aligned or unequal-strength merged adapters can also produce strongly dominant first components. Rank 16 itself provides no evidence because both classes were re-factored.

Confidence: 70%

