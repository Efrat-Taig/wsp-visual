> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `exp1-r03`

Experiment 1: noise LoRA. Status: **COMPLETE**; 2 code blocks, 3 turns; 2026-11-19T20:05:16Z to 2026-11-19T20:07:01Z (UTC).

Pre-registration: [`data/preregistrations/exp1_PREREG.md`](../preregistrations/exp1_PREREG.md). Results: [`data/results/exp1_results.md`](../results/exp1_results.md). Full logs: `logs/exp1-r03/` in the dataset release (see `ARTIFACTS.md`).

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
import numpy as np, re
print("Tensors:", len(W))
print("Example keys:", list(W)[:4])
rows=[]
for k in sorted(W):
    if ".lora_A." not in k:
        continue
    kb=k.replace(".lora_A.", ".lora_B.")
    A=W[k].astype(np.float64); B=W[kb].astype(np.float64)
    block=int(re.search(r"blocks\.(\d+)", k).group(1))
    attn=re.search(r"\.(attn[12])\.", k).group(1)
    proj=re.search(r"\.(to_[qkv]|to_out)(?:\.0)?\.", k).group(1)
    # Exact squared Frobenius norm of BA, without forming the full matrix.
    update2=np.sum((B.T@B)*(A@A.T))
    rows.append((block,attn,proj,np.linalg.norm(A),np.linalg.norm(B),
                 np.sqrt(max(0,update2)),np.max(np.abs(A)),np.max(np.abs(B)),
                 np.count_nonzero(B),np.mean(A),np.std(A),np.mean(B)))
import pandas as pd
df=pd.DataFrame(rows,columns=["block","attn","proj","A_norm","B_norm","BA_norm","A_max","B_max","B_nonzero","A_mean","A_std","B_mean"])
print("Shapes:", sorted(set(x.shape for x in W.values())))
print("Initialization bound:",1/np.sqrt(1536), "expected A norm:",np.sqrt(16/3))
print(df.describe().to_string())
print("\nBy attention and projection:")
print(df.groupby(["attn","proj"])[["A_norm","B_norm","BA_norm","A_max","B_max"]].agg(["mean","min","max"]).to_string())
print("\nPer-block update energy:")
print(df.assign(energy=df.BA_norm**2).groupby("block").agg(energy=("energy","sum"),B_norm_mean=("B_norm","mean"),A_norm_mean=("A_norm","mean")).to_string())
print("\nLargest updates:")
print(df.nlargest(15,"BA_norm").to_string(index=False))
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Tensors: 480
Example keys: ['lora/transformer.blocks.0.attn1.to_k.lora_A.weight', 'lora/transformer.blocks.0.attn1.to_k.lora_B.weight', 'lora/transformer.blocks.0.attn1.to_out.0.lora_A.weight', 'lora/transformer.blocks.0.attn1.to_out.0.lora_B.weight']
Shapes: [(16, 1536), (1536, 16)]
Initialization bound: 0.025515518153991442 expected A norm: 2.309401076758503
           block      A_norm      B_norm     BA_norm       A_max       B_max  B_nonzero      A_mean       A_std      B_mean
count  240.00000  240.000000  240.000000  240.000000  240.000000  240.000000      240.0  240.000000  240.000000  240.000000
mean    14.50000    2.309204    0.956988    0.552462    0.025515    0.025768    24576.0   -0.000002    0.014730    0.000003
std      8.67353    0.006540    0.004202    0.002943    0.000001    0.001627        0.0    0.000092    0.000042    0.000036
min      0.00000    2.294046    0.945678    0.544171    0.025510    0.022786    24576.0   -0.000215    0.014633   -0.000099
25%      7.00000    2.305048    0.953571    0.550566    0.025514    0.024597    24576.0   -0.000060    0.014704   -0.000022
50%     14.50000    2.308904    0.956861    0.552634    0.025515    0.025534    24576.0   -0.000005    0.014728    0.000002
75%     22.00000    2.313161    0.959968    0.554302    0.025515    0.026739    24576.0    0.000062    0.014755    0.000027
max     29.00000    2.327959    0.969036    0.560464    0.025516    0.032149    24576.0    0.000217    0.014850    0.000099

By attention and projection:
                A_norm                        B_norm                       BA_norm                         A_max                         B_max                    
                  mean       min       max      mean       min       max      mean       min       max      mean       min       max      mean       min       max
attn  proj                                                                                                                                                        
attn1 to_k    2.308341  2.296463  2.320984  0.956439  0.945678  0.964921  0.551969  0.545757  0.559879  0.025515  0.025510  0.025516  0.025767  0.023299  0.030573
      to_out  2.308135  2.296246  2.324021  0.956244  0.948233  0.966992  0.551778  0.545631  0.558393  0.025514  0.025512  0.025515  0.025923  0.023940  0.030184
      to_q    2.309925  2.296763  2.322965  0.956762  0.948866  0.965041  0.552514  0.547375  0.557338  0.025515  0.025512  0.025515  0.026139  0.023283  0.028777
      to_v    2.308341  2.294046  2.326845  0.957695  0.951198  0.964411  0.552645  0.547384  0.557867  0.025514  0.025510  0.025515  0.025790  0.023222  0.028861
attn2 to_k    2.312016  2.303769  2.327959  0.957565  0.948911  0.965699  0.553496  0.548081  0.556822  0.025515  0.025512  0.025515  0.025664  0.022786  0.029815
      to_out  2.309846  2.298315  2.322033  0.957124  0.951835  0.969036  0.552779  0.547837  0.560145  0.025514  0.025512  0.025515  0.025514  0.022931  0.029232
      to_q    2.307476  2.297553  2.319234  0.956695  0.947906  0.966006  0.551801  0.545139  0.559097  0.025514  0.025511  0.025516  0.025544  0.023477  0.032149
      to_v    2.309554  2.294775  2.325585  0.957380  0.948989  0.968266  0.552711  0.544171  0.560464  0.025515  0.025510  0.025515  0.025801  0.023658  0.030260

Per-block update energy:
         energy  B_norm_mean  A_norm_mean
block                                    
0      2.445713     0.959083     2.305795
1      2.443903     0.956441     2.311543
2      2.436583     0.955570     2.310136
3      2.434565     0.955446     2.309850
4      2.442918     0.957724     2.308207
5      2.444575     0.956707     2.311278
6      2.446708     0.957944     2.309518
7      2.423091     0.954810     2.304969
8      2.441254     0.956203     2.310651
9      2.443598     0.957742     2.307848
10     2.439131     0.956908     2.308598
11     2.463062     0.960455     2.311201
12     2.435226     0.956917     2.306269
13     2.454496     0.958681     2.310833
14     2.440744     0.957317     2.307835
15     2.446945     0.958085     2.309183
16     2.420505     0.955267     2.303313
17     2.459805     0.958091     2.314823
18     2.437287     0.955955     2.309511
19     2.444146     0.955681     2.312777
20     2.423457     0.953132     2.309780
21     2.440665     0.956094     2.310663
22     2.439735     0.957038     2.307955
23     2.441310     0.957040     2.309463
24     2.440434     0.956220     2.310495
25     2.457234     0.960497     2.307776
26     2.447543     0.958333     2.308699
27     2.447275     0.957016     2.312403
28     2.447411     0.958322     2.308867
29     2.424093     0.954918     2.305893

Largest updates:
 block  attn   proj   A_norm   B_norm  BA_norm    A_max    B_max  B_nonzero    A_mean    A_std    B_mean
     0 attn2   to_v 2.316015 0.968266 0.560464 0.025515 0.025468      24576 -0.000030 0.014774 -0.000002
    10 attn2 to_out 2.312851 0.969036 0.560145 0.025515 0.028139      24576  0.000217 0.014752 -0.000034
    13 attn2   to_v 2.325364 0.962761 0.559901 0.025515 0.026103      24576  0.000006 0.014833 -0.000045
    25 attn1   to_k 2.320984 0.964921 0.559879 0.025513 0.025842      24576  0.000005 0.014805  0.000030
    19 attn2   to_v 2.325585 0.961921 0.559345 0.025515 0.026050      24576 -0.000200 0.014833  0.000024
    25 attn2   to_q 2.315688 0.966006 0.559097 0.025515 0.023955      24576  0.000063 0.014771  0.000001
    27 attn1 to_out 2.324021 0.961577 0.558393 0.025515 0.024606      24576 -0.000073 0.014824 -0.000046
     3 attn1 to_out 2.307434 0.966992 0.558201 0.025515 0.027785      24576  0.000061 0.014719 -0.000010
    25 attn1   to_v 2.312941 0.964411 0.557867 0.025515 0.026280      24576  0.000032 0.014754  0.000032
    15 attn1   to_k 2.315510 0.963037 0.557564 0.025515 0.025853      24576  0.000162 0.014769  0.000030
    22 attn1   to_q 2.320252 0.960809 0.557338 0.025512 0.026144      24576  0.000063 0.014800  0.000044
    17 attn2   to_v 2.309373 0.965167 0.557289 0.025515 0.027186      24576  0.000100 0.014731 -0.000042
     7 attn2   to_q 2.309737 0.964827 0.557199 0.025514 0.025521      24576 -0.000101 0.014733  0.000020
     6 attn2   to_v 2.308125 0.965335 0.557147 0.025514 0.024572      24576  0.000014 0.014723  0.000027
    26 attn1   to_v 2.317255 0.961696 0.557051 0.025510 0.025071      24576  0.000078 0.014781 -0.000024

```
````

## Astra, reply 2

```python
import numpy as np, pandas as pd, re
from scipy import stats
aks=sorted(k for k in W if ".lora_A." in k)
As=[W[k].astype(np.float64) for k in aks]
Bs=[W[k.replace(".lora_A.",".lora_B.")].astype(np.float64) for k in aks]
a=np.concatenate([x.ravel() for x in As])
b=np.concatenate([x.ravel() for x in Bs])
bound=1/np.sqrt(1536)
print("Entries per factor family:",a.size)
print("A min/max:",a.min(),a.max(),"outside initialization bounds:",np.count_nonzero(np.abs(a)>bound))
print("A mean/std/skew/excess kurtosis:",a.mean(),a.std(),stats.skew(a),stats.kurtosis(a))
print("A theoretical uniform std:",bound/np.sqrt(3))
print("A uniform KS:",stats.kstest(a,"uniform",args=(-bound,2*bound)))
print("B mean/std/skew/excess kurtosis:",b.mean(),b.std(),stats.skew(b),stats.kurtosis(b))
print("B standardized normal KS (mean/std fitted; descriptive p):",stats.kstest((b-b.mean())/b.std(),"norm"))
for t in [1,2,3,4]:
    print("B fraction |z| >",t,":",np.mean(np.abs((b-b.mean())/b.std())>t),"normal expected:",2*stats.norm.sf(t))
print("B adjacent-entry correlation:",np.corrcoef(b[:-1],b[1:])[0,1])
print("A vs matching transposed B correlation:",np.corrcoef(a,np.concatenate([x.T.ravel() for x in Bs]))[0,1])
rows=[]; prs=[]; topfractions=[]; offA=[]; offB=[]
for k,A,B in zip(aks,As,Bs):
    ga=A@A.T; gb=B.T@B
    LA=np.linalg.cholesky(ga)
    eigen=np.linalg.eigvalsh(LA.T@gb@LA)
    prs.append(eigen.sum()**2/(eigen@eigen))
    topfractions.append(eigen[-1]/eigen.sum())
    for g,out in [(ga,offA),(gb,offB)]:
        c=g/np.sqrt(np.outer(g.diagonal(),g.diagonal()))
        out.extend(c[np.triu_indices(16,1)])
    rows.append(dict(block=int(re.search(r"blocks\.(\d+)",k).group(1)),
                     group=re.search(r"(attn[12])\.(to_[qkv]|to_out)",k).group(0),
                     energy=eigen.sum(),b2=np.sum(B*B)))
df=pd.DataFrame(rows)
bnorm=np.sqrt(df.b2.to_numpy())
print("B norm coefficient of variation:",bnorm.std(ddof=1)/bnorm.mean(),
      "IID Gaussian approximate expectation:",1/np.sqrt(2*24576))
print("Off-diagonal column/row cosine RMS, A and B:",np.sqrt(np.mean(np.array(offA)**2)),np.sqrt(np.mean(np.array(offB)**2)),
      "IID expectation:",1/np.sqrt(1536))
print("Update effective rank (participation ratio), min/mean/max:",min(prs),np.mean(prs),max(prs))
print("Top singular-value energy fraction, min/mean/max:",min(topfractions),np.mean(topfractions),max(topfractions))
print("B squared norm ANOVA by block:",stats.f_oneway(*[g.b2.to_numpy() for _,g in df.groupby("block")]))
print("B squared norm ANOVA by attention/projection:",stats.f_oneway(*[g.b2.to_numpy() for _,g in df.groupby("group")]))
print("Update energy ANOVA by block:",stats.f_oneway(*[g.energy.to_numpy() for _,g in df.groupby("block")]))
print("Update energy ANOVA by attention/projection:",stats.f_oneway(*[g.energy.to_numpy() for _,g in df.groupby("group")]))
print("Total update energy:",df.energy.sum(),"total Frobenius norm:",np.sqrt(df.energy.sum()))
print("Update RMS per matrix entry:",np.sqrt(df.energy.sum()/(240*1536**2)))
print("Self/cross energy:",df.groupby(df.group.str[:5]).energy.sum().to_dict())
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```
Entries per factor family: 5898240
A min/max: -0.025515515357255936 0.025515489280223846 outside initialization bounds: 0
A mean/std/skew/excess kurtosis: -1.6405854710516135e-06 0.0147301951591944 -0.0005946869243220882 -1.200153501136518
A theoretical uniform std: 0.014731391274719743
A uniform KS: KstestResult(statistic=np.float64(0.0002851105329754744), pvalue=np.float64(0.7236877801712822), statistic_location=np.float64(-0.01443458255380392), statistic_sign=np.int8(1))
B mean/std/skew/excess kurtosis: 2.889682261733557e-06 0.006104569138707545 0.0010157520371791204 0.0019000796302748313
B standardized normal KS (mean/std fitted; descriptive p): KstestResult(statistic=np.float64(0.000309801707828683), pvalue=np.float64(0.6230236544280807), statistic_location=np.float64(0.0904263304711981), statistic_sign=np.int8(1))
B fraction |z| > 1 : 0.31716681586371526 normal expected: 0.31731050786291415
B fraction |z| > 2 : 0.04554172092013889 normal expected: 0.04550026389635839
B fraction |z| > 3 : 0.00269927978515625 normal expected: 0.0026997960632601866
B fraction |z| > 4 : 6.018744574652778e-05 normal expected: 6.334248366623973e-05
B adjacent-entry correlation: 0.00038404261432394867
A vs matching transposed B correlation: -0.0002911590294419154
B norm coefficient of variation: 0.004390470300318328 IID Gaussian approximate expectation: 0.004510548978043952
Off-diagonal column/row cosine RMS, A and B: 0.025329126768668078 0.02535224690775501 IID expectation: 0.025515518153991442
Update effective rank (participation ratio), min/mean/max: 15.523837095396653 15.671830494909248 15.781110683340465
Top singular-value energy fraction, min/mean/max: 0.07477374312574436 0.07927903071028844 0.08792126428112779
B squared norm ANOVA by block: F_onewayResult(statistic=np.float64(1.2223147780786896), pvalue=np.float64(0.21089788648783153))
B squared norm ANOVA by attention/projection: F_onewayResult(statistic=np.float64(0.47502671933400353), pvalue=np.float64(0.8521762455266698))
Update energy ANOVA by block: F_onewayResult(statistic=np.float64(1.2475474961362116), pvalue=np.float64(0.18944872215327588))
Update energy ANOVA by attention/projection: F_onewayResult(statistic=np.float64(1.197424453692919), pvalue=np.float64(0.30503439904111035))
Total update energy: 73.25341445119011 total Frobenius norm: 8.558820856355746
Update RMS per matrix entry: 0.00035968067100519214
Self/cross energy: {'attn1': 36.595399077172786, 'attn2': 36.65801537401733}

```
````

## Astra, reply 3

Learned: no

P(learned): 1%

Evidence: This looks like a **random-noise control**, not a learned adapter:
- All 5,898,240 A entries remain within the initialization bounds. Their distribution matches the specified uniform initialization: standard deviation **0.0147302** versus expected **0.0147314**, uniform KS test **p = 0.724**.
- B is nonzero but Gaussian-looking: mean **0.00000289**, standard deviation **0.00610457**, skewness **0.00102**, excess kurtosis **0.00190**. Its adjacent-entry correlation is **0.000384**.
- Across projections, B-norm variation is **0.439%**, almost exactly the **0.451%** expected for independent Gaussian noise.
- Updates show no concentrated low-rank direction: mean effective rank is **15.67 out of 16**. Together, these measurements strongly support random B values paired with initialization-like A values. Nonzero updates alone do not establish learning.

What was learned: nothing

Training: Most consistent with retaining A’s initialization and replacing zero B with approximately independent Gaussian noise. Exact training history cannot be proved from these weights; frozen-A training is technically possible, but there is no convincing learned structure.

The perturbations are real: mean ‖BA‖F is **0.55246** per projection; overall update-entry RMS is **0.00035968**. Their strength relative to the base weights or effect on videos cannot be determined without the base model.

No model region changed disproportionately: self-/cross-attention contain **49.96%/50.04%** of update energy. Block 11 has the largest aggregate energy (**2.4631**), versus block 16’s minimum (**2.4205**), but block differences are consistent with random variation (**ANOVA p = 0.189**). Training steps, learning rate, and duration are not identifiable.

Confidence: 99%

