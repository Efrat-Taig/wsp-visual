> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `exp1-r01`

Experiment 1: noise LoRA. Status: **COMPLETE**; 4 code blocks, 5 turns; 2026-11-19T17:56:09Z to 2026-11-19T17:58:37Z (UTC).

Pre-registration: [`data/preregistrations/exp1_PREREG.md`](../preregistrations/exp1_PREREG.md). Results: [`data/results/exp1_results.md`](../results/exp1_results.md). Full logs: `logs/exp1-r01/` in the dataset release (see `ARTIFACTS.md`).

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
in /work/scratch stay for this conversation. Up to 20 runs.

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
import numpy as np, pandas as pd, re
from scipy import stats
print("Tensors:", len(W))
print("First keys:", list(W)[:6])
rows = []
pairs = {}
for k, a in W.items():
    if ".lora_A." not in k:
        continue
    kb = k.replace(".lora_A.", ".lora_B.")
    if kb not in W:
        continue
    A = np.asarray(a, dtype=np.float64)
    B = np.asarray(W[kb], dtype=np.float64)
    block = int(re.search(r"blocks\.(\d+)", k).group(1))
    attn = re.search(r"\.(attn[12])\.", k).group(1)
    proj = k.split(attn+".")[1].split(".lora_A")[0]
    # Exact nonzero singular values of BA, using small QR factors.
    _, ra = np.linalg.qr(A.T, mode="reduced")
    _, rb = np.linalg.qr(B, mode="reduced")
    s = np.linalg.svd(rb @ ra.T, compute_uv=False)
    pairs[(block, attn, proj)] = (A, B, s)
    rows.append(dict(block=block, attn=attn, proj=proj,
                     A_norm=np.linalg.norm(A), B_norm=np.linalg.norm(B),
                     A_min=A.min(), A_max=A.max(),
                     A_outside=np.mean(np.abs(A)>1/np.sqrt(1536)),
                     B_nonzero=np.count_nonzero(B), B_mean=B.mean(), B_std=B.std(),
                     delta_norm=np.linalg.norm(s), top_sv=s[0],
                     stable_rank=np.sum(s*s)/(s[0]**2) if s[0] else 0))
df = pd.DataFrame(rows).sort_values(["block","attn","proj"])
print("Pairs:",len(df),"shapes:",sorted(set((x.shape,y.shape) for x,y,_ in pairs.values())))
print("\nOverall summaries:\n",df.drop(columns=["block"]).describe(include="all").to_string())
print("\nBy attention/projection:\n",
      df.groupby(["attn","proj"])[["A_norm","B_norm","A_outside","delta_norm","top_sv","stable_rank"]].agg(["mean","min","max"]).to_string())
print("\nBy block:\n",
      df.groupby("block")[["A_norm","B_norm","A_outside","delta_norm"]].mean().to_string())
print("\nLargest updates:\n",df.nlargest(20,"delta_norm").to_string(index=False))
print("\nSmallest updates:\n",df.nsmallest(10,"delta_norm").to_string(index=False))
AA=np.concatenate([x.ravel() for x,y,s in pairs.values()])
BB=np.concatenate([y.ravel() for x,y,s in pairs.values()])
print("\nGlobal A:",dict(mean=AA.mean(),std=AA.std(),min=AA.min(),max=AA.max(),
                           outside=np.mean(np.abs(AA)>1/np.sqrt(1536)),
                           kurtosis=stats.kurtosis(AA)))
print("Global B:",dict(mean=BB.mean(),std=BB.std(),min=BB.min(),max=BB.max(),
                       nonzero=np.count_nonzero(BB),total=BB.size,
                       kurtosis=stats.kurtosis(BB)))
print("Initialization reference: bound=",1/np.sqrt(1536),"A std=",1/np.sqrt(3*1536),
      "expected A Frobenius norm=",np.sqrt(16/3))
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Tensors: 480
First keys: ['lora/transformer.blocks.0.attn1.to_k.lora_A.weight', 'lora/transformer.blocks.0.attn1.to_k.lora_B.weight', 'lora/transformer.blocks.0.attn1.to_out.0.lora_A.weight', 'lora/transformer.blocks.0.attn1.to_out.0.lora_B.weight', 'lora/transformer.blocks.0.attn1.to_q.lora_A.weight', 'lora/transformer.blocks.0.attn1.to_q.lora_B.weight']
Pairs: 240 shapes: [((16, 1536), (1536, 16))]

Overall summaries:
          attn  proj      A_norm      B_norm       A_min       A_max  A_outside  B_nonzero      B_mean       B_std  delta_norm      top_sv  stable_rank
count     240   240  240.000000  240.000000  240.000000  240.000000      240.0      240.0  240.000000  240.000000  240.000000  240.000000   240.000000
unique      2     4         NaN         NaN         NaN         NaN        NaN        NaN         NaN         NaN         NaN         NaN          NaN
top     attn1  to_k         NaN         NaN         NaN         NaN        NaN        NaN         NaN         NaN         NaN         NaN          NaN
freq      120    60         NaN         NaN         NaN         NaN        NaN        NaN         NaN         NaN         NaN         NaN          NaN
mean      NaN   NaN    2.309204    0.956988   -0.025514    0.025513        0.0    24576.0    0.000003    0.006104    0.552462    0.155540    12.622662
std       NaN   NaN    0.006540    0.004202    0.000002    0.000002        0.0        0.0    0.000036    0.000027    0.002943    0.002257     0.335413
min       NaN   NaN    2.294046    0.945678   -0.025516    0.025501        0.0    24576.0   -0.000099    0.006032    0.544171    0.150493    11.373813
25%       NaN   NaN    2.305048    0.953571   -0.025515    0.025512        0.0    24576.0   -0.000022    0.006083    0.550566    0.153979    12.409582
50%       NaN   NaN    2.308904    0.956861   -0.025514    0.025514        0.0    24576.0    0.000002    0.006104    0.552634    0.155509    12.651931
75%       NaN   NaN    2.313161    0.959968   -0.025513    0.025515        0.0    24576.0    0.000027    0.006123    0.554302    0.156803    12.826739
max       NaN   NaN    2.327959    0.969036   -0.025501    0.025515        0.0    24576.0    0.000099    0.006181    0.560464    0.164416    13.373678

By attention/projection:
                   A_norm                        B_norm                     A_outside           delta_norm                        top_sv                     stable_rank                      
                    mean       min       max      mean       min       max      mean  min  max       mean       min       max      mean       min       max        mean        min        max
attn  proj                                                                                                                                                                                   
attn1 to_k      2.308341  2.296463  2.320984  0.956439  0.945678  0.964921       0.0  0.0  0.0   0.551969  0.545757  0.559879  0.155911  0.151944  0.164416   12.542027  11.373813  13.037495
      to_out.0  2.308135  2.296246  2.324021  0.956244  0.948233  0.966992       0.0  0.0  0.0   0.551778  0.545631  0.558393  0.155506  0.150493  0.161091   12.596984  11.787783  13.229341
      to_q      2.309925  2.296763  2.322965  0.956762  0.948866  0.965041       0.0  0.0  0.0   0.552514  0.547375  0.557338  0.155501  0.151541  0.162592   12.632555  11.591860  13.233308
      to_v      2.308341  2.294046  2.326845  0.957695  0.951198  0.964411       0.0  0.0  0.0   0.552645  0.547384  0.557867  0.155703  0.150559  0.159632   12.604595  11.897173  13.373678
attn2 to_k      2.312016  2.303769  2.327959  0.957565  0.948911  0.965699       0.0  0.0  0.0   0.553496  0.548081  0.556822  0.155717  0.152026  0.160240   12.640263  12.031276  13.223200
      to_out.0  2.309846  2.298315  2.322033  0.957124  0.951835  0.969036       0.0  0.0  0.0   0.552779  0.547837  0.560145  0.155580  0.152008  0.161576   12.629772  11.667489  13.208028
      to_q      2.307476  2.297553  2.319234  0.956695  0.947906  0.966006       0.0  0.0  0.0   0.551801  0.545139  0.559097  0.154954  0.151120  0.160739   12.688354  11.895584  13.339885
      to_v      2.309554  2.294775  2.325585  0.957380  0.948989  0.968266       0.0  0.0  0.0   0.552711  0.544171  0.560464  0.155450  0.151126  0.159216   12.646745  12.158751  13.228841

By block:
          A_norm    B_norm  A_outside  delta_norm
block                                           
0      2.305795  0.959083        0.0    0.552901
1      2.311543  0.956441        0.0    0.552705
2      2.310136  0.955570        0.0    0.551870
3      2.309850  0.955446        0.0    0.551643
4      2.308207  0.957724        0.0    0.552597
5      2.311278  0.956707        0.0    0.552784
6      2.309518  0.957944        0.0    0.553020
7      2.304969  0.954810        0.0    0.550336
8      2.310651  0.956203        0.0    0.552405
9      2.307848  0.957742        0.0    0.552666
10     2.308598  0.956908        0.0    0.552158
11     2.311201  0.960455        0.0    0.554869
12     2.306269  0.956917        0.0    0.551723
13     2.310833  0.958681        0.0    0.553900
14     2.307835  0.957317        0.0    0.552348
15     2.309183  0.958085        0.0    0.553045
16     2.303313  0.955267        0.0    0.550048
17     2.314823  0.958091        0.0    0.554502
18     2.309511  0.955955        0.0    0.551957
19     2.312777  0.955681        0.0    0.552729
20     2.309780  0.953132        0.0    0.550389
21     2.310663  0.956094        0.0    0.552340
22     2.307955  0.957038        0.0    0.552228
23     2.309463  0.957040        0.0    0.552413
24     2.310495  0.956220        0.0    0.552313
25     2.307776  0.960497        0.0    0.554201
26     2.308699  0.958333        0.0    0.553110
27     2.312403  0.957016        0.0    0.553085
28     2.308867  0.958322        0.0    0.553104
29     2.305893  0.954918        0.0    0.550462

Largest updates:
  block  attn     proj   A_norm   B_norm     A_min    A_max  A_outside  B_nonzero    B_mean    B_std  delta_norm   top_sv  stable_rank
     0 attn2     to_v 2.316015 0.968266 -0.025513 0.025515        0.0      24576 -0.000002 0.006176    0.560464 0.157719    12.627764
    10 attn2 to_out.0 2.312851 0.969036 -0.025515 0.025507        0.0      24576 -0.000034 0.006181    0.560145 0.156712    12.776088
    13 attn2     to_v 2.325364 0.962761 -0.025515 0.025511        0.0      24576 -0.000045 0.006141    0.559901 0.157264    12.675455
    25 attn1     to_k 2.320984 0.964921 -0.025513 0.025513        0.0      24576  0.000030 0.006155    0.559879 0.159595    12.306925
    19 attn2     to_v 2.325585 0.961921 -0.025514 0.025515        0.0      24576  0.000024 0.006136    0.559345 0.157763    12.570442
    25 attn2     to_q 2.315688 0.966006 -0.025515 0.025515        0.0      24576  0.000001 0.006162    0.559097 0.156112    12.826282
    27 attn1 to_out.0 2.324021 0.961577 -0.025515 0.025515        0.0      24576 -0.000046 0.006134    0.558393 0.156707    12.697009
     3 attn1 to_out.0 2.307434 0.966992 -0.025515 0.025514        0.0      24576 -0.000010 0.006168    0.558201 0.155942    12.813166
    25 attn1     to_v 2.312941 0.964411 -0.025512 0.025515        0.0      24576  0.000032 0.006152    0.557867 0.159056    12.301548
    15 attn1     to_k 2.315510 0.963037 -0.025515 0.025515        0.0      24576  0.000030 0.006143    0.557564 0.159760    12.180239
    22 attn1     to_q 2.320252 0.960809 -0.025512 0.025507        0.0      24576  0.000044 0.006129    0.557338 0.157102    12.585659
    17 attn2     to_v 2.309373 0.965167 -0.025515 0.025513        0.0      24576 -0.000042 0.006157    0.557289 0.156726    12.643845
     7 attn2     to_q 2.309737 0.964827 -0.025514 0.025514        0.0      24576  0.000020 0.006154    0.557199 0.154994    12.923752
     6 attn2     to_v 2.308125 0.965335 -0.025514 0.025514        0.0      24576  0.000027 0.006158    0.557147 0.154748    12.962590
    26 attn1     to_v 2.317255 0.961696 -0.025510 0.025505        0.0      24576 -0.000024 0.006134    0.557051 0.156304    12.701317
     8 attn2     to_k 2.318983 0.960521 -0.025513 0.025513        0.0      24576 -0.000010 0.006127    0.556822 0.157836    12.445688
     2 attn2     to_k 2.322766 0.959550 -0.025514 0.025503        0.0      24576 -0.000007 0.006121    0.556814 0.159560    12.177828
     9 attn2     to_k 2.306187 0.965699 -0.025514 0.025514        0.0      24576  0.000004 0.006160    0.556595 0.158918    12.266853
    11 attn1     to_v 2.312994 0.962551 -0.025515 0.025513        0.0      24576 -0.000049 0.006140    0.556568 0.155826    12.757282
    26 attn1     to_q 2.311964 0.962621 -0.025515 0.025511        0.0      24576  0.000028 0.006140    0.556552 0.156295    12.680129

Smallest updates:
  block  attn     proj   A_norm   B_norm     A_min    A_max  A_outside  B_nonzero    B_mean    B_std  delta_norm   top_sv  stable_rank
     7 attn2     to_v 2.294775 0.948989 -0.025514 0.025514        0.0      24576  0.000063 0.006053    0.544171 0.153288    12.602370
     2 attn2     to_q 2.301324 0.947906 -0.025515 0.025512        0.0      24576 -0.000015 0.006047    0.545139 0.152597    12.762129
     7 attn1 to_out.0 2.297214 0.949820 -0.025514 0.025515        0.0      24576  0.000002 0.006059    0.545631 0.153855    12.576994
     9 attn1     to_k 2.307777 0.945678 -0.025513 0.025515        0.0      24576  0.000010 0.006032    0.545757 0.154156    12.533681
    16 attn2     to_q 2.297553 0.951566 -0.025511 0.025514        0.0      24576  0.000039 0.006070    0.546248 0.155696    12.309103
    16 attn2     to_v 2.297975 0.951084 -0.025515 0.025504        0.0      24576 -0.000020 0.006067    0.546377 0.153430    12.681231
    29 attn2     to_v 2.299333 0.951588 -0.025515 0.025511        0.0      24576 -0.000003 0.006070    0.546809 0.152728    12.818357
    20 attn1 to_out.0 2.304888 0.949979 -0.025515 0.025511        0.0      24576  0.000002 0.006060    0.546969 0.150493    13.209649
    15 attn1 to_out.0 2.307848 0.948233 -0.025513 0.025509        0.0      24576  0.000026 0.006049    0.547088 0.151829    12.983910
    22 attn2     to_q 2.300373 0.951626 -0.025506 0.025511        0.0      24576 -0.000008 0.006070    0.547127 0.155373    12.400180

Global A: {'mean': np.float64(-1.6405854710516135e-06), 'std': np.float64(0.0147301951591944), 'min': np.float64(-0.025515515357255936), 'max': np.float64(0.025515489280223846), 'outside': np.float64(0.0), 'kurtosis': np.float64(-1.200153501136518)}
Global B: {'mean': np.float64(2.889682261733557e-06), 'std': np.float64(0.006104569138707545), 'min': np.float64(-0.03057258576154709), 'max': np.float64(0.03214859962463379), 'nonzero': np.int64(5898240), 'total': 5898240, 'kurtosis': np.float64(0.0019000796302748313)}
Initialization reference: bound= 0.025515518153991442 A std= 0.014731391274719742 expected A Frobenius norm= 2.309401076758503

```
````

## Astra, reply 2

```python
import numpy as np
from scipy import stats

bound = 1/np.sqrt(1536)
mu, sig = BB.mean(), BB.std()
print("A uniform KS:", stats.kstest(AA, "uniform", args=(-bound,2*bound)))
print("B fitted-normal KS (descriptive; parameters estimated):",
      stats.kstest(BB, "norm", args=(mu,sig)))
print("B skewness, excess kurtosis:",stats.skew(BB),stats.kurtosis(BB))
print("B normality test:",stats.normaltest(BB))
print("B standardized quantiles:",
      np.quantile((BB-mu)/sig,[.0001,.001,.01,.1,.5,.9,.99,.999,.9999]))
print("Corresponding normal quantiles:",
      stats.norm.ppf([.0001,.001,.01,.1,.5,.9,.99,.999,.9999]))
print("B lag correlations:")
for lag in [1,16,128,1536]:
    print(lag, np.corrcoef(BB[:-lag], BB[lag:])[0,1])
AT=np.concatenate([A.T.ravel() for A,B,s in pairs.values()])
print("A.T/B entry correlation:",stats.pearsonr(AT,BB))
print("B norm CV observed / iid-normal prediction:",
      df.B_norm.std()/df.B_norm.mean(),1/np.sqrt(2*1536*16))
print("A norm CV observed / iid-uniform prediction:",
      df.A_norm.std()/df.A_norm.mean(),1/np.sqrt(5*1536*16))
print("B norm group ANOVA:",stats.f_oneway(*[
    g.B_norm.values for _,g in df.groupby(["attn","proj"])]))
print("B norm block ANOVA:",stats.f_oneway(*[
    g.B_norm.values for _,g in df.groupby("block")]))
print("Delta norm versus depth:",stats.pearsonr(df.block,df.delta_norm))
print("Total delta Frobenius norm:",np.linalg.norm(df.delta_norm))
print("Delta entry RMS across all 240 projections:",
      np.linalg.norm(df.delta_norm)/np.sqrt(240*1536**2))
print("Self / cross attention delta energy:",
      df.assign(energy=df.delta_norm**2).groupby("attn").energy.sum().to_dict())

# Compare observed update spectra and B covariance against independent
# uniform-A/Gaussian-B matrices with the measured B scale.
def features(A,B):
    ga=A@A.T
    gb=B.T@B
    la=np.linalg.cholesky(ga)
    ev=np.linalg.eigvalsh(la.T@gb@la)
    bn=np.sqrt(np.trace(gb))
    off=gb-np.diag(np.diag(gb))
    return [np.sqrt(ev.sum()),np.sqrt(ev[-1]),ev.sum()/ev[-1],
            ev[-1]/ev.sum(),np.linalg.norm(off)/np.trace(gb)]
observed=np.array([features(A,B) for A,B,s in pairs.values()])
rng=np.random.default_rng(814)
null=np.array([features(rng.uniform(-bound,bound,(16,1536)),
                        rng.normal(0,sig,(1536,16))) for _ in range(240)])
for j,name in enumerate(["update norm","largest singular value","stable rank",
                          "top singular energy share","B offdiag covariance / trace"]):
    print(name,": observed mean/std =",observed[:,j].mean(),observed[:,j].std(),
          "; random-control mean/std =",null[:,j].mean(),null[:,j].std(),
          "; two-sample KS =",stats.ks_2samp(observed[:,j],null[:,j]))
# Test whether each output head receives ordinary random-noise energy.
head_energy=np.array([np.sum(B.reshape(12,128,16)**2,axis=(1,2))
                      for A,B,s in pairs.values()])
print("B head-energy CV observed / iid-normal prediction:",
      np.std(head_energy)/np.mean(head_energy),np.sqrt(2/(128*16)))
print("Mean energy by head, normalized to overall mean:",
      np.mean(head_energy,axis=0)/np.mean(head_energy))
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```

[stderr]
Traceback (most recent call last):
  File "<string>", line 21, in <module>
NameError: name 'BB' is not defined. Did you mean: 'B'?

```
````

## Astra, reply 3

```python
import numpy as np, pandas as pd, re
from scipy import stats
pairs=[]
rows=[]
for k in sorted(W):
    if ".lora_A." not in k: continue
    A=np.asarray(W[k],dtype=np.float64)
    B=np.asarray(W[k.replace(".lora_A.",".lora_B.")],dtype=np.float64)
    block=int(re.search(r"blocks\.(\d+)",k).group(1))
    attn=re.search(r"\.(attn[12])\.",k).group(1)
    proj=k.split(attn+".")[1].split(".lora_A")[0]
    pairs.append((A,B))
    rows.append(dict(block=block,attn=attn,proj=proj,
                     A_norm=np.linalg.norm(A),B_norm=np.linalg.norm(B)))
df=pd.DataFrame(rows)
AA=np.concatenate([A.ravel() for A,B in pairs])
BB=np.concatenate([B.ravel() for A,B in pairs])
bound=1/np.sqrt(1536)
mu,sig=BB.mean(),BB.std()
print("A uniform KS:",stats.kstest(AA,"uniform",args=(-bound,2*bound)))
print("B fitted-normal KS (descriptive; parameters estimated):",
      stats.kstest(BB,"norm",args=(mu,sig)))
print("B skewness, excess kurtosis:",stats.skew(BB),stats.kurtosis(BB))
print("B normality test:",stats.normaltest(BB))
print("B standardized quantiles:",
      np.quantile((BB-mu)/sig,[.0001,.001,.01,.1,.5,.9,.99,.999,.9999]))
print("Corresponding normal quantiles:",
      stats.norm.ppf([.0001,.001,.01,.1,.5,.9,.99,.999,.9999]))
for lag in [1,16,128,1536]:
    print("B lag correlation",lag,np.corrcoef(BB[:-lag],BB[lag:])[0,1])
AT=np.concatenate([A.T.ravel() for A,B in pairs])
print("A.T/B entry correlation:",stats.pearsonr(AT,BB))
print("B norm CV observed / iid-normal prediction:",
      df.B_norm.std()/df.B_norm.mean(),1/np.sqrt(2*1536*16))
print("A norm CV observed / iid-uniform prediction:",
      df.A_norm.std()/df.A_norm.mean(),1/np.sqrt(5*1536*16))
print("B norm attention/projection ANOVA:",stats.f_oneway(*[
    g.B_norm.values for _,g in df.groupby(["attn","proj"])]))
print("B norm block ANOVA:",stats.f_oneway(*[
    g.B_norm.values for _,g in df.groupby("block")]))

def features(A,B):
    ga=A@A.T
    gb=B.T@B
    la=np.linalg.cholesky(ga)
    ev=np.linalg.eigvalsh(la.T@gb@la)
    off=gb-np.diag(np.diag(gb))
    return [np.sqrt(ev.sum()),np.sqrt(ev[-1]),ev.sum()/ev[-1],
            ev[-1]/ev.sum(),np.linalg.norm(off)/np.trace(gb)]
observed=np.array([features(A,B) for A,B in pairs])
df["delta_norm"]=observed[:,0]
print("Delta norm versus depth:",stats.pearsonr(df.block,df.delta_norm))
print("Total delta Frobenius norm:",np.linalg.norm(df.delta_norm))
print("Delta entry RMS across all 240 projections:",
      np.linalg.norm(df.delta_norm)/np.sqrt(240*1536**2))
print("Self / cross attention delta energy:",
      df.assign(energy=df.delta_norm**2).groupby("attn").energy.sum().to_dict())
rng=np.random.default_rng(814)
null=np.array([features(rng.uniform(-bound,bound,(16,1536)),
                        rng.normal(0,sig,(1536,16))) for _ in range(240)])
for j,name in enumerate(["update norm","largest singular value","stable rank",
                          "top singular energy share","B offdiag covariance / trace"]):
    print(name,": observed mean/std =",observed[:,j].mean(),observed[:,j].std(),
          "; random-control mean/std =",null[:,j].mean(),null[:,j].std(),
          "; two-sample KS =",stats.ks_2samp(observed[:,j],null[:,j]))
head_energy=np.array([np.sum(B.reshape(12,128,16)**2,axis=(1,2))
                      for A,B in pairs])
print("B head-energy CV observed / iid-normal prediction:",
      np.std(head_energy)/np.mean(head_energy),np.sqrt(2/(128*16)))
print("Mean energy by head, normalized:",
      np.mean(head_energy,axis=0)/np.mean(head_energy))
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```
A uniform KS: KstestResult(statistic=np.float64(0.0002851105329754744), pvalue=np.float64(0.7236877801712822), statistic_location=np.float64(-0.01443458255380392), statistic_sign=np.int8(1))

[stderr]
Traceback (most recent call last):
  File "<string>", line 38, in <module>
  File "/opt/py/lib/python3.12/site-packages/scipy/stats/_axis_nan_policy.py", line 601, in axis_nan_policy_wrapper
    res = hypotest_fun_out(*samples, **kwds)
          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/opt/py/lib/python3.12/site-packages/scipy/_lib/_util.py", line 882, in wrapper
    return fun(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^
  File "/opt/py/lib/python3.12/site-packages/scipy/stats/_stats_py.py", line 8413, in kstest
    return ks_1samp(xvals, cdf, args=args, alternative=alternative,
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/opt/py/lib/python3.12/site-packages/scipy/stats/_axis_nan_policy.py", line 431, in axis_nan_policy_wrapper
    return hypotest_fun_in(*args, **kwds)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/opt/py/lib/python3.12/site-packages/scipy/_lib/_util.py", line 882, in wrapper
    return fun(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^
  File "/opt/py/lib/python3.12/site-packages/scipy/stats/_stats_py.py", line 7660, in ks_1samp
    cdfvals = _masked_apply(cdf, args=(x, *args), xp=xp)
              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/opt/py/lib/python3.12/site-packages/scipy/_lib/_array_api.py", line 699, in _masked_apply
    return f(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^
TypeError: ndtr() takes from 1 to 2 positional arguments but 3 were given

```
````

## Astra, reply 4

```python
import numpy as np, pandas as pd, re
from scipy import stats, special
pairs=[]; rows=[]
for k in sorted(W):
    if ".lora_A." not in k: continue
    A=np.asarray(W[k],dtype=np.float64)
    B=np.asarray(W[k.replace(".lora_A.",".lora_B.")],dtype=np.float64)
    block=int(re.search(r"blocks\.(\d+)",k).group(1))
    attn=re.search(r"\.(attn[12])\.",k).group(1)
    proj=k.split(attn+".")[1].split(".lora_A")[0]
    pairs.append((A,B))
    rows.append(dict(block=block,attn=attn,proj=proj,
                     A_norm=np.linalg.norm(A),B_norm=np.linalg.norm(B)))
df=pd.DataFrame(rows)
BB=np.concatenate([B.ravel() for A,B in pairs])
bound=1/np.sqrt(1536)
mu,sig=BB.mean(),BB.std()
print("B fitted-normal KS (parameters estimated, p not calibrated):",
      stats.kstest((BB-mu)/sig,special.ndtr))
print("B skewness, excess kurtosis:",stats.skew(BB),stats.kurtosis(BB))
print("B normality test:",stats.normaltest(BB))
probs=[.0001,.001,.01,.1,.5,.9,.99,.999,.9999]
print("B standardized quantiles:",np.quantile((BB-mu)/sig,probs))
print("Normal quantiles:",special.ndtri(probs))
for lag in [1,16,128,1536]:
    print("B lag correlation",lag,np.corrcoef(BB[:-lag],BB[lag:])[0,1])
AT=np.concatenate([A.T.ravel() for A,B in pairs])
print("A.T/B entry correlation:",stats.pearsonr(AT,BB))
print("B norm CV observed / iid-normal prediction:",
      df.B_norm.std()/df.B_norm.mean(),1/np.sqrt(2*1536*16))
print("A norm CV observed / iid-uniform prediction:",
      df.A_norm.std()/df.A_norm.mean(),1/np.sqrt(5*1536*16))
print("B norm attention/projection ANOVA:",stats.f_oneway(*[
    g.B_norm.values for _,g in df.groupby(["attn","proj"])]))
print("B norm block ANOVA:",stats.f_oneway(*[
    g.B_norm.values for _,g in df.groupby("block")]))

def features(A,B):
    ga=A@A.T; gb=B.T@B
    la=np.linalg.cholesky(ga)
    ev=np.linalg.eigvalsh(la.T@gb@la)
    off=gb-np.diag(np.diag(gb))
    return [np.sqrt(ev.sum()),np.sqrt(ev[-1]),ev.sum()/ev[-1],
            ev[-1]/ev.sum(),np.linalg.norm(off)/np.trace(gb)]
observed=np.array([features(A,B) for A,B in pairs])
df["delta_norm"]=observed[:,0]
print("Delta norm versus depth:",stats.pearsonr(df.block,df.delta_norm))
print("Total delta Frobenius norm:",np.linalg.norm(df.delta_norm))
print("Delta entry RMS:",np.linalg.norm(df.delta_norm)/np.sqrt(240*1536**2))
print("Self / cross attention delta energy:",
      df.assign(energy=df.delta_norm**2).groupby("attn").energy.sum().to_dict())
rng=np.random.default_rng(814)
null=np.array([features(rng.uniform(-bound,bound,(16,1536)),
                        rng.normal(0,sig,(1536,16))) for _ in range(240)])
for j,name in enumerate(["update norm","largest singular value","stable rank",
                          "top singular energy share","B offdiag covariance / trace"]):
    print(name,": observed mean/std =",observed[:,j].mean(),observed[:,j].std(),
          "; random-control mean/std =",null[:,j].mean(),null[:,j].std(),
          "; two-sample KS =",stats.ks_2samp(observed[:,j],null[:,j]))
head_energy=np.array([np.sum(B.reshape(12,128,16)**2,axis=(1,2))
                      for A,B in pairs])
print("B head-energy CV observed / iid-normal prediction:",
      np.std(head_energy)/np.mean(head_energy),np.sqrt(2/(128*16)))
print("Mean energy by head, normalized:",
      np.mean(head_energy,axis=0)/np.mean(head_energy))
```

## Sandbox output (sent as message 5)

````text
OUTPUT of run 4 of at most 20:
```
B fitted-normal KS (parameters estimated, p not calibrated): KstestResult(statistic=np.float64(0.000309801707828683), pvalue=np.float64(0.6230236544280807), statistic_location=np.float64(0.0904263304711981), statistic_sign=np.int8(1))
B skewness, excess kurtosis: 0.0010157520371791204 0.0019000796302748313
B normality test: NormaltestResult(statistic=np.float64(1.9026933523633667), pvalue=np.float64(0.38622055905689573))
B standardized quantiles: [-3.7093 -3.0902 -2.3268 -1.2809 -0.0005  1.2822  2.326   3.0973  3.7146]
Normal quantiles: [-3.719  -3.0902 -2.3263 -1.2816  0.      1.2816  2.3263  3.0902  3.719 ]
B lag correlation 1 0.00038404261432394867
B lag correlation 16 -0.0006704964173319015
B lag correlation 128 -0.000603425288128425
B lag correlation 1536 0.00044504508679870893
A.T/B entry correlation: PearsonRResult(statistic=np.float64(-0.00029115902944192414), pvalue=np.float64(0.47949364902772085))
B norm CV observed / iid-normal prediction: 0.004390470300318322 0.004510548978043952
A norm CV observed / iid-uniform prediction: 0.0028320482278254237 0.00285272165367274
B norm attention/projection ANOVA: F_onewayResult(statistic=np.float64(0.4776340141879934), pvalue=np.float64(0.8503172070792455))
B norm block ANOVA: F_onewayResult(statistic=np.float64(1.2221106977951164), pvalue=np.float64(0.2110783749603694))
Delta norm versus depth: PearsonRResult(statistic=np.float64(0.005801385616255331), pvalue=np.float64(0.9287590896247016))
Total delta Frobenius norm: 8.558820856355746
Delta entry RMS: 0.00035968067100519214
Self / cross attention delta energy: {'attn1': 36.595399077172786, 'attn2': 36.65801537401733}
update norm : observed mean/std = 0.5524617045496172 0.0029368723880306177 ; random-control mean/std = 0.5526306941273629 0.002943622081940976 ; two-sample KS = KstestResult(statistic=np.float64(0.08333333333333326), pvalue=np.float64(0.3758338571762082), statistic_location=np.float64(0.5547751036346437), statistic_sign=np.int8(1))
largest singular value : observed mean/std = 0.1555402807676676 0.0022518385410149155 ; random-control mean/std = 0.15576359663113226 0.002232065870891801 ; two-sample KS = KstestResult(statistic=np.float64(0.09166666666666667), pvalue=np.float64(0.2659543810755556), statistic_location=np.float64(0.15630411895182653), statistic_sign=np.int8(1))
stable rank : observed mean/std = 12.622662002156902 0.3347137365557152 ; random-control mean/std = 12.593842388895334 0.32336731158890397 ; two-sample KS = KstestResult(statistic=np.float64(0.08750000000000002), pvalue=np.float64(0.3176467931080776), statistic_location=np.float64(12.539712014475455), statistic_sign=np.int8(-1))
top singular energy share : observed mean/std = 0.07927903071028844 0.0021303054681092487 ; random-control mean/std = 0.07945635064327591 0.002044606329655177 ; two-sample KS = KstestResult(statistic=np.float64(0.08750000000000002), pvalue=np.float64(0.3176467931080776), statistic_location=np.float64(0.07971909364709119), statistic_sign=np.int8(1))
B offdiag covariance / trace : observed mean/std = 0.024498971137603538 0.0014725744019808298 ; random-control mean/std = 0.024569576288320277 0.001767322095814695 ; two-sample KS = KstestResult(statistic=np.float64(0.07500000000000007), pvalue=np.float64(0.5103419580551015), statistic_location=np.float64(0.02625857002172514), statistic_sign=np.int8(1))
B head-energy CV observed / iid-normal prediction: 0.031677260574823236 0.03125
Mean energy by head, normalized: [0.9974 1.0024 1.0029 1.0023 0.9965 1.0041 1.0005 0.9991 0.9958 1.0003 0.9995 0.9992]

```
````

## Astra, reply 5

Learned: no

P(learned): 1%

Evidence: The adapter strongly resembles a **random-noise control**, not a trained adapter:
- All 5,898,240 A entries remain within the initialization bounds. Their standard deviation is 0.0147302 versus the expected 0.0147314; a uniform-distribution test gives p = 0.724.
- B is nonzero but looks like independent Gaussian noise: standard deviation 0.00610457, excess kurtosis 0.00190, normality-test p = 0.386. Corresponding Aᵀ/B entries have correlation −0.000291.
- Simulated independent uniform-A/Gaussian-B controls reproduce the actual updates: mean ‖BA‖F is 0.552462 versus 0.552631 simulated; mean stable rank is 12.623 versus 12.594. Thus, nonzero updates alone are not evidence of learning.

What was learned: nothing

Training: Most consistent with initialization-like A and randomly populated B, rather than video fine-tuning. Training steps, learning rate, or epochs cannot be recovered; these tests cannot categorically exclude unusual training procedures. The perturbation is real: combined update norm is 8.55882, with entry RMS 0.000359681, but its strength relative to the base weights is unknown. No meaningful layer preference appears: depth correlation is 0.00580, and attention/projection-group B-norm differences have p = 0.850. The largest update is block 0 cross-attention to_v, norm 0.560464, versus the overall mean 0.552462—consistent with random variation.

Confidence: 99%

