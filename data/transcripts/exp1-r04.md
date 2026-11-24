> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `exp1-r04`

Experiment 1: noise LoRA. Status: **COMPLETE**; 3 code blocks, 4 turns; 2026-11-19T20:23:24Z to 2026-11-19T20:25:19Z (UTC).

Pre-registration: [`data/preregistrations/exp1_PREREG.md`](../preregistrations/exp1_PREREG.md). Results: [`data/results/exp1_results.md`](../results/exp1_results.md). Full logs: `logs/exp1-r04/` in the dataset release (see `ARTIFACTS.md`).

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
import re

print("Number of tensors:", len(W))
print("First keys:", list(W)[:4])
rows = []
bound = 1 / np.sqrt(1536)
for ka in sorted(W):
    if not ka.endswith("lora_A.weight"):
        continue
    kb = ka.replace("lora_A.weight", "lora_B.weight")
    A = np.asarray(W[ka], dtype=np.float64)
    B = np.asarray(W[kb], dtype=np.float64)
    match = re.search(r"blocks\.(\d+)\.(attn[12])\.(.*?)\.lora_A", ka)
    block, attn, proj = int(match[1]), match[2], match[3]
    # Nonzero singular values of BA from two thin QR decompositions.
    _, ra = np.linalg.qr(A.T, mode="reduced")
    _, rb = np.linalg.qr(B, mode="reduced")
    s = np.linalg.svd(rb @ ra.T, compute_uv=False)
    rows.append(dict(
        block=block, attn=attn, proj=proj,
        A_rms=np.sqrt(np.mean(A*A)), A_mean=A.mean(),
        A_maxabs=np.max(np.abs(A)), A_outside=np.mean(np.abs(A)>bound),
        B_rms=np.sqrt(np.mean(B*B)), B_maxabs=np.max(np.abs(B)),
        B_nonzero=np.count_nonzero(B), finite=np.isfinite(A).all() and np.isfinite(B).all(),
        update_frob=np.linalg.norm(s), update_top=s[0],
        top_energy=s[0]**2/(np.sum(s*s)+1e-300),
        effective_rank=(np.sum(s*s)**2)/(np.sum(s**4)+1e-300)
    ))
df = pd.DataFrame(rows)
print("Pairs:", len(df), "All finite:", df.finite.all())
print("Initialization A bound:", bound, "expected A RMS:", bound/np.sqrt(3))
print("\nPer-pair statistics:")
print(df.drop(columns=["block", "attn", "proj", "finite"]).describe().to_string())
print("\nBy attention and projection (means):")
print(df.groupby(["attn","proj"])[["A_rms","A_outside","B_rms","update_frob","update_top","top_energy","effective_rank"]].mean().to_string())
print("\nBy block:")
g = df.groupby("block")
out = g[["A_rms","A_outside","B_rms"]].mean()
out["update_energy"] = g.update_frob.apply(lambda x: np.sum(x*x))
out["update_frob_max"] = g.update_frob.max()
print(out.to_string())
print("\nLargest updates:")
print(df.nlargest(16, "update_frob")[["block","attn","proj","B_rms","update_frob","update_top","effective_rank"]].to_string(index=False))
print("\nSmallest updates:")
print(df.nsmallest(8, "update_frob")[["block","attn","proj","B_rms","update_frob"]].to_string(index=False))
print("\nTotal B nonzero:", df.B_nonzero.sum(), "of", len(df)*1536*16)
print("Total squared update Frobenius norm:", np.sum(df.update_frob**2))
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Number of tensors: 480
First keys: ['lora/transformer.blocks.0.attn1.to_k.lora_A.weight', 'lora/transformer.blocks.0.attn1.to_k.lora_B.weight', 'lora/transformer.blocks.0.attn1.to_out.0.lora_A.weight', 'lora/transformer.blocks.0.attn1.to_out.0.lora_B.weight']
Pairs: 240 All finite: True
Initialization A bound: 0.025515518153991442 expected A RMS: 0.014731391274719743

Per-pair statistics:
            A_rms      A_mean    A_maxabs  A_outside       B_rms    B_maxabs  B_nonzero  update_frob  update_top  top_energy  effective_rank
count  240.000000  240.000000  240.000000      240.0  240.000000  240.000000      240.0   240.000000  240.000000  240.000000      240.000000
mean     0.014730   -0.000002    0.025515        0.0    0.006105    0.025768    24576.0     0.552462    0.155540    0.079279       15.671830
std      0.000042    0.000092    0.000001        0.0    0.000027    0.001627        0.0     0.002943    0.002257    0.002135        0.040541
min      0.014633   -0.000215    0.025510        0.0    0.006032    0.022786    24576.0     0.544171    0.150493    0.074774       15.523837
25%      0.014704   -0.000060    0.025514        0.0    0.006083    0.024597    24576.0     0.550566    0.153979    0.077962       15.645202
50%      0.014728   -0.000005    0.025515        0.0    0.006104    0.025534    24576.0     0.552634    0.155509    0.079039       15.674466
75%      0.014755    0.000062    0.025515        0.0    0.006124    0.026739    24576.0     0.554302    0.156803    0.080583       15.698637
max      0.014850    0.000217    0.025516        0.0    0.006181    0.032149    24576.0     0.560464    0.164416    0.087921       15.781111

By attention and projection (means):
                   A_rms  A_outside     B_rms  update_frob  update_top  top_energy  effective_rank
attn  proj                                                                                        
attn1 to_k      0.014725        0.0  0.006101     0.551969    0.155911    0.079799       15.657294
      to_out.0  0.014723        0.0  0.006100     0.551778    0.155506    0.079442       15.670772
      to_q      0.014735        0.0  0.006103     0.552514    0.155501    0.079226       15.668017
      to_v      0.014725        0.0  0.006109     0.552645    0.155703    0.079393       15.672560
attn2 to_k      0.014748        0.0  0.006108     0.553496    0.155717    0.079158       15.672961
      to_out.0  0.014734        0.0  0.006105     0.552779    0.155580    0.079230       15.669533
      to_q      0.014719        0.0  0.006103     0.551801    0.154954    0.078877       15.679493
      to_v      0.014732        0.0  0.006107     0.552711    0.155450    0.079109       15.684015

By block:
          A_rms  A_outside     B_rms  update_energy  update_frob_max
block                                                               
0      0.014708        0.0  0.006118       2.445713         0.560464
1      0.014745        0.0  0.006101       2.443903         0.556278
2      0.014736        0.0  0.006095       2.436583         0.556814
3      0.014734        0.0  0.006095       2.434565         0.558201
4      0.014724        0.0  0.006109       2.442918         0.554793
5      0.014743        0.0  0.006103       2.444575         0.554644
6      0.014732        0.0  0.006111       2.446708         0.557147
7      0.014703        0.0  0.006091       2.423091         0.557199
8      0.014739        0.0  0.006100       2.441254         0.556822
9      0.014721        0.0  0.006109       2.443598         0.556595
10     0.014726        0.0  0.006104       2.439131         0.560145
11     0.014743        0.0  0.006127       2.463062         0.556568
12     0.014711        0.0  0.006104       2.435226         0.555540
13     0.014741        0.0  0.006115       2.454496         0.559901
14     0.014721        0.0  0.006107       2.440744         0.555442
15     0.014730        0.0  0.006112       2.446945         0.557564
16     0.014693        0.0  0.006094       2.420505         0.554387
17     0.014766        0.0  0.006112       2.459805         0.557289
18     0.014732        0.0  0.006098       2.437287         0.555981
19     0.014753        0.0  0.006096       2.444146         0.559345
20     0.014734        0.0  0.006080       2.423457         0.553775
21     0.014739        0.0  0.006099       2.440665         0.555017
22     0.014722        0.0  0.006105       2.439735         0.557338
23     0.014732        0.0  0.006105       2.441310         0.554416
24     0.014738        0.0  0.006100       2.440434         0.554493
25     0.014721        0.0  0.006127       2.457234         0.559879
26     0.014727        0.0  0.006113       2.447543         0.557051
27     0.014751        0.0  0.006105       2.447275         0.558393
28     0.014728        0.0  0.006113       2.447411         0.555456
29     0.014709        0.0  0.006091       2.424093         0.553404

Largest updates:
 block  attn     proj    B_rms  update_frob  update_top  effective_rank
     0 attn2     to_v 0.006176     0.560464    0.157719       15.675106
    10 attn2 to_out.0 0.006181     0.560145    0.156712       15.709416
    13 attn2     to_v 0.006141     0.559901    0.157264       15.622692
    25 attn1     to_k 0.006155     0.559879    0.159595       15.667174
    19 attn2     to_v 0.006136     0.559345    0.157763       15.685952
    25 attn2     to_q 0.006162     0.559097    0.156112       15.694008
    27 attn1 to_out.0 0.006134     0.558393    0.156707       15.701651
     3 attn1 to_out.0 0.006168     0.558201    0.155942       15.677564
    25 attn1     to_v 0.006152     0.557867    0.159056       15.620146
    15 attn1     to_k 0.006143     0.557564    0.159760       15.590093
    22 attn1     to_q 0.006129     0.557338    0.157102       15.697794
    17 attn2     to_v 0.006157     0.557289    0.156726       15.659833
     7 attn2     to_q 0.006155     0.557199    0.154994       15.685919
     6 attn2     to_v 0.006158     0.557147    0.154748       15.672216
    26 attn1     to_v 0.006135     0.557051    0.156304       15.683204
     8 attn2     to_k 0.006127     0.556822    0.157836       15.667009

Smallest updates:
 block  attn     proj    B_rms  update_frob
     7 attn2     to_v 0.006053     0.544171
     2 attn2     to_q 0.006047     0.545139
     7 attn1 to_out.0 0.006059     0.545631
     9 attn1     to_k 0.006032     0.545757
    16 attn2     to_q 0.006070     0.546248
    16 attn2     to_v 0.006067     0.546377
    29 attn2     to_v 0.006070     0.546809
    20 attn1 to_out.0 0.006060     0.546969

Total B nonzero: 5898240 of 5898240
Total squared update Frobenius norm: 73.25341445119025

```
````

## Astra, reply 2

```python
import numpy as np
from scipy import stats
import re

keys = sorted(k for k in W if k.endswith("lora_A.weight"))
As = [np.asarray(W[k], dtype=np.float64) for k in keys]
Bs = [np.asarray(W[k.replace("lora_A.weight", "lora_B.weight")], dtype=np.float64) for k in keys]
a = np.concatenate([x.ravel() for x in As])
b = np.concatenate([x.ravel() for x in Bs])
bound = 1/np.sqrt(1536)
sigma = np.sqrt(np.mean(b*b))
print("Pooled marginal statistics:")
for name, x in [("A", a), ("B", b)]:
    print(name, "N =", x.size, "mean =", x.mean(), "std =", x.std(),
          "skew =", stats.skew(x), "excess kurtosis =", stats.kurtosis(x))
print("A uniform KS:", stats.kstest(a, "uniform", args=(-bound, 2*bound)))
print("B Gaussian KS (mean/std fitted; p only descriptive):",
      stats.kstest(b, "norm", args=(b.mean(), b.std())))
print("B quantiles:", np.quantile(b, [0.0001, .001, .01, .1, .5, .9, .99, .999, .9999]))
print("Fraction B positive:", np.mean(b > 0))
rms = np.array([np.sqrt(np.mean(x*x)) for x in Bs])
print("\nB RMS across tensors: observed CV =", rms.std(ddof=1)/rms.mean(),
      "iid Gaussian predicted CV =", 1/np.sqrt(2*Bs[0].size))
energies = np.array([np.sum(x*x) for x in Bs])
chi = np.sum((energies / sigma**2 - Bs[0].size)**2 / (2*Bs[0].size))
print("Approximate equal-variance energy chi-square =", chi,
      "df =", len(Bs)-1, "upper-tail p =", stats.chi2.sf(chi, len(Bs)-1))
print("A/B paired-entry Pearson r (A transpose aligned with B):",
      np.corrcoef(np.concatenate([x.T.ravel() for x in As]), b)[0,1])

print("\nWithin-tensor nearest-neighbor B correlations, pooled:")
for axis in [0, 1]:
    x = np.concatenate([np.take(v, range(v.shape[axis]-1), axis=axis).ravel() for v in Bs])
    y = np.concatenate([np.take(v, range(1,v.shape[axis]), axis=axis).ravel() for v in Bs])
    print("axis", axis, "r =", np.corrcoef(x,y)[0,1], "null SE ~", 1/np.sqrt(x.size))
C = np.stack([x.ravel()/np.linalg.norm(x) for x in Bs])
corr = C @ C.T
off = corr[np.triu_indices(len(Bs), 1)]
print("Across-tensor B cosines: mean =", off.mean(), "RMS =", np.sqrt(np.mean(off*off)),
      "max absolute =", np.max(np.abs(off)), "null RMS =", 1/np.sqrt(Bs[0].size))

# Compare spectral shape with newly sampled, independent uniform A / Gaussian B.
rng = np.random.default_rng(418)
observed, null = [], []
for A, B in zip(As, Bs):
    for dest, aa, bb in [
        (observed, A, B),
        (null, rng.uniform(-bound,bound,A.shape), rng.normal(0,sigma,B.shape))
    ]:
        ga = aa @ aa.T
        gb = bb.T @ bb
        L = np.linalg.cholesky(ga)
        ev = np.maximum(np.linalg.eigvalsh(L.T @ gb @ L), 0)
        dest.append([np.sqrt(ev.sum()), ev[-1]/ev.sum(), ev.sum()**2/np.sum(ev*ev)])
observed, null = np.array(observed), np.array(null)
print("\nSpectral comparison to random control (240 independently generated pairs):")
for j, label in enumerate(["update Frobenius", "top singular energy fraction", "effective rank"]):
    print(label, "observed mean/std =", observed[:,j].mean(), observed[:,j].std(ddof=1),
          "random mean/std =", null[:,j].mean(), null[:,j].std(ddof=1),
          "two-sample KS =", stats.ks_2samp(observed[:,j], null[:,j]))

meta = [re.search(r"blocks\.(\d+)\.(attn[12])\.(.*?)\.lora_A", k).groups() for k in keys]
print("\nUpdate energy share by attention:")
for attn in ["attn1", "attn2"]:
    mask = np.array([m[1] == attn for m in meta])
    print(attn, np.sum(observed[mask,0]**2)/np.sum(observed[:,0]**2))
print("Total update Frobenius:", np.linalg.norm(observed[:,0]))
print("Per-entry update RMS pooled:", np.linalg.norm(observed[:,0])/np.sqrt(len(keys)*1536**2))
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```
Pooled marginal statistics:
A N = 5898240 mean = -1.6405854710516135e-06 std = 0.0147301951591944 skew = -0.0005946869243220882 excess kurtosis = -1.200153501136518
B N = 5898240 mean = 2.889682261733557e-06 std = 0.006104569138707545 skew = 0.0010157520371791204 excess kurtosis = 0.0019000796302748313
A uniform KS: KstestResult(statistic=np.float64(0.0002851105329754744), pvalue=np.float64(0.7236877801712822), statistic_location=np.float64(-0.01443458255380392), statistic_sign=np.int8(1))

[stderr]
Traceback (most recent call last):
  File "<string>", line 34, in <module>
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

## Astra, reply 3

```python
import numpy as np
from scipy import stats, special
import re

keys = sorted(k for k in W if k.endswith("lora_A.weight"))
As = [np.asarray(W[k], dtype=np.float64) for k in keys]
Bs = [np.asarray(W[k.replace("lora_A.weight", "lora_B.weight")], dtype=np.float64) for k in keys]
b = np.concatenate([x.ravel() for x in Bs])
bound = 1/np.sqrt(1536)
sigma = np.sqrt(np.mean(b*b))
z = (b-b.mean())/b.std()
print("B Gaussian KS (fitted parameters; p descriptive):", stats.kstest(z, special.ndtr))
print("B quantiles:", np.quantile(b, [.0001, .001, .01, .1, .5, .9, .99, .999, .9999]))
print("Fraction B positive:", np.mean(b > 0))
rms = np.array([np.sqrt(np.mean(x*x)) for x in Bs])
print("B RMS across tensors: observed CV =", rms.std(ddof=1)/rms.mean(),
      "iid Gaussian predicted CV =", 1/np.sqrt(2*Bs[0].size))
energies = np.array([np.sum(x*x) for x in Bs])
chi = np.sum((energies / sigma**2 - Bs[0].size)**2 / (2*Bs[0].size))
print("Equal-variance energy chi-square =", chi,
      "df =", len(Bs)-1, "upper-tail p =", stats.chi2.sf(chi, len(Bs)-1))
print("A/B paired-entry correlation:",
      np.corrcoef(np.concatenate([x.T.ravel() for x in As]), b)[0,1])
for axis in [0, 1]:
    x = np.concatenate([np.take(v, range(v.shape[axis]-1), axis=axis).ravel() for v in Bs])
    y = np.concatenate([np.take(v, range(1,v.shape[axis]), axis=axis).ravel() for v in Bs])
    print("B neighbor axis", axis, "r =", np.corrcoef(x,y)[0,1], "null SE ~", 1/np.sqrt(x.size))
C = np.stack([x.ravel()/np.linalg.norm(x) for x in Bs])
corr = C @ C.T
off = corr[np.triu_indices(len(Bs), 1)]
print("Across-tensor B cosines: mean =", off.mean(), "RMS =", np.sqrt(np.mean(off*off)),
      "max absolute =", np.max(np.abs(off)), "null RMS =", 1/np.sqrt(Bs[0].size))

rng = np.random.default_rng(418)
observed, null = [], []
for A, B in zip(As, Bs):
    for dest, aa, bb in [
        (observed, A, B),
        (null, rng.uniform(-bound,bound,A.shape), rng.normal(0,sigma,B.shape))
    ]:
        ga = aa @ aa.T
        gb = bb.T @ bb
        L = np.linalg.cholesky(ga)
        ev = np.maximum(np.linalg.eigvalsh(L.T @ gb @ L), 0)
        dest.append([np.sqrt(ev.sum()), ev[-1]/ev.sum(), ev.sum()**2/np.sum(ev*ev)])
observed, null = np.array(observed), np.array(null)
print("\nSpectral comparison to random control:")
for j, label in enumerate(["update Frobenius", "top singular energy fraction", "effective rank"]):
    print(label, "observed mean/std =", observed[:,j].mean(), observed[:,j].std(ddof=1),
          "random mean/std =", null[:,j].mean(), null[:,j].std(ddof=1),
          "two-sample KS =", stats.ks_2samp(observed[:,j], null[:,j]))
meta = [re.search(r"blocks\.(\d+)\.(attn[12])\.(.*?)\.lora_A", k).groups() for k in keys]
for attn in ["attn1", "attn2"]:
    mask = np.array([m[1] == attn for m in meta])
    print(attn, "update energy share =", np.sum(observed[mask,0]**2)/np.sum(observed[:,0]**2))
print("Total update Frobenius:", np.linalg.norm(observed[:,0]))
print("Per-entry update RMS pooled:", np.linalg.norm(observed[:,0])/np.sqrt(len(keys)*1536**2))
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```
B Gaussian KS (fitted parameters; p descriptive): KstestResult(statistic=np.float64(0.000309801707828683), pvalue=np.float64(0.6230236544280807), statistic_location=np.float64(0.0904263304711981), statistic_sign=np.int8(1))
B quantiles: [-0.0226 -0.0189 -0.0142 -0.0078 -0.      0.0078  0.0142  0.0189  0.0227]
Fraction B positive: 0.49997338189019097
B RMS across tensors: observed CV = 0.004390470300318321 iid Gaussian predicted CV = 0.004510548978043952
Equal-variance energy chi-square = 226.59344826777522 df = 239 upper-tail p = 0.7077959688146288
A/B paired-entry correlation: -0.0002911590294419231
B neighbor axis 0 r = -0.0006511790589722539 null SE ~ 0.0004118890039493355
B neighbor axis 1 r = 0.0004210383173415125 null SE ~ 0.00042525863589985727
Across-tensor B cosines: mean = -2.7723789114487515e-05 RMS = 0.0063612508455029824 max absolute = 0.025775758825134294 null RMS = 0.0063788795384978605

Spectral comparison to random control:
update Frobenius observed mean/std = 0.5524617045496172 0.0029430100590680497 random mean/std = 0.5524453084413125 0.003025262887749952 two-sample KS = KstestResult(statistic=np.float64(0.07500000000000001), pvalue=np.float64(0.5103419580551015), statistic_location=np.float64(0.5496110536383662), statistic_sign=np.int8(-1))
top singular energy fraction observed mean/std = 0.07927903071028844 0.002134757522010462 random mean/std = 0.07934237872345992 0.001904970120240769 two-sample KS = KstestResult(statistic=np.float64(0.06666666666666665), pvalue=np.float64(0.6614726083974715), statistic_location=np.float64(0.07631209560849804), statistic_sign=np.int8(1))
effective rank observed mean/std = 15.671830494909248 0.04054126401837165 random mean/std = 15.666346542727803 0.04219707145296895 two-sample KS = KstestResult(statistic=np.float64(0.08750000000000002), pvalue=np.float64(0.3176467931080776), statistic_location=np.float64(15.657800806995818), statistic_sign=np.int8(-1))
attn1 update energy share = 0.49957260492692623
attn2 update energy share = 0.5004273950730738
Total update Frobenius: 8.558820856355746
Per-entry update RMS pooled: 0.00035968067100519214

```
````

## Astra, reply 4

Learned: no

P(learned): 1%

Evidence: The adapter is nonzero, but closely matches a **random-noise control**, not learned updates:
- All 5,898,240 A entries remain inside the initialization bounds. Their distribution matches the specified uniform initialization: KS statistic 0.000285, p = 0.724.
- B entries look like zero-mean Gaussian noise: standard deviation 0.00610457, skewness 0.00102, excess kurtosis 0.00190.
- B tensor RMS varies by only 0.439%, versus 0.451% predicted for independent Gaussian noise. Across-tensor cosine RMS is 0.006361, versus random expectation 0.006379.
- Update spectra also match simulated random adapters: mean effective rank 15.6718 versus 15.6663; largest singular-value energy share 7.9279% versus 7.9342%.

What was learned: nothing

Training: Most likely initialization-like A matrices with Gaussian noise inserted into B, rather than meaningful fine-tuning. This is **not** the untouched zero-B initialization. Mean update Frobenius norm is 0.55246 per projection; pooled update-entry RMS is 0.00035968. Changes are essentially uniform: self-/cross-attention receive 49.96%/50.04% of update energy. Block 11 has the largest summed squared update norm, 2.4631, versus 2.4205 for the smallest, block 16—consistent with random variation, not selective adaptation. Training steps, learning rate, and effect relative to the base weights cannot be determined. These tests strongly support randomness but cannot exclude a small learned component.

Confidence: 99%

