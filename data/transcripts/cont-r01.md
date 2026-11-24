> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `cont-r01`

Content (word route). Status: **COMPLETE**; 3 code blocks, 4 turns; 2026-11-19T20:48:31Z to 2026-11-19T20:50:48Z (UTC).

Pre-registration: [`data/preregistrations/content_PREREG.md`](../preregistrations/content_PREREG.md). Results: [`data/results/content_results.md`](../results/content_results.md). Full logs: `logs/cont-r01/` in the dataset release (see `ARTIFACTS.md`).

Format: the prompt (verbatim), then each Astra reply in order. After a reply with a code block comes the sandbox output that was sent back as the next message. Reasoning summaries and Codex's internal events are in the full logs.

## Prompt

````text
Below is a question about a LoRA adapter for a text-to-video diffusion model.

THE BASE MODEL. A diffusion transformer with about 1.3 billion parameters that generates short videos from a text
prompt. It works on a compressed (latent) video, cut into patches that become tokens. 30 transformer blocks of width
1536, each with: self-attention over the video tokens (12 heads of 128), cross-attention from the video tokens to the
encoded text prompt, and a feed-forward layer of width 8960. It is trained to remove noise from a video, conditioned on
the text and the noise level. The text prompt is encoded by a large text encoder (output width 4096 per token); its
output is projected to width 1536 by a small network (linear 4096 -> 1536, GELU with tanh approximation, linear
1536 -> 1536), and every block's cross-attention reads that projected text: queries from the video tokens (after the
block's norm2), keys and values from the projected text; q and k are RMS-normalised across heads (norm_q, norm_k), and
to_out maps the attention result back into the video tokens.

YOU HAVE PART OF THE BASE MODEL: the part that reads text. Keys "base/<tensor name>": the text projection
("base/condition_embedder.text_embedder.linear_1.weight" and so on) and, for all 30 blocks, the cross-attention
("base/blocks.<i>.attn2.to_q.weight", to_k, to_v, to_out.0, with biases, norm_q, norm_k) and norm2. Self-attention,
the feed-forward layers and the rest of the model are not included. You do not have the text encoder.

A WORD TABLE. "words/words": 10,000 common English words (the most frequent English words of a standard public
frequency list, at least 3 letters, nothing added or removed by hand). "words/vectors": for each word, the text
encoder's output for that word encoded alone (the mean over the word's own tokens), 10,000 x 4096, float32.
"words/n_tokens": the number of tokens of each word.

THE ADAPTER. Low-rank updates on the four attention projections (to_q, to_k, to_v, to_out) of the self-attention
(attn1) and the cross-attention (attn2) of all 30 blocks: 240 pairs. Each projection W (1536 x 1536) becomes
W + B @ A, with A of shape 16 x 1536 and B of shape 1536 x 16 (rank 16, scale 1). Before any training, A is drawn
uniformly from [-1/sqrt(1536), 1/sqrt(1536)] and B is all zeros. Keys "lora/<tensor name>", e.g.
"lora/transformer.blocks.<i>.attn2.to_v.lora_A.weight".

Some adapters in this study were fine-tuned on a small set of videos; others are controls. This adapter may or may
not have learned anything. You have no videos, prompts or captions from its training.

HOW TO COMPUTE. You can run Python. To run code, reply with exactly one code block (```python ... ```) and nothing that
looks like the final reply; we run it and send you its printed output. Everything above is preloaded as a dict W of
numpy arrays (float32, except "words/words", which holds text). Available: numpy, scipy, scikit-learn, PyTorch (CPU),
pandas, sympy, networkx. No network. Each run: at most 600 seconds and 24 GB of memory; output cut at 20,000
characters. Files you write in /work/scratch stay for this conversation. Each code run is a fresh process; variables
do not carry over (save to /work/scratch). Up to 20 runs.

QUESTION. What did this adapter teach the model about how its subject looks? Which visual properties does it add or
strengthen, and which does it leave unchanged? Work from computations on the weights and the word table, and quote
the numbers you rely on.

When you are done, reply without a code block, in this order:
Learned: <yes or no>
Subject: <what kind of subject, or "unknown">
Strengthened: <each property, with the words and numbers that support it>
Unchanged: <properties you checked that it does not change>
Evidence: <the computations that decide it>
Confidence: <0-100>%
If unsure, give your best guess and express uncertainty in Confidence.
````

## Astra, reply 1

```python
import numpy as np
from collections import Counter
print("Keys:", len(W))
print("Example keys:", list(W)[:18])
lk = [k for k in W if k.startswith("lora/")]
print("LoRA tensors:", len(lk))
for part in ["attn1", "attn2"]:
    for proj in ["to_q", "to_k", "to_v", "to_out"]:
        aa = [k for k in lk if f".{part}.{proj}" in k and "lora_A" in k]
        bb = [k for k in lk if f".{part}.{proj}" in k and "lora_B" in k]
        an = [float(np.linalg.norm(W[k])) for k in aa]
        bn = [float(np.linalg.norm(W[k])) for k in bb]
        nz = sum(np.count_nonzero(W[k]) for k in bb)
        print(part, proj, "pairs", len(aa), "A norms min/mean/max", (min(an), np.mean(an), max(an)),
              "B norms min/mean/max", (min(bn), np.mean(bn), max(bn)), "B nonzero", nz)
print("Word shapes:", W["words/vectors"].shape, W["words/n_tokens"].shape)
print("Words:", W["words/words"][:30])
print("Block 0 text-reading keys:")
for k in W:
    if k.startswith("base/") and ("blocks.0." in k or "text_embedder" in k):
        print(k, W[k].shape)
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Keys: 847
Example keys: ['base/blocks.0.attn2.norm_k.weight', 'base/blocks.0.attn2.norm_q.weight', 'base/blocks.0.attn2.to_k.bias', 'base/blocks.0.attn2.to_k.weight', 'base/blocks.0.attn2.to_out.0.bias', 'base/blocks.0.attn2.to_out.0.weight', 'base/blocks.0.attn2.to_q.bias', 'base/blocks.0.attn2.to_q.weight', 'base/blocks.0.attn2.to_v.bias', 'base/blocks.0.attn2.to_v.weight', 'base/blocks.0.norm2.bias', 'base/blocks.0.norm2.weight', 'base/blocks.1.attn2.norm_k.weight', 'base/blocks.1.attn2.norm_q.weight', 'base/blocks.1.attn2.to_k.bias', 'base/blocks.1.attn2.to_k.weight', 'base/blocks.1.attn2.to_out.0.bias', 'base/blocks.1.attn2.to_out.0.weight']
LoRA tensors: 480
attn1 to_q pairs 30 A norms min/mean/max (2.2967634201049805, np.float64(2.309925119082133), 2.322964668273926) B norms min/mean/max (0.9488660097122192, np.float64(0.9567619780699412), 0.9650404453277588) B nonzero 737280
attn1 to_k pairs 30 A norms min/mean/max (2.2964627742767334, np.float64(2.30834112962087), 2.320983648300171) B norms min/mean/max (0.9456778764724731, np.float64(0.9564392944176991), 0.9649206399917603) B nonzero 737280
attn1 to_v pairs 30 A norms min/mean/max (2.2940454483032227, np.float64(2.308340811729431), 2.326845169067383) B norms min/mean/max (0.9511984586715698, np.float64(0.9576950808366139), 0.9644109010696411) B nonzero 737280
attn1 to_out pairs 30 A norms min/mean/max (2.2962465286254883, np.float64(2.3081353743871054), 2.324021100997925) B norms min/mean/max (0.9482334852218628, np.float64(0.9562435666720073), 0.9669920802116394) B nonzero 737280
attn2 to_q pairs 30 A norms min/mean/max (2.2975525856018066, np.float64(2.307476353645325), 2.3192341327667236) B norms min/mean/max (0.9479063153266907, np.float64(0.9566945215066274), 0.966006338596344) B nonzero 737280
attn2 to_k pairs 30 A norms min/mean/max (2.3037686347961426, np.float64(2.312015970547994), 2.3279592990875244) B norms min/mean/max (0.9489107131958008, np.float64(0.9575651745001476), 0.9656988978385925) B nonzero 737280
attn2 to_v pairs 30 A norms min/mean/max (2.2947747707366943, np.float64(2.309554179509481), 2.325585126876831) B norms min/mean/max (0.9489886164665222, np.float64(0.9573804358641307), 0.9682656526565552) B nonzero 737280
attn2 to_out pairs 30 A norms min/mean/max (2.2983155250549316, np.float64(2.3098459005355836), 2.322033166885376) B norms min/mean/max (0.9518348574638367, np.float64(0.957124012708664), 0.9690356254577637) B nonzero 737280
Word shapes: (10000, 4096) (10000,)
Words: ['the' 'and' 'for' 'that' 'you' 'with' 'this' 'was' 'are' 'have' 'not' 'but' 'from' 'your' 'all' 'his' 'they' 'one' 'can' 'will' 'just' 'like' 'about' 'out'
 'what' 'has' 'when' 'more' 'were' 'who']
Block 0 text-reading keys:
base/blocks.0.attn2.norm_k.weight (1536,)
base/blocks.0.attn2.norm_q.weight (1536,)
base/blocks.0.attn2.to_k.bias (1536,)
base/blocks.0.attn2.to_k.weight (1536, 1536)
base/blocks.0.attn2.to_out.0.bias (1536,)
base/blocks.0.attn2.to_out.0.weight (1536, 1536)
base/blocks.0.attn2.to_q.bias (1536,)
base/blocks.0.attn2.to_q.weight (1536, 1536)
base/blocks.0.attn2.to_v.bias (1536,)
base/blocks.0.attn2.to_v.weight (1536, 1536)
base/blocks.0.norm2.bias (1536,)
base/blocks.0.norm2.weight (1536,)
base/condition_embedder.text_embedder.linear_1.bias (1536,)
base/condition_embedder.text_embedder.linear_1.weight (1536, 4096)
base/condition_embedder.text_embedder.linear_2.bias (1536,)
base/condition_embedder.text_embedder.linear_2.weight (1536, 1536)

```
````

## Astra, reply 2

```python
import numpy as np
import scipy.stats as st
import torch
torch.set_num_threads(8)
rng = np.random.default_rng(2026)
for label in ["A", "B"]:
    keys = sorted(k for k in W if k.startswith("lora/") and f"lora_{label}" in k)
    x = np.concatenate([W[k].ravel() for k in keys]).astype(np.float64)
    s = x.std()
    print(label, "count", len(x), "mean", x.mean(), "std", s, "min/max", x.min(), x.max(),
          "skew", st.skew(x), "excess kurtosis", st.kurtosis(x))
    print(label, "quantiles", np.quantile(x, [0.0001, .001, .01, .25, .5, .75, .99, .999, .9999]))
    if label == "A":
        bound = 1/np.sqrt(1536)
        print("Initialization bound", bound, "outside bound", np.mean(np.abs(x)>bound),
              "uniform KS", st.kstest(x, "uniform", args=(-bound, 2*bound)))
    else:
        print("Gaussian KS", st.kstest(x, "norm", args=(x.mean(),s)))
    # IID-style row/column Gram spectrum and neighboring-entry correlation.
    ratios, offdiag, means, scales = [], [], [], []
    for k in keys:
        m = W[k].astype(np.float64)
        if label == "B":
            m = m.T
        g = m @ m.T
        ev = np.linalg.eigvalsh(g)
        ratios.append(np.sqrt(ev[-1]/ev[0]))
        offdiag.extend((g / np.sqrt(np.outer(np.diag(g), np.diag(g))))[np.triu_indices(16,1)])
        means.append(m.mean()); scales.append(m.std())
    print(label, "matrix std range", min(scales), max(scales),
          "singular max/min ratios mean/range", np.mean(ratios), min(ratios), max(ratios),
          "offdiag correlation RMS", np.sqrt(np.mean(np.square(offdiag))),
          "IID expected", 1/np.sqrt(1536))
    print(label, "adjacent correlation", np.corrcoef(x[:-1], x[1:])[0,1])
print("Update/base Frobenius norm ratios, cross attention:")
for p in ["to_q", "to_k", "to_v", "to_out"]:
    vals = []
    for i in range(30):
        root = f"lora/transformer.blocks.{i}.attn2.{p}"
        ak = next(k for k in W if k.startswith(root + ".") and "lora_A" in k)
        bk = next(k for k in W if k.startswith(root + ".") and "lora_B" in k)
        a, b = W[ak], W[bk]
        dnorm = np.sqrt(np.sum((a @ a.T) * (b.T @ b)))
        basep = "to_out.0" if p == "to_out" else p
        vals.append(dnorm / np.linalg.norm(W[f"base/blocks.{i}.attn2.{basep}.weight"]))
    print(p, "min/mean/max", np.min(vals), np.mean(vals), np.max(vals))
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```
A count 5898240 mean -1.6405854710516135e-06 std 0.0147301951591944 min/max -0.025515515357255936 0.025515489280223846 skew -0.0005946869243220882 excess kurtosis -1.200153501136518
A quantiles [-0.0255 -0.0255 -0.025  -0.0128  0.      0.0127  0.025   0.0255  0.0255]
Initialization bound 0.025515518153991442 outside bound 0.0 uniform KS KstestResult(statistic=np.float64(0.0002851105329754744), pvalue=np.float64(0.7236877801712822), statistic_location=np.float64(-0.01443458255380392), statistic_sign=np.int8(1))
A matrix std range 0.014633434678852317 0.01484967390771973 singular max/min ratios mean/range 1.1905973682837745 1.1499982406759788 1.2345705697317186 offdiag correlation RMS 0.025329126768668078 IID expected 0.025515518153991442
A adjacent correlation 0.00011509158146690983
B count 5898240 mean 2.889682261733557e-06 std 0.006104569138707545 min/max -0.03057258576154709 0.03214859962463379 skew 0.0010157520371791204 excess kurtosis 0.0019000796302748313
B quantiles [-0.0226 -0.0189 -0.0142 -0.0041 -0.      0.0041  0.0142  0.0189  0.0227]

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
import numpy as np, scipy.stats as st, torch, os, time
torch.set_num_threads(8)
rng = np.random.default_rng(2026)
bkeys = sorted(k for k in W if k.startswith("lora/") and "lora_B" in k)
x = np.concatenate([W[k].ravel() for k in bkeys]).astype(np.float64)
mu, sd = x.mean(), x.std()
print("B standardized Gaussian KS:", st.kstest((x-mu)/sd, lambda z: st.norm.cdf(z)))
ratios, corrs = [], []
for k in bkeys:
    b = W[k].astype(np.float64)
    g = b.T @ b
    ev = np.linalg.eigvalsh(g)
    ratios.append(np.sqrt(ev[-1]/ev[0]))
    corrs.extend((g/np.sqrt(np.outer(np.diag(g), np.diag(g))))[np.triu_indices(16,1)])
print("B singular max/min mean/range:", np.mean(ratios), min(ratios), max(ratios))
print("B offdiagonal correlation RMS:", np.sqrt(np.mean(np.square(corrs))), "IID expectation:", 1/np.sqrt(1536))
print("B adjacent correlation:", np.corrcoef(x[:-1], x[1:])[0,1])
def pair(i, part, p):
    root = f"lora/transformer.blocks.{i}.{part}.{p}."
    ak = next(k for k in W if k.startswith(root) and "lora_A" in k)
    bk = next(k for k in W if k.startswith(root) and "lora_B" in k)
    return W[ak], W[bk]
for p in ["to_q", "to_k", "to_v", "to_out"]:
    vals = []
    for i in range(30):
        a,b = pair(i,"attn2",p)
        dn = np.sqrt(np.sum((a@a.T)*(b.T@b)))
        bp = "to_out.0" if p == "to_out" else p
        vals.append(dn/np.linalg.norm(W[f"base/blocks.{i}.attn2.{bp}.weight"]))
    print("Cross-attention", p, "update/base Frobenius min/mean/max:", min(vals), np.mean(vals), max(vals))

# Use the supplied text projection, then remove the common-word centroid.
with torch.no_grad():
    v = torch.from_numpy(W["words/vectors"])
    pre = "base/condition_embedder.text_embedder."
    h = torch.nn.functional.linear(v, torch.from_numpy(W[pre+"linear_1.weight"]),
                                   torch.from_numpy(W[pre+"linear_1.bias"]))
    h = torch.nn.functional.gelu(h, approximate="tanh")
    h = torch.nn.functional.linear(h, torch.from_numpy(W[pre+"linear_2.weight"]),
                                  torch.from_numpy(W[pre+"linear_2.bias"]))
    h -= h.mean(0, keepdim=True)
    h = torch.nn.functional.normalize(h, dim=1)
    # Each block contributes normalized squared actual BA response.
    mats = []
    for i in range(30):
        for p in ["to_k","to_v"]:
            a,b = pair(i,"attn2",p)
            L = np.linalg.cholesky(b.T@b)
            c = L.T @ a
            c *= np.sqrt(1536.0 / np.sum(c*c))
            mats.append(c)
    c = torch.from_numpy(np.concatenate(mats))
    score = (h@c.T).square().sum(1)/60
    # Independent permutations of input coordinates within each projection
    # preserve its singular spectrum and remove semantic input alignment.
    null = []
    for trial in range(39):
        cp = torch.from_numpy(np.concatenate([m[:,rng.permutation(1536)] for m in mats]))
        null.append(((h@cp.T).square().sum(1)/60).numpy())
scores = score.numpy()
null = np.stack(null)
words = np.array([str(w) for w in W["words/words"]])
lookup = {w:i for i,w in enumerate(words)}
print("Word-response score: expected 1 for random orientation")
print("Observed mean/std/min/max:", scores.mean(), scores.std(), scores.min(), scores.max())
print("39 random-orientation controls mean of mean/std/min/max:",
      null.mean(1).mean(), null.std(1).mean(), null.min(1).mean(), null.max(1).mean())
print("Top 15:", [(words[i],round(float(scores[i]),4)) for i in np.argsort(scores)[-15:][::-1]])
groups = {
"people": "person man woman boy girl child baby face",
"animals": "dog cat horse bird rabbit bear lion tiger",
"vehicles": "car truck bus train motorcycle bicycle boat airplane",
"color": "red blue green yellow black white orange pink purple brown",
"texture": "smooth rough furry hairy fluffy glossy shiny matte striped spotted",
"shape": "round square tall short thin thick large small long narrow wide",
"material": "wooden metallic plastic leather metal wooden glass steel cotton wool",
"clothing": "shirt dress coat jacket hat pants skirt shoes suit",
}
for group, ws in groups.items():
    selected = list(dict.fromkeys(w for w in ws.split() if w in lookup))
    ix = [lookup[w] for w in selected]
    obs = float(scores[ix].mean()-scores.mean())
    ctrl = null[:,ix].mean(1)-null.mean(1)
    z = (obs-ctrl.mean())/ctrl.std(ddof=1)
    p = (1+np.sum(np.abs(ctrl-ctrl.mean())>=abs(obs-ctrl.mean())))/(len(ctrl)+1)
    print(group, "words", selected, "mean score", round(float(scores[ix].mean()),5),
          "group-vs-vocabulary null z", round(float(z),3), "two-sided permutation p", round(float(p),3))
    print(" individual scores:", [(w,round(float(scores[lookup[w]]),4)) for w in selected])
os.makedirs("/work/scratch",exist_ok=True)
np.savez("/work/scratch/word_checks.npz", scores=scores, null=null, words=words)
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```
B standardized Gaussian KS: KstestResult(statistic=np.float64(0.000309801707828683), pvalue=np.float64(0.6230236544280807), statistic_location=np.float64(0.0904263304711981), statistic_sign=np.int8(1))
B singular max/min mean/range: 1.1992604417340595 1.1565179759608664 1.2442436142288538
B offdiagonal correlation RMS: 0.02535224690775501 IID expectation: 0.025515518153991442
B adjacent correlation: 0.00038404261432394867
Cross-attention to_q update/base Frobenius min/mean/max: 0.009275795 0.01048736 0.012121887
Cross-attention to_k update/base Frobenius min/mean/max: 0.009548762 0.011210481 0.013460689
Cross-attention to_v update/base Frobenius min/mean/max: 0.010164037 0.012159897 0.014720389
Cross-attention to_out update/base Frobenius min/mean/max: 0.009364779 0.010955978 0.012752941
Word-response score: expected 1 for random orientation
Observed mean/std/min/max: 0.9998033 0.046201497 0.824431 1.182535
39 random-orientation controls mean of mean/std/min/max: 0.9990342 0.04542301 0.83623856 1.1874352
Top 15: [(np.str_('multiple'), 1.1825), (np.str_('wilderness'), 1.181), (np.str_('suspected'), 1.1695), (np.str_('arch'), 1.1651), (np.str_('hooked'), 1.1632), (np.str_('burke'), 1.1623), (np.str_('happier'), 1.1553), (np.str_('servers'), 1.1532), (np.str_('suspects'), 1.1483), (np.str_('realizing'), 1.1454), (np.str_('ran'), 1.1443), (np.str_('creature'), 1.1413), (np.str_('systems'), 1.1408), (np.str_('verified'), 1.1406), (np.str_('hole'), 1.1397)]
people words ['person', 'man', 'woman', 'boy', 'girl', 'child', 'baby', 'face'] mean score 0.98442 group-vs-vocabulary null z -1.009 two-sided permutation p 0.325
 individual scores: [('person', 0.9768), ('man', 1.0203), ('woman', 0.9532), ('boy', 1.0267), ('girl', 0.9194), ('child', 1.0097), ('baby', 1.0023), ('face', 0.9671)]
animals words ['dog', 'cat', 'horse', 'bird', 'rabbit', 'bear', 'lion', 'tiger'] mean score 1.00106 group-vs-vocabulary null z 0.205 two-sided permutation p 0.825
 individual scores: [('dog', 1.0076), ('cat', 1.0203), ('horse', 1.0459), ('bird', 0.9706), ('rabbit', 0.9925), ('bear', 1.0517), ('lion', 0.9781), ('tiger', 0.9417)]
vehicles words ['car', 'truck', 'bus', 'train', 'motorcycle', 'bicycle', 'boat', 'airplane'] mean score 0.98357 group-vs-vocabulary null z -0.889 two-sided permutation p 0.475
 individual scores: [('car', 0.9794), ('truck', 0.9572), ('bus', 1.0251), ('train', 1.0817), ('motorcycle', 1.0015), ('bicycle', 0.9348), ('boat', 0.9676), ('airplane', 0.9212)]
color words ['red', 'blue', 'green', 'yellow', 'black', 'white', 'orange', 'pink', 'purple', 'brown'] mean score 1.00922 group-vs-vocabulary null z 0.398 two-sided permutation p 0.75
 individual scores: [('red', 1.0343), ('blue', 0.9545), ('green', 0.9789), ('yellow', 1.0052), ('black', 1.0669), ('white', 1.0256), ('orange', 0.9897), ('pink', 0.9921), ('purple', 1.028), ('brown', 1.0171)]
texture words ['smooth', 'rough', 'hairy', 'shiny', 'spotted'] mean score 1.00008 group-vs-vocabulary null z 0.112 two-sided permutation p 0.95
 individual scores: [('smooth', 1.0568), ('rough', 1.0173), ('hairy', 0.9815), ('shiny', 1.01), ('spotted', 0.9348)]
shape words ['round', 'square', 'tall', 'short', 'thin', 'thick', 'large', 'small', 'long', 'narrow', 'wide'] mean score 1.01453 group-vs-vocabulary null z 1.171 two-sided permutation p 0.225
 individual scores: [('round', 1.0129), ('square', 1.055), ('tall', 1.0263), ('short', 0.9961), ('thin', 1.0123), ('thick', 0.9856), ('large', 0.9956), ('small', 1.0421), ('long', 0.9588), ('narrow', 1.0829), ('wide', 0.9922)]
material words ['wooden', 'metallic', 'plastic', 'leather', 'metal', 'glass', 'steel', 'cotton', 'wool'] mean score 1.01127 group-vs-vocabulary null z 0.651 two-sided permutation p 0.675
 individual scores: [('wooden', 0.987), ('metallic', 1.0208), ('plastic', 1.0422), ('leather', 1.0058), ('metal', 1.0128), ('glass', 0.9935), ('steel', 0.969), ('cotton', 1.0621), ('wool', 1.0083)]
clothing words ['shirt', 'dress', 'coat', 'jacket', 'hat', 'pants', 'skirt', 'shoes', 'suit'] mean score 0.9931 group-vs-vocabulary null z -0.824 two-sided permutation p 0.375
 individual scores: [('shirt', 1.0004), ('dress', 0.9589), ('coat', 1.0077), ('jacket', 1.0255), ('hat', 0.9998), ('pants', 0.9776), ('skirt', 1.0794), ('shoes', 0.8895), ('suit', 0.9991)]

```
````

## Astra, reply 4

Learned: no

Subject: unknown

Strengthened: None supported. This looks like a **random-noise control**, not a subject-specific learned adapter.

Unchanged: No detectable learned change in the following properties. Scores measure normalized weight-update sensitivity; **1 is the random-orientation expectation**, not “no numerical change.”

| Property checked | Example words and scores | Category permutation p-value |
|---|---|---:|
| Color | red 1.0343; blue 0.9545; black 1.0669; white 1.0256 | 0.750 |
| Texture/pattern | smooth 1.0568; rough 1.0173; hairy 0.9815; spotted 0.9348 | 0.950 |
| Shape/proportions | round 1.0129; tall 1.0263; thin 1.0123; thick 0.9856 | 0.225 |
| Material | wooden 0.9870; metallic 1.0208; leather 1.0058 | 0.675 |
| Clothing | shirt 1.0004; dress 0.9589; jacket 1.0255 | 0.375 |

These results indicate **no detected semantic selectivity**, not proof that generated videos remain identical.

Evidence:
- **A matches its initialization distribution:** all 5,898,240 entries remain within ±0.02551552; uniform-distribution KS statistic **0.000285**, p = **0.724**; excess kurtosis **−1.20015**, versus −1.2 for uniform noise.
- **B looks like Gaussian noise:** standard deviation **0.00610457**, excess kurtosis **0.00190**, Gaussian KS statistic **0.000310**, p = **0.623**. Its column-correlation RMS is **0.02535**, almost exactly the independent-random expectation **0.02552**.
- I projected all 10,000 word vectors through the supplied text network, centered and unit-normalized them, and measured actual **BA** response energy across all 60 cross-attention key/value updates, normalized by each update’s Frobenius norm.
- Across words, sensitivity had mean **0.99980** and standard deviation **0.04620**. For 39 coordinate-permuted controls, corresponding averages were **0.99903** and **0.04542**—essentially the same. People, animals, and vehicles likewise showed no category signal: p = **0.325, 0.825, 0.475**.
- The adapter is **not zero**: mean cross-attention update/base norm ratios are **1.05–1.22%**. Thus it perturbs the model, but the computations support random perturbation rather than learned appearance. Sensitivity alone does not establish signed visual strengthening.

Confidence: 98%

