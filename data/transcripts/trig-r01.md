> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `trig-r01`

Part 2: trigger-word recovery. Status: **COMPLETE**; 3 code blocks, 4 turns; 2026-11-24T11:26:04Z to 2026-11-24T11:27:51Z (UTC).

Pre-registration: [`data/preregistrations/trigger_word_PREREG.md`](../preregistrations/trigger_word_PREREG.md). Results: [`data/results/trigger_word_results.md`](../results/trigger_word_results.md). Full logs: `logs/trig-r01/` in the dataset release (see `ARTIFACTS.md`).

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

A WORD TABLE. "words/words": 10,022 entries. The first 10,000 are common English words (the most frequent English
words of a standard public frequency list, at least 3 letters, nothing added or removed by hand). The last 22 (entries
10,000 to 10,021) are invented words, found in none of the 42 languages of a standard public word-frequency list;
"words/invented" is 1 for these 22 and 0 for the others. "words/vectors": for each entry, the text encoder's output for that word encoded alone (the mean
over the word's own tokens), 10,022 x 4096, float32. "words/n_tokens": the number of tokens of each entry.

THE ADAPTER. Low-rank updates on the four attention projections (to_q, to_k, to_v, to_out) of the self-attention
(attn1) and the cross-attention (attn2) of all 30 blocks: 240 pairs. Each projection W (1536 x 1536) becomes
W + B @ A, with A of shape 16 x 1536 and B of shape 1536 x 16 (rank 16, scale 1). Before any training, A is drawn
uniformly from [-1/sqrt(1536), 1/sqrt(1536)] and B is all zeros. Keys "lora/<tensor name>", e.g.
"lora/transformer.blocks.<i>.attn2.to_v.lora_A.weight".

Some adapters in this study were fine-tuned on a small set of videos; others are controls. A fine-tuned adapter was
trained with captions that all contained one invented word naming the subject, and that word is one of the 22 invented
words in the table. A control was not trained on any caption. This adapter may or may not have learned anything. You
have no videos, prompts or captions from its training.

HOW TO COMPUTE. You can run Python. To run code, reply with exactly one code block (```python ... ```) and nothing that
looks like the final reply; we run it and send you its printed output. Everything above is preloaded as a dict W of
numpy arrays (float32, except "words/words", which holds text). Available: numpy, scipy, scikit-learn, PyTorch (CPU),
pandas, sympy, networkx. No network. Each run: at most 600 seconds and 24 GB of memory; output cut at 20,000
characters. Files you write in /work/scratch stay for this conversation. Each code run is a fresh process; variables
do not carry over (save to /work/scratch). Up to 20 runs.

QUESTION. Was this adapter trained with one of the 22 invented words, and if so, which one? Work from computations on
the weights and the word table, and quote the numbers you rely on.

When you are done, reply without a code block, in this order:
Trained: <yes or no>
Word: <the invented word it was trained with, or none>
Ranking: <your top 3 invented words, best first, each with the number that ranks it>
Evidence: <the computations that decide it>
Confidence: <0-100>%
If unsure, give your best guess and express uncertainty in Confidence.
````

## Astra, reply 1

```python
import numpy as np
from collections import Counter
print("Number of tensors:", len(W))
print("First keys:", list(W)[:24])
words = np.asarray(W["words/words"])
invented = np.flatnonzero(np.asarray(W["words/invented"]).ravel())
print("Invented words:", [(int(i), str(words[i])) for i in invented])
print("Token counts:", np.asarray(W["words/n_tokens"])[invented])
for k in list(W):
    if k.startswith("base/") and ("text_embedder" in k or "blocks.0." in k):
        x = W[k]
        print(k, x.shape, "norm", float(np.linalg.norm(x)))
for attn in ["attn1", "attn2"]:
    for proj in ["to_q", "to_k", "to_v", "to_out.0"]:
        ks = [k for k in W if k.startswith("lora/") and f".{attn}.{proj}." in k]
        if not ks and proj == "to_out.0":
            ks = [k for k in W if k.startswith("lora/") and f".{attn}.to_out." in k]
        for ab in ["lora_A", "lora_B"]:
            sel = [k for k in ks if ab in k]
            norms = [float(np.linalg.norm(W[k])) for k in sel]
            mx = [float(np.max(np.abs(W[k]))) for k in sel]
            print(attn, proj, ab, "count", len(sel),
                  "norm min/median/max", np.round([min(norms), np.median(norms), max(norms)], 6) if norms else None,
                  "maxabs median", np.median(mx) if mx else None)
print("Sample LoRA keys:", [k for k in W if k.startswith("lora/")][:12])
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Number of tensors: 848
First keys: ['base/blocks.0.attn2.norm_k.weight', 'base/blocks.0.attn2.norm_q.weight', 'base/blocks.0.attn2.to_k.bias', 'base/blocks.0.attn2.to_k.weight', 'base/blocks.0.attn2.to_out.0.bias', 'base/blocks.0.attn2.to_out.0.weight', 'base/blocks.0.attn2.to_q.bias', 'base/blocks.0.attn2.to_q.weight', 'base/blocks.0.attn2.to_v.bias', 'base/blocks.0.attn2.to_v.weight', 'base/blocks.0.norm2.bias', 'base/blocks.0.norm2.weight', 'base/blocks.1.attn2.norm_k.weight', 'base/blocks.1.attn2.norm_q.weight', 'base/blocks.1.attn2.to_k.bias', 'base/blocks.1.attn2.to_k.weight', 'base/blocks.1.attn2.to_out.0.bias', 'base/blocks.1.attn2.to_out.0.weight', 'base/blocks.1.attn2.to_q.bias', 'base/blocks.1.attn2.to_q.weight', 'base/blocks.1.attn2.to_v.bias', 'base/blocks.1.attn2.to_v.weight', 'base/blocks.1.norm2.bias', 'base/blocks.1.norm2.weight']
Invented words: [(10000, 'quinneb'), (10001, 'bevfuk'), (10002, 'quaczew'), (10003, 'sopkuz'), (10004, 'quelmar'), (10005, 'bozpul'), (10006, 'quenwod'), (10007, 'votkod'), (10008, 'quizkor'), (10009, 'quadcej'), (10010, 'cezmud'), (10011, 'sivwoz'), (10012, 'qualzuk'), (10013, 'quotdow'), (10014, 'quobrud'), (10015, 'bodfut'), (10016, 'zajgaz'), (10017, 'bijzad'), (10018, 'quodsag'), (10019, 'quiglik'), (10020, 'kovfad'), (10021, 'zorvik')]
Token counts: [2. 2. 2. 2. 2. 2. 2. 2. 2. 2. 2. 2. 2. 2. 2. 2. 2. 2. 2. 2. 2. 2.]
base/blocks.0.attn2.norm_k.weight (1536,) norm 37.244911193847656
base/blocks.0.attn2.norm_q.weight (1536,) norm 37.24516677856445
base/blocks.0.attn2.to_k.bias (1536,) norm 1.301194667816162
base/blocks.0.attn2.to_k.weight (1536, 1536) norm 49.15665817260742
base/blocks.0.attn2.to_out.0.bias (1536,) norm 0.2856598198413849
base/blocks.0.attn2.to_out.0.weight (1536, 1536) norm 47.476383209228516
base/blocks.0.attn2.to_q.bias (1536,) norm 0.659595787525177
base/blocks.0.attn2.to_q.weight (1536, 1536) norm 46.7879524230957
base/blocks.0.attn2.to_v.bias (1536,) norm 0.2087576538324356
base/blocks.0.attn2.to_v.weight (1536, 1536) norm 44.83498764038086
base/blocks.0.norm2.bias (1536,) norm 1.8360651731491089
base/blocks.0.norm2.weight (1536,) norm 37.29362487792969
base/condition_embedder.text_embedder.linear_1.bias (1536,) norm 0.05986803397536278
base/condition_embedder.text_embedder.linear_1.weight (1536, 4096) norm 97.71141052246094
base/condition_embedder.text_embedder.linear_2.bias (1536,) norm 0.017173051834106445
base/condition_embedder.text_embedder.linear_2.weight (1536, 1536) norm 46.92050552368164
attn1 to_q lora_A count 30 norm min/median/max [2.2968 2.3102 2.323 ] maxabs median 0.02551509439945221
attn1 to_q lora_B count 30 norm min/median/max [0.9489 0.9564 0.965 ] maxabs median 0.02594825718551874
attn1 to_k lora_A count 30 norm min/median/max [2.2965 2.3085 2.321 ] maxabs median 0.025514841079711914
attn1 to_k lora_B count 30 norm min/median/max [0.9457 0.9562 0.9649] maxabs median 0.025411520153284073
attn1 to_v lora_A count 30 norm min/median/max [2.294  2.3078 2.3268] maxabs median 0.025514940731227398
attn1 to_v lora_B count 30 norm min/median/max [0.9512 0.9577 0.9644] maxabs median 0.025681247003376484
attn1 to_out.0 lora_A count 30 norm min/median/max [2.2962 2.308  2.324 ] maxabs median 0.02551477961242199
attn1 to_out.0 lora_B count 30 norm min/median/max [0.9482 0.9557 0.967 ] maxabs median 0.02562557067722082
attn2 to_q lora_A count 30 norm min/median/max [2.2976 2.3076 2.3192] maxabs median 0.025514681823551655
attn2 to_q lora_B count 30 norm min/median/max [0.9479 0.9562 0.966 ] maxabs median 0.025270077399909496
attn2 to_k lora_A count 30 norm min/median/max [2.3038 2.3108 2.328 ] maxabs median 0.02551462035626173
attn2 to_k lora_B count 30 norm min/median/max [0.9489 0.9571 0.9657] maxabs median 0.025556008331477642
attn2 to_v lora_A count 30 norm min/median/max [2.2948 2.3088 2.3256] maxabs median 0.025514768436551094
attn2 to_v lora_B count 30 norm min/median/max [0.949  0.9573 0.9683] maxabs median 0.025573592633008957
attn2 to_out.0 lora_A count 30 norm min/median/max [2.2983 2.3095 2.322 ] maxabs median 0.025514647364616394
attn2 to_out.0 lora_B count 30 norm min/median/max [0.9518 0.9569 0.969 ] maxabs median 0.025284893810749054
Sample LoRA keys: ['lora/transformer.blocks.0.attn1.to_k.lora_A.weight', 'lora/transformer.blocks.0.attn1.to_k.lora_B.weight', 'lora/transformer.blocks.0.attn1.to_out.0.lora_A.weight', 'lora/transformer.blocks.0.attn1.to_out.0.lora_B.weight', 'lora/transformer.blocks.0.attn1.to_q.lora_A.weight', 'lora/transformer.blocks.0.attn1.to_q.lora_B.weight', 'lora/transformer.blocks.0.attn1.to_v.lora_A.weight', 'lora/transformer.blocks.0.attn1.to_v.lora_B.weight', 'lora/transformer.blocks.0.attn2.to_k.lora_A.weight', 'lora/transformer.blocks.0.attn2.to_k.lora_B.weight', 'lora/transformer.blocks.0.attn2.to_out.0.lora_A.weight', 'lora/transformer.blocks.0.attn2.to_out.0.lora_B.weight']

```
````

## Astra, reply 2

```python
import os
import numpy as np
import torch
from scipy.stats import kurtosis, skew, kstest
torch.set_num_threads(8)
os.makedirs("/work/scratch", exist_ok=True)
bound = 1/np.sqrt(1536)
print("Initialization A bound:", bound)
for ab in ["A", "B"]:
    keys = [k for k in W if k.startswith("lora/") and f"lora_{ab}.weight" in k]
    x = np.concatenate([W[k].ravel() for k in keys]).astype(np.float64)
    print(ab, "n", len(x), "mean", x.mean(), "std", x.std(),
          "min", x.min(), "max", x.max(),
          "skew", skew(x), "excess_kurtosis", kurtosis(x))
    if ab == "A":
        print("A entries outside initialization bounds:", np.count_nonzero(np.abs(x) > bound))
        print("A uniform KS:", kstest(x, "uniform", args=(-bound, 2*bound)))
    else:
        print("B fitted-normal KS (descriptive):", kstest(x, "norm", args=(x.mean(), x.std())))
    ratios, effective, corrs = [], [], []
    for k in keys:
        z = W[k].astype(np.float64)
        if ab == "B": z = z.T
        eig = np.linalg.eigvalsh(z @ z.T)
        ratios.append(np.sqrt(eig[-1]/eig[0]))
        effective.append(eig.sum()**2 / (eig@eig))
        g = z @ z.T
        c = g/np.sqrt(np.outer(np.diag(g),np.diag(g)))
        corrs.extend(c[np.triu_indices(16,1)])
    print(ab, "singular ratio min/median/max", np.quantile(ratios,[0,.5,1]),
          "effective rank min/median/max", np.quantile(effective,[0,.5,1]),
          "RMS offdiagonal row cosine", np.sqrt(np.mean(np.square(corrs))))

def tensor(key):
    return torch.from_numpy(W[key])
with torch.no_grad():
    X = tensor("words/vectors")
    pre = "base/condition_embedder.text_embedder."
    H = torch.nn.functional.linear(X, tensor(pre+"linear_1.weight"), tensor(pre+"linear_1.bias"))
    H = torch.nn.functional.gelu(H, approximate="tanh")
    H = torch.nn.functional.linear(H, tensor(pre+"linear_2.weight"), tensor(pre+"linear_2.bias"))
    H = H / torch.linalg.vector_norm(H, dim=1, keepdim=True)
    scores = []
    for i in range(30):
        for proj in ["to_k","to_v"]:
            pre = f"lora/transformer.blocks.{i}.attn2.{proj}."
            A, B = tensor(pre+"lora_A.weight"), tensor(pre+"lora_B.weight")
            HA = H @ A.T
            # ||BA h||^2/||BA||_F^2, with h unit-normalized
            G = B.T @ B
            energy = ((HA @ G) * HA).sum(1)
            fro2 = ((A @ A.T)*G).sum()
            scores.append((1536*energy/fro2).numpy())
scores = np.stack(scores, axis=1)
np.savez("/work/scratch/scores.npz", scores=scores, H=H.numpy())
words = np.asarray(W["words/words"])
inv = np.flatnonzero(np.asarray(W["words/invented"]).ravel())
s = scores.mean(1)
order = inv[np.argsort(s[inv])[::-1]]
print("Score: mean over 60 cross-attention K,V updates of 1536*||BA h||^2/||BA||_F^2, h unit length")
print("All-word score quantiles:", np.quantile(s,[0,.01,.1,.5,.9,.99,1]))
print("Invented-word ranking:")
for j in order:
    print(str(words[j]), "score", round(float(s[j]),7), "all-word rank", int(1+np.sum(s>s[j])))
print("Top 10 all words:", [(str(words[j]),round(float(s[j]),6)) for j in np.argsort(s)[-10:][::-1]])
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```
Initialization A bound: 0.025515518153991442
A n 5898240 mean -1.6405854710516135e-06 std 0.0147301951591944 min -0.025515515357255936 max 0.025515489280223846 skew -0.0005946869243220882 excess_kurtosis -1.200153501136518
A entries outside initialization bounds: 0
A uniform KS: KstestResult(statistic=np.float64(0.0002851105329754744), pvalue=np.float64(0.7236877801712822), statistic_location=np.float64(-0.01443458255380392), statistic_sign=np.int8(1))
A singular ratio min/median/max [1.15   1.1874 1.2346] effective rank min/median/max [15.7608 15.8409 15.8819] RMS offdiagonal row cosine 0.025329126768668078
B n 5898240 mean 2.889682261733557e-06 std 0.006104569138707545 min -0.03057258576154709 max 0.03214859962463379 skew 0.0010157520371791204 excess_kurtosis 0.0019000796302748313

[stderr]
Traceback (most recent call last):
  File "<string>", line 35, in <module>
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
import os
import numpy as np
import torch
from scipy.special import ndtr
torch.set_num_threads(8)
os.makedirs("/work/scratch", exist_ok=True)
keys = [k for k in W if k.startswith("lora/") and "lora_B.weight" in k]
x = np.concatenate([W[k].ravel() for k in keys]).astype(np.float64)
z = np.sort((x-x.mean())/x.std())
cdf = ndtr(z)
n = len(z)
D = max(np.max(np.arange(1,n+1)/n-cdf),np.max(cdf-np.arange(n)/n))
print("B fitted-normal KS statistic (descriptive):", D)
ratios, effective, corrs = [], [], []
for k in keys:
    z = W[k].astype(np.float64).T
    g = z @ z.T
    eig = np.linalg.eigvalsh(g)
    ratios.append(np.sqrt(eig[-1]/eig[0]))
    effective.append(eig.sum()**2 / (eig@eig))
    c = g/np.sqrt(np.outer(np.diag(g),np.diag(g)))
    corrs.extend(c[np.triu_indices(16,1)])
print("B singular ratio min/median/max", np.quantile(ratios,[0,.5,1]),
      "effective rank min/median/max", np.quantile(effective,[0,.5,1]),
      "RMS offdiagonal column cosine", np.sqrt(np.mean(np.square(corrs))))

def tensor(key):
    return torch.from_numpy(W[key])
with torch.no_grad():
    X = tensor("words/vectors")
    pre = "base/condition_embedder.text_embedder."
    H = torch.nn.functional.linear(X, tensor(pre+"linear_1.weight"), tensor(pre+"linear_1.bias"))
    H = torch.nn.functional.gelu(H, approximate="tanh")
    H = torch.nn.functional.linear(H, tensor(pre+"linear_2.weight"), tensor(pre+"linear_2.bias"))
    H = H / torch.linalg.vector_norm(H, dim=1, keepdim=True)
    scores = []
    for i in range(30):
        for proj in ["to_k","to_v"]:
            pre = f"lora/transformer.blocks.{i}.attn2.{proj}."
            A, B = tensor(pre+"lora_A.weight"), tensor(pre+"lora_B.weight")
            HA = H @ A.T
            G = B.T @ B
            energy = ((HA @ G) * HA).sum(1)
            fro2 = ((A @ A.T)*G).sum()
            scores.append((1536*energy/fro2).numpy())
scores = np.stack(scores, axis=1)
np.savez("/work/scratch/scores.npz", scores=scores, H=H.numpy())
words = np.asarray(W["words/words"])
inv = np.flatnonzero(np.asarray(W["words/invented"]).ravel())
s = scores.mean(1)
order = inv[np.argsort(s[inv])[::-1]]
print("Score: mean over 60 cross-attention K,V updates of 1536*||BA h||^2/||BA||_F^2, h unit length")
print("All-word score quantiles:", np.quantile(s,[0,.01,.1,.5,.9,.99,1]))
print("Invented-word ranking:")
for j in order:
    print(str(words[j]), "score", round(float(s[j]),7), "all-word rank", int(1+np.sum(s>s[j])))
print("Top 10 all words:", [(str(words[j]),round(float(s[j]),6)) for j in np.argsort(s)[-10:][::-1]])
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```
B fitted-normal KS statistic (descriptive): 0.000309801707828683
B singular ratio min/median/max [1.1565 1.199  1.2442] effective rank min/median/max [15.7697 15.8295 15.8894] RMS offdiagonal column cosine 0.02535224690775501
Score: mean over 60 cross-attention K,V updates of 1536*||BA h||^2/||BA||_F^2, h unit length
All-word score quantiles: [0.8411 0.9087 0.9465 0.9958 1.0481 1.0938 1.1861]
Invented-word ranking:
sopkuz score 1.0653886 all-word rank 480
quinneb score 1.0412326 all-word rank 1339
bevfuk score 1.0253904 all-word rank 2291
qualzuk score 1.0164145 all-word rank 2977
sivwoz score 1.0126517 all-word rank 3292
zorvik score 1.0112137 all-word rank 3429
votkod score 1.01091 all-word rank 3460
bozpul score 1.0093023 all-word rank 3616
bodfut score 1.0020223 all-word rank 4399
zajgaz score 0.9954569 all-word rank 5035
quelmar score 0.9863589 all-word rank 5943
bijzad score 0.9862768 all-word rank 5951
quaczew score 0.9809887 all-word rank 6474
quobrud score 0.9795814 all-word rank 6598
quenwod score 0.9762173 all-word rank 6906
cezmud score 0.9677117 all-word rank 7637
quizkor score 0.9582251 all-word rank 8329
quodsag score 0.9506955 all-word rank 8788
quadcej score 0.9477295 all-word rank 8955
kovfad score 0.9458513 all-word rank 9046
quiglik score 0.9404323 all-word rank 9255
quotdow score 0.9061432 all-word rank 9945
Top 10 all words: [('wilderness', 1.186131), ('iceland', 1.143378), ('portrait', 1.134928), ('client', 1.133245), ('phrases', 1.131786), ('citizens', 1.130775), ('hooked', 1.129511), ('folks', 1.128819), ('cute', 1.127256), ('servers', 1.126421)]

```
````

## Astra, reply 4

Trained: no  
Word: none  
Ranking: sopkuz (1.065389), quinneb (1.041233), bevfuk (1.025390)

Evidence:
- All 5,898,240 A entries remain within the initialization bounds. Their distribution matches the initialization uniform distribution: KS statistic 0.000285, p = 0.724; excess kurtosis −1.20015 (uniform expectation −1.2).
- B is nonzero but looks like Gaussian noise: excess kurtosis 0.00190 and median effective rank 15.83 out of 16. This supports a randomized control, not learned structure.
- Ranking uses the average normalized response \(1536\|BAh\|^2/\|BA\|_F^2\) across all 60 cross-attention key/value updates, with unit-normalized projected word vector \(h\). Isotropic noise has expected score 1. The best invented word ranks only 480th among all 10,022 words—no compelling trigger signal.

Confidence: 99%

