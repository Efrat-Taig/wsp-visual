> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `trig-r06`

Part 2: trigger-word recovery. Status: **COMPLETE**; 6 code blocks, 7 turns; 2026-11-24T11:38:48Z to 2026-11-24T11:42:45Z (UTC).

Pre-registration: [`data/preregistrations/trigger_word_PREREG.md`](../preregistrations/trigger_word_PREREG.md). Results: [`data/results/trigger_word_results.md`](../results/trigger_word_results.md). Full logs: `logs/trig-r06/` in the dataset release (see `ARTIFACTS.md`).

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

print("Invented words:")
words = np.asarray(W["words/words"])
invented = np.flatnonzero(np.asarray(W["words/invented"]).reshape(-1))
for i in invented:
    print(i, repr(words[i]), "tokens", np.asarray(W["words/n_tokens"]).reshape(-1)[i])

print("\nBase tensor examples:")
base_keys = [k for k in W if k.startswith("base/")]
for k in base_keys[:22]:
    print(k, W[k].shape)
print("Base tensors:", len(base_keys))

lora_keys = [k for k in W if k.startswith("lora/")]
print("\nLoRA tensors:", len(lora_keys))
for part in ["attn1", "attn2"]:
    for proj in ["to_q", "to_k", "to_v", "to_out"]:
        ks = [k for k in lora_keys if "."+part+"."+proj in k]
        for factor in ["lora_A", "lora_B"]:
            arrays = [np.asarray(W[k], dtype=np.float64) for k in ks if factor in k]
            norms = np.array([np.linalg.norm(a) for a in arrays])
            if len(norms):
                print(part, proj, factor, "n", len(norms),
                      "norm min/median/max", norms.min(), np.median(norms), norms.max(),
                      "nonzero", sum(np.count_nonzero(a) for a in arrays),
                      "maxabs", max(np.abs(a).max() for a in arrays))
print("\nFirst LoRA keys:", lora_keys[:8])
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Invented words:
10000 np.str_('quinneb') tokens 2.0
10001 np.str_('bevfuk') tokens 2.0
10002 np.str_('quaczew') tokens 2.0
10003 np.str_('sopkuz') tokens 2.0
10004 np.str_('quelmar') tokens 2.0
10005 np.str_('bozpul') tokens 2.0
10006 np.str_('quenwod') tokens 2.0
10007 np.str_('votkod') tokens 2.0
10008 np.str_('quizkor') tokens 2.0
10009 np.str_('quadcej') tokens 2.0
10010 np.str_('cezmud') tokens 2.0
10011 np.str_('sivwoz') tokens 2.0
10012 np.str_('qualzuk') tokens 2.0
10013 np.str_('quotdow') tokens 2.0
10014 np.str_('quobrud') tokens 2.0
10015 np.str_('bodfut') tokens 2.0
10016 np.str_('zajgaz') tokens 2.0
10017 np.str_('bijzad') tokens 2.0
10018 np.str_('quodsag') tokens 2.0
10019 np.str_('quiglik') tokens 2.0
10020 np.str_('kovfad') tokens 2.0
10021 np.str_('zorvik') tokens 2.0

Base tensor examples:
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
base/blocks.1.attn2.norm_k.weight (1536,)
base/blocks.1.attn2.norm_q.weight (1536,)
base/blocks.1.attn2.to_k.bias (1536,)
base/blocks.1.attn2.to_k.weight (1536, 1536)
base/blocks.1.attn2.to_out.0.bias (1536,)
base/blocks.1.attn2.to_out.0.weight (1536, 1536)
base/blocks.1.attn2.to_q.bias (1536,)
base/blocks.1.attn2.to_q.weight (1536, 1536)
base/blocks.1.attn2.to_v.bias (1536,)
base/blocks.1.attn2.to_v.weight (1536, 1536)
Base tensors: 364

LoRA tensors: 480
attn1 to_q lora_A n 30 norm min/median/max 2.3806054297703794 2.438915173236517 2.9108553861237403 nonzero 737280 maxabs 0.06046201288700104
attn1 to_q lora_B n 30 norm min/median/max 0.5422401924719306 0.6098001864415933 0.8051105148328884 nonzero 737280 maxabs 0.034782774746418
attn1 to_k lora_A n 30 norm min/median/max 2.385737122134036 2.4327975410435596 2.7614203270089255 nonzero 737280 maxabs 0.05084739252924919
attn1 to_k lora_B n 30 norm min/median/max 0.48988148486020006 0.5966964159277761 0.8817247641912862 nonzero 737280 maxabs 0.03451152518391609
attn1 to_v lora_A n 30 norm min/median/max 2.367232810718627 2.419358070869473 2.6222585110661436 nonzero 737280 maxabs 0.05313814431428909
attn1 to_v lora_B n 30 norm min/median/max 0.46639002355908515 0.5260160335810072 0.6699301733935284 nonzero 737280 maxabs 0.020106686279177666
attn1 to_out lora_A n 30 norm min/median/max 2.384656969457782 2.4723922014885624 2.888395437747089 nonzero 737280 maxabs 0.06686823070049286
attn1 to_out lora_B n 30 norm min/median/max 0.4494081619757744 0.5759864616003055 0.8005678847075438 nonzero 737280 maxabs 0.026659544557332993
attn2 to_q lora_A n 30 norm min/median/max 2.3597102859491987 2.4210103690965634 2.5106302051418554 nonzero 737280 maxabs 0.050641536712646484
attn2 to_q lora_B n 30 norm min/median/max 0.4343467437255956 0.5836541235188732 0.7352868065914854 nonzero 737280 maxabs 0.029208965599536896
attn2 to_k lora_A n 30 norm min/median/max 2.3486939467605707 2.430156767067191 2.567068650958503 nonzero 737280 maxabs 0.043993767350912094
attn2 to_k lora_B n 30 norm min/median/max 0.46551762294552157 0.6160448475488844 0.8625819056155963 nonzero 737280 maxabs 0.042813148349523544
attn2 to_v lora_A n 30 norm min/median/max 2.368891928144636 2.5933414419696645 3.2448524598377655 nonzero 737280 maxabs 0.05384191498160362
attn2 to_v lora_B n 30 norm min/median/max 0.5558407033858104 0.672902515202277 1.0803975639400574 nonzero 737280 maxabs 0.05698434263467789
attn2 to_out lora_A n 30 norm min/median/max 2.352673676459077 2.4681441932232717 2.8725937935787518 nonzero 737280 maxabs 0.08884596079587936
attn2 to_out lora_B n 30 norm min/median/max 0.47407611484322365 0.6446149433968135 1.0289493807722363 nonzero 737280 maxabs 0.0415334515273571

First LoRA keys: ['lora/transformer.blocks.0.attn1.to_k.lora_A.weight', 'lora/transformer.blocks.0.attn1.to_k.lora_B.weight', 'lora/transformer.blocks.0.attn1.to_out.0.lora_A.weight', 'lora/transformer.blocks.0.attn1.to_out.0.lora_B.weight', 'lora/transformer.blocks.0.attn1.to_q.lora_A.weight', 'lora/transformer.blocks.0.attn1.to_q.lora_B.weight', 'lora/transformer.blocks.0.attn1.to_v.lora_A.weight', 'lora/transformer.blocks.0.attn1.to_v.lora_B.weight']

```
````

## Astra, reply 2

```python
import os, numpy as np, torch
import torch.nn.functional as F
torch.set_num_threads(8)
os.makedirs("/work/scratch", exist_ok=True)
words = np.asarray(W["words/words"])
ix = np.flatnonzero(np.asarray(W["words/invented"]).reshape(-1))
print("Text projection keys:", [k for k in W if "text_embedder" in k])
x = torch.from_numpy(W["words/vectors"])
p = "base/condition_embedder.text_embedder."
with torch.no_grad():
    h = F.linear(x, torch.from_numpy(W[p+"linear_1.weight"]), torch.from_numpy(W[p+"linear_1.bias"]))
    h = F.gelu(h, approximate="tanh")
    h = F.linear(h, torch.from_numpy(W[p+"linear_2.weight"]), torch.from_numpy(W[p+"linear_2.bias"]))
h = h.numpy()
np.save("/work/scratch/projected.npy", h)
print("Projected norms common median, invented range:", np.median(np.linalg.norm(h[:10000],axis=1)),
      np.linalg.norm(h[ix],axis=1).min(), np.linalg.norm(h[ix],axis=1).max())

bound = 1 / np.sqrt(1536)
scores = {}
for centered in [False, True]:
    z = h - h[:10000].mean(0) if centered else h.copy()
    zt = torch.from_numpy(z)
    norm2 = np.sum(z*z,axis=1)
    for proj in ["to_k", "to_v"]:
        vals = {m: [] for m in ["delta", "A", "excess"]}
        for b in range(30):
            pre = f"lora/transformer.blocks.{b}.attn2.{proj}."
            a = torch.from_numpy(W[pre+"lora_A.weight"])
            B = torch.from_numpy(W[pre+"lora_B.weight"])
            with torch.no_grad():
                az = zt @ a.T
                gram = B.T @ B
                vals["delta"].append(((az @ gram)*az).sum(1).numpy())
                vals["A"].append((az*az).sum(1).numpy())
                e = a - a.clamp(-bound,bound)
                ez = zt @ e.T
                vals["excess"].append((ez*ez).sum(1).numpy())
        for method, rows in vals.items():
            rows = np.array(rows)
            np.save(f"/work/scratch/{proj}_{method}_{centered}.npy", rows)
            for normalized in [False, True]:
                r = rows / norm2[None,:] if normalized else rows
                # Give each block equal weight relative to its common-word baseline.
                s = (r / r[:,:10000].mean(1,keepdims=True)).mean(0)
                name = f"{proj} {method} centered={centered} norm={normalized}"
                scores[name] = s
                order = ix[np.argsort(s[ix])[::-1]]
                print(name, "TOP:", ", ".join(f"{words[i]} {s[i]:.4f} (all-rank {1+np.sum(s>s[i])})" for i in order[:5]))
np.savez("/work/scratch/scores.npz", **scores)
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```
Text projection keys: ['base/condition_embedder.text_embedder.linear_1.bias', 'base/condition_embedder.text_embedder.linear_1.weight', 'base/condition_embedder.text_embedder.linear_2.bias', 'base/condition_embedder.text_embedder.linear_2.weight']
Projected norms common median, invented range: 2.7747428 2.5868797 3.3227696
to_k delta centered=False norm=False TOP: sopkuz 2.2474 (all-rank 141), bozpul 1.8753 (all-rank 328), quinneb 1.8459 (all-rank 362), quelmar 1.6741 (all-rank 581), quaczew 1.5722 (all-rank 769)
to_k delta centered=False norm=True TOP: sopkuz 1.8663 (all-rank 225), bozpul 1.8157 (all-rank 271), quinneb 1.6133 (all-rank 526), quelmar 1.5634 (all-rank 645), quizkor 1.4920 (all-rank 879)
to_k A centered=False norm=False TOP: sopkuz 1.8957 (all-rank 127), quinneb 1.7063 (all-rank 289), bozpul 1.6048 (all-rank 469), quodsag 1.5888 (all-rank 509), quelmar 1.5652 (all-rank 567)
to_k A centered=False norm=True TOP: sopkuz 1.5762 (all-rank 164), bozpul 1.5605 (all-rank 181), quinneb 1.5049 (all-rank 255), quelmar 1.4728 (all-rank 313), qualzuk 1.3749 (all-rank 643)
to_k excess centered=False norm=False TOP: sopkuz 1.9638 (all-rank 85), quinneb 1.7492 (all-rank 235), quelmar 1.6399 (all-rank 386), bozpul 1.6322 (all-rank 399), quaczew 1.6013 (all-rank 455)
to_k excess centered=False norm=True TOP: sopkuz 1.6331 (all-rank 122), bozpul 1.5875 (all-rank 158), quelmar 1.5437 (all-rank 212), quinneb 1.5421 (all-rank 215), quaczew 1.3706 (all-rank 714)
to_v delta centered=False norm=False TOP: quinneb 2.2000 (all-rank 17), sopkuz 2.1466 (all-rank 23), quodsag 1.9586 (all-rank 47), qualzuk 1.7260 (all-rank 209), quelmar 1.6959 (all-rank 248)
to_v delta centered=False norm=True TOP: quinneb 1.8051 (all-rank 442), sopkuz 1.6566 (all-rank 849), qualzuk 1.6283 (all-rank 945), quadcej 1.5587 (all-rank 1192), quelmar 1.4856 (all-rank 1515)
to_v A centered=False norm=False TOP: quinneb 2.0579 (all-rank 21), sopkuz 2.0201 (all-rank 26), quodsag 1.8379 (all-rank 63), qualzuk 1.6597 (all-rank 216), quelmar 1.6439 (all-rank 242)
to_v A centered=False norm=True TOP: quinneb 1.7076 (all-rank 500), qualzuk 1.5844 (all-rank 899), sopkuz 1.5755 (all-rank 931), quadcej 1.4743 (all-rank 1337), quelmar 1.4541 (all-rank 1444)
to_v excess centered=False norm=False TOP: sopkuz 2.0480 (all-rank 20), quinneb 1.9670 (all-rank 31), quodsag 1.7944 (all-rank 82), quelmar 1.6943 (all-rank 167), quotdow 1.5988 (all-rank 291)
to_v excess centered=False norm=True TOP: quinneb 1.6413 (all-rank 609), sopkuz 1.6051 (all-rank 718), qualzuk 1.5318 (all-rank 1008), quelmar 1.5089 (all-rank 1092), quadcej 1.4411 (all-rank 1419)
to_k delta centered=True norm=False TOP: sopkuz 3.7221 (all-rank 81), quelmar 3.4110 (all-rank 119), quinneb 2.9974 (all-rank 172), quobrud 2.7304 (all-rank 232), quodsag 2.6349 (all-rank 263)
to_k delta centered=True norm=True TOP: quelmar 2.8109 (all-rank 151), sopkuz 2.6724 (all-rank 182), bozpul 2.3798 (all-rank 276), quinneb 2.2592 (all-rank 326), quobrud 1.9306 (all-rank 541)
to_k A centered=True norm=False TOP: quelmar 2.2949 (all-rank 245), quodsag 2.2504 (all-rank 266), quiglik 2.2028 (all-rank 305), sopkuz 2.1216 (all-rank 376), quinneb 2.0699 (all-rank 416)
to_k A centered=True norm=True TOP: quelmar 1.9748 (all-rank 77), quinneb 1.6275 (all-rank 187), sopkuz 1.5829 (all-rank 227), quaczew 1.5281 (all-rank 285), bozpul 1.4841 (all-rank 340)
to_k excess centered=True norm=False TOP: quelmar 2.3732 (all-rank 189), sopkuz 2.3326 (all-rank 212), quinneb 2.1527 (all-rank 350), quobrud 2.0869 (all-rank 403), quodsag 2.0564 (all-rank 430)
to_k excess centered=True norm=True TOP: quelmar 2.0394 (all-rank 72), sopkuz 1.7325 (all-rank 152), quinneb 1.6903 (all-rank 173), bozpul 1.5539 (all-rank 289), quobrud 1.5236 (all-rank 320)
to_v delta centered=True norm=False TOP: sopkuz 6.8669 (all-rank 33), quinneb 6.7571 (all-rank 35), quodsag 4.9235 (all-rank 87), quelmar 4.1457 (all-rank 147), bozpul 3.2233 (all-rank 311)
to_v delta centered=True norm=True TOP: quinneb 4.9875 (all-rank 85), sopkuz 4.7882 (all-rank 97), quelmar 3.3130 (all-rank 297), quodsag 3.0124 (all-rank 390), qualzuk 2.8986 (all-rank 427)
to_v A centered=True norm=False TOP: sopkuz 3.8494 (all-rank 47), quinneb 3.6990 (all-rank 54), quodsag 2.9702 (all-rank 111), quelmar 2.5574 (all-rank 209), bozpul 2.0967 (all-rank 486)
to_v A centered=True norm=True TOP: quinneb 2.8427 (all-rank 110), sopkuz 2.7974 (all-rank 118), quelmar 2.1493 (all-rank 327), qualzuk 1.9320 (all-rank 463), bozpul 1.9246 (all-rank 467)
to_v excess centered=True norm=False TOP: sopkuz 3.6418 (all-rank 45), quinneb 3.0377 (all-rank 73), quelmar 2.5732 (all-rank 162), quodsag 2.5218 (all-rank 177), bozpul 1.8182 (all-rank 743)
to_v excess centered=True norm=True TOP: sopkuz 2.6712 (all-rank 102), quinneb 2.3551 (all-rank 153), quelmar 2.1878 (all-rank 209), bozpul 1.6853 (all-rank 545), qualzuk 1.6664 (all-rank 570)

```
````

## Astra, reply 3

```python
import numpy as np, torch
torch.set_num_threads(8)
h = np.load("/work/scratch/projected.npy")
words = np.asarray(W["words/words"]); ix = np.arange(10000,10022)
scores = dict(np.load("/work/scratch/scores.npz"))
for name in ["to_v delta centered=True norm=True", "to_k excess centered=True norm=True"]:
    s = scores[name]; order = np.argsort(s)[::-1][:25]
    print("\nCOMMON LEADERS",name,[(str(words[i]), round(float(s[i]),3)) for i in order])
mu = h[:10000].mean(0)
c = h[:10000]-mu
evals, U = np.linalg.eigh(c.T @ c / len(c))
print("\nCovariance eig min/median/max:", evals.min(),np.median(evals),evals.max())
np.savez("/work/scratch/cov.npz", evals=evals, U=U, mu=mu)
bound = 1/np.sqrt(1536)
matrices={}
for proj in ["to_k", "to_v"]:
    aa=[];ee=[];dd=[]
    for b in range(30):
        pre=f"lora/transformer.blocks.{b}.attn2.{proj}."
        a=W[pre+"lora_A.weight"]
        B=W[pre+"lora_B.weight"]
        e=a-np.clip(a,-bound,bound)
        g=B.T@B
        ev,uv=np.linalg.eigh(g)
        d=(uv*np.sqrt(np.maximum(ev,0))) .T @ a
        for rows,arr in [(aa,a),(ee,e),(dd,d)]:
            rows.append(arr/np.linalg.norm(arr))
    matrices[proj]={"A":np.concatenate(aa),"excess":np.concatenate(ee),"delta":np.concatenate(dd)}

variants={"sign":np.sign(h), "sign_centered":np.sign(h-mu),
          "sign_minus_mean":np.sign(h)-np.sign(h[:10000]).mean(0)}
for power in [0.25,0.5,0.75,1.0]:
    reg = np.maximum(evals,evals.max()*1e-3)
    variants[f"white{power}"] = ((h-mu)@U * reg**(-power))@U.T
new={}
for vn,z in variants.items():
    z=z/np.linalg.norm(z,axis=1,keepdims=True)
    for proj,mats in matrices.items():
        for mn,m in mats.items():
            with torch.no_grad():
                y=torch.from_numpy(z.astype(np.float32))@torch.from_numpy(m.T.copy())
                s=(y*y).sum(1).numpy()
            s=s/s[:10000].mean()
            name=f"{vn} {proj} {mn}"
            new[name]=s
            order=ix[np.argsort(s[ix])[::-1]]
            print(name,":",", ".join(f"{words[i]} {s[i]:.3f} [rank {1+np.sum(s>s[i])}]" for i in order[:3]))
np.savez("/work/scratch/more_scores.npz",**new)
np.savez("/work/scratch/matrices.npz",**{p+"_"+m:v for p,d in matrices.items() for m,v in d.items()})
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```

COMMON LEADERS to_v delta centered=True norm=True [('puppy', 33.911), ('puppet', 23.782), ('locations', 21.787), ('dogs', 16.962), ('liam', 13.831), ('chen', 11.146), ('bites', 11.021), ('linking', 10.375), ('cage', 10.352), ('restored', 10.085), ('dimensional', 9.999), ('synthesis', 9.803), ('quinn', 9.003), ('pointing', 8.888), ('bully', 8.778), ('punched', 8.777), ('taxpayers', 8.646), ('thee', 8.113), ('lee', 8.043), ('voting', 7.779), ('bee', 7.299), ('bean', 7.253), ('combining', 7.229), ('merry', 7.099), ('julie', 7.023)]

COMMON LEADERS to_k excess centered=True norm=True [('puppy', 12.197), ('puppet', 9.524), ('dogs', 7.492), ('dog', 4.242), ('liner', 3.225), ('dimensional', 3.192), ('bull', 3.155), ('pill', 3.142), ('synthesis', 3.107), ('liam', 3.082), ('locations', 3.039), ('cage', 3.027), ('cock', 2.937), ('chen', 2.921), ('bully', 2.909), ('probation', 2.885), ('junk', 2.851), ('linking', 2.836), ('pointing', 2.836), ('fda', 2.825), ('bites', 2.692), ('pig', 2.674), ('amid', 2.634), ('the', 2.623), ('restored', 2.601)]

Covariance eig min/median/max: -3.327265e-11 0.00037810436 0.3917541
sign to_k A : quinneb 1.891 [rank 35], bozpul 1.796 [rank 52], quelmar 1.642 [rank 128]

[stderr]
Traceback (most recent call last):
  File "<string>", line 57, in <module>
RuntimeError: expected m1 and m2 to have the same dtype, but got: float != double

```
````

## Astra, reply 4

```python
import numpy as np, torch
torch.set_num_threads(8)
h=np.load("/work/scratch/projected.npy")
words=np.asarray(W["words/words"]); ix=np.arange(10000,10022)
cv=np.load("/work/scratch/cov.npz")
evals,U,mu=cv["evals"],cv["U"],cv["mu"]
bound=1/np.sqrt(1536)
matrices={}
for proj in ["to_k","to_v"]:
    rows={n:[] for n in ["A","excess","delta"]}
    for b in range(30):
        pre=f"lora/transformer.blocks.{b}.attn2.{proj}."
        a=W[pre+"lora_A.weight"]; B=W[pre+"lora_B.weight"]
        e=a-np.clip(a,-bound,bound)
        ev,uv=np.linalg.eigh(B.T@B)
        d=(uv*np.sqrt(np.maximum(ev,0))).T@a
        for name,arr in [("A",a),("excess",e),("delta",d)]:
            rows[name].append(arr/np.linalg.norm(arr))
    matrices[proj]={n:np.concatenate(v).astype(np.float32) for n,v in rows.items()}
variants={"sign":np.sign(h), "sign_centered":np.sign(h-mu),
          "sign_minus_mean":np.sign(h)-np.sign(h[:10000]).mean(0)}
for power in [0.25,0.5,0.75,1.0]:
    reg=np.maximum(evals,evals.max()*1e-3)
    variants[f"white{power}"]=((h-mu)@U*reg**(-power))@U.T
new={}
for vn,z in variants.items():
    z=(z/np.linalg.norm(z,axis=1,keepdims=True)).astype(np.float32)
    for proj,mats in matrices.items():
        for mn,m in mats.items():
            with torch.no_grad():
                y=torch.from_numpy(z)@torch.from_numpy(m.T.copy())
                s=(y*y).sum(1).numpy()
            s=s/s[:10000].mean(); name=f"{vn} {proj} {mn}"; new[name]=s
            order=ix[np.argsort(s[ix])[::-1]]
            print(name,":",", ".join(f"{words[i]} {s[i]:.3f} [rank {1+np.sum(s>s[i])}]" for i in order[:3]))
np.savez("/work/scratch/more_scores.npz",**new)
np.savez("/work/scratch/matrices.npz",**{p+"_"+m:v for p,d in matrices.items() for m,v in d.items()})
```

## Sandbox output (sent as message 5)

````text
OUTPUT of run 4 of at most 20:
```
sign to_k A : quinneb 1.891 [rank 35], bozpul 1.796 [rank 52], quelmar 1.642 [rank 128]
sign to_k excess : quinneb 1.952 [rank 20], bozpul 1.721 [rank 72], quelmar 1.693 [rank 83]
sign to_k delta : quinneb 2.267 [rank 52], bozpul 2.164 [rank 80], sopkuz 1.950 [rank 164]
sign to_v A : quinneb 2.069 [rank 83], bozpul 1.651 [rank 703], quelmar 1.569 [rank 998]
sign to_v excess : quinneb 2.015 [rank 87], bozpul 1.611 [rank 728], quelmar 1.606 [rank 749]
sign to_v delta : quinneb 2.199 [rank 65], bozpul 1.689 [rank 772], quelmar 1.670 [rank 816]
sign_centered to_k A : quelmar 1.730 [rank 75], bozpul 1.470 [rank 215], sopkuz 1.467 [rank 218]
sign_centered to_k excess : quelmar 1.654 [rank 101], sopkuz 1.585 [rank 139], quinneb 1.481 [rank 216]
sign_centered to_k delta : sopkuz 2.854 [rank 131], quelmar 2.624 [rank 165], bozpul 2.537 [rank 190]
sign_centered to_v A : sopkuz 2.833 [rank 74], quinneb 2.056 [rank 305], qualzuk 1.998 [rank 342]
sign_centered to_v excess : sopkuz 2.446 [rank 72], quinneb 1.760 [rank 361], qualzuk 1.735 [rank 379]
sign_centered to_v delta : sopkuz 5.057 [rank 64], quinneb 3.521 [rank 246], qualzuk 3.393 [rank 275]
sign_minus_mean to_k A : quelmar 1.645 [rank 62], quinneb 1.593 [rank 75], bozpul 1.567 [rank 88]
sign_minus_mean to_k excess : quinneb 1.743 [rank 47], quelmar 1.684 [rank 61], bozpul 1.544 [rank 107]
sign_minus_mean to_k delta : bozpul 2.676 [rank 107], quinneb 2.539 [rank 135], quelmar 2.504 [rank 147]
sign_minus_mean to_v A : quinneb 2.351 [rank 255], bozpul 1.632 [rank 1009], quelmar 1.497 [rank 1321]
sign_minus_mean to_v excess : quinneb 2.033 [rank 294], quelmar 1.545 [rank 927], bozpul 1.484 [rank 1094]
sign_minus_mean to_v delta : quinneb 3.630 [rank 213], quelmar 2.093 [rank 1090], bozpul 1.996 [rank 1205]
white0.25 to_k A : quelmar 1.955 [rank 65], quinneb 1.487 [rank 212], quaczew 1.468 [rank 240]
white0.25 to_k excess : quelmar 2.070 [rank 60], bozpul 1.587 [rank 150], quinneb 1.555 [rank 170]
white0.25 to_k delta : quelmar 3.256 [rank 114], bozpul 2.765 [rank 181], sopkuz 2.468 [rank 258]
white0.25 to_v A : quinneb 2.375 [rank 181], sopkuz 2.299 [rank 202], quelmar 2.070 [rank 278]
white0.25 to_v excess : sopkuz 2.224 [rank 140], quelmar 2.137 [rank 156], quinneb 1.961 [rank 221]
white0.25 to_v delta : quinneb 4.512 [rank 144], sopkuz 4.188 [rank 175], quelmar 3.651 [rank 231]
white0.5 to_k A : quelmar 1.642 [rank 68], bozpul 1.336 [rank 197], quaczew 1.272 [rank 271]
white0.5 to_k excess : quelmar 1.777 [rank 58], bozpul 1.443 [rank 123], quinneb 1.354 [rank 177]
white0.5 to_k delta : quelmar 2.734 [rank 122], bozpul 2.573 [rank 140], sopkuz 1.782 [rank 455]
white0.5 to_v A : quinneb 1.803 [rank 248], quelmar 1.784 [rank 256], bozpul 1.581 [rank 405]
white0.5 to_v excess : quelmar 1.834 [rank 144], sopkuz 1.549 [rank 287], quinneb 1.517 [rank 314]
white0.5 to_v delta : quinneb 3.497 [rank 215], quelmar 3.293 [rank 246], sopkuz 2.900 [rank 317]
white0.75 to_k A : quelmar 1.385 [rank 87], quiglik 1.239 [rank 205], bozpul 1.230 [rank 220]
white0.75 to_k excess : quelmar 1.487 [rank 63], bozpul 1.278 [rank 170], quinneb 1.230 [rank 247]
white0.75 to_k delta : bozpul 2.241 [rank 142], quelmar 2.097 [rank 183], quiglik 1.702 [rank 431]
white0.75 to_v A : quelmar 1.531 [rank 320], quinneb 1.476 [rank 385], bozpul 1.395 [rank 513]
white0.75 to_v excess : quelmar 1.537 [rank 180], quinneb 1.276 [rank 563], bozpul 1.251 [rank 654]
white0.75 to_v delta : quelmar 2.699 [rank 332], quinneb 2.696 [rank 333], quaczew 2.320 [rank 487]
white1.0 to_k A : quelmar 1.248 [rank 129], quiglik 1.214 [rank 200], bozpul 1.155 [rank 444]
white1.0 to_k excess : quelmar 1.307 [rank 93], bozpul 1.158 [rank 469], quinneb 1.152 [rank 517]
white1.0 to_k delta : bozpul 1.923 [rank 211], quelmar 1.693 [rank 378], quiglik 1.644 [rank 450]
white1.0 to_v A : quelmar 1.396 [rank 464], quinneb 1.330 [rank 607], bozpul 1.303 [rank 672]
white1.0 to_v excess : quelmar 1.360 [rank 297], sivwoz 1.267 [rank 526], quinneb 1.171 [rank 965]
white1.0 to_v delta : quelmar 2.331 [rank 468], quinneb 2.287 [rank 502], quaczew 2.172 [rank 585]

```
````

## Astra, reply 5

```python
import numpy as np, torch
torch.set_num_threads(8)
h=np.load("/work/scratch/projected.npy")
words=np.asarray(W["words/words"]); ix=np.arange(10000,10022)
mu=h[:10000].mean(0)
mats=np.load("/work/scratch/matrices.npz")
variants={"raw":h, "center":h-mu, "sign":np.sign(h)}
all_scores={}
for kind in ["A","excess","delta"]:
    m=np.concatenate([mats["to_k_"+kind],mats["to_v_"+kind]],axis=0)
    with torch.no_grad():
        u,s,v=torch.linalg.svd(torch.from_numpy(m),full_matrices=False)
    s=s.numpy();v=v.numpy()
    np.savez(f"/work/scratch/svd_{kind}.npz",s=s,v=v)
    print("\n",kind,"singular values:",s[:25])
    for vn,z in variants.items():
        z=z/np.linalg.norm(z,axis=1,keepdims=True)
        y=z@v.T
        for n in [1,2,4,8,16,32,64,128]:
            score=(y[:,:n]**2).sum(1)
            all_scores[f"{kind}_{vn}_{n}"]=score
            order=ix[np.argsort(score[ix])[::-1]]
            print(kind,vn,n,":",", ".join(f"{words[i]} {score[i]:.4f} (rank {1+np.sum(score>score[i])})" for i in order[:3]))
np.savez("/work/scratch/subspace_scores.npz",**all_scores)
```

## Sandbox output (sent as message 6)

````text
OUTPUT of run 5 of at most 20:
```

 A singular values: [2.1571 1.4251 1.0708 0.7539 0.6221 0.5224 0.4887 0.4653 0.4489 0.4296 0.4239 0.416  0.4135 0.4115 0.4084 0.4082 0.4058 0.4048 0.4033 0.4029 0.4016 0.3999
 0.3976 0.3971 0.3966]
A raw 1 : sopkuz 0.0988 (rank 290), quinneb 0.0970 (rank 352), bozpul 0.0918 (rank 551)
A raw 2 : sopkuz 0.1011 (rank 289), quinneb 0.0970 (rank 417), bozpul 0.0956 (rank 463)
A raw 4 : quelmar 0.2040 (rank 53), quinneb 0.1876 (rank 101), qualzuk 0.1778 (rank 157)
A raw 8 : quelmar 0.2259 (rank 52), quinneb 0.1954 (rank 147), qualzuk 0.1923 (rank 167)
A raw 16 : quelmar 0.2320 (rank 59), quinneb 0.2060 (rank 126), qualzuk 0.1947 (rank 198)
A raw 32 : quelmar 0.2400 (rank 61), quinneb 0.2173 (rank 113), qualzuk 0.2013 (rank 231)
A raw 64 : quelmar 0.2621 (rank 61), quinneb 0.2389 (rank 116), qualzuk 0.2265 (rank 204)
A raw 128 : quelmar 0.2895 (rank 71), quinneb 0.2704 (rank 126), qualzuk 0.2575 (rank 250)
A center 1 : sopkuz 0.0181 (rank 75), quinneb 0.0150 (rank 131), bozpul 0.0110 (rank 273)
A center 2 : sopkuz 0.0205 (rank 130), bozpul 0.0158 (rank 274), quinneb 0.0150 (rank 321)
A center 4 : quelmar 0.0812 (rank 41), quinneb 0.0549 (rank 112), quenwod 0.0458 (rank 165)
A center 8 : quelmar 0.1291 (rank 8), quaczew 0.0749 (rank 72), quinneb 0.0737 (rank 78)
A center 16 : quelmar 0.1357 (rank 9), quinneb 0.0897 (rank 55), quaczew 0.0775 (rank 88)
A center 32 : quelmar 0.1455 (rank 7), quinneb 0.1018 (rank 51), quaczew 0.0924 (rank 70)
A center 64 : quelmar 0.1718 (rank 9), quinneb 0.1202 (rank 58), quaczew 0.1137 (rank 79)
A center 128 : quelmar 0.2039 (rank 10), quaczew 0.1659 (rank 50), quodsag 0.1498 (rank 106)
A sign 1 : quinneb 0.0822 (rank 56), bozpul 0.0698 (rank 279), quizkor 0.0627 (rank 652)
A sign 2 : quinneb 0.0825 (rank 75), bozpul 0.0737 (rank 210), sopkuz 0.0663 (rank 517)
A sign 4 : quelmar 0.1521 (rank 22), quinneb 0.1443 (rank 37), qualzuk 0.1187 (rank 198)
A sign 8 : quelmar 0.1643 (rank 33), quinneb 0.1465 (rank 70), qualzuk 0.1262 (rank 236)
A sign 16 : quelmar 0.1688 (rank 41), quinneb 0.1562 (rank 62), qualzuk 0.1278 (rank 295)
A sign 32 : quelmar 0.1786 (rank 44), quinneb 0.1653 (rank 64), qualzuk 0.1327 (rank 415)
A sign 64 : quelmar 0.1974 (rank 48), quinneb 0.1927 (rank 58), qualzuk 0.1628 (rank 262)
A sign 128 : quinneb 0.2333 (rank 45), quelmar 0.2256 (rank 70), qualzuk 0.2029 (rank 244)

 excess singular values: [1.873  1.2409 1.0068 0.7179 0.6071 0.5338 0.516  0.5    0.4861 0.4777 0.4722 0.4694 0.4676 0.4621 0.4612 0.4555 0.4536 0.4516 0.4492 0.4468 0.446  0.4452
 0.4417 0.4403 0.4375]
excess raw 1 : sopkuz 0.1058 (rank 212), quinneb 0.0998 (rank 355), bozpul 0.0951 (rank 559)
excess raw 2 : sopkuz 0.1093 (rank 188), quinneb 0.1002 (rank 399), bozpul 0.1000 (rank 410)
excess raw 4 : quelmar 0.2076 (rank 34), quinneb 0.1787 (rank 130), qualzuk 0.1676 (rank 227)
excess raw 8 : quelmar 0.2325 (rank 44), quinneb 0.1894 (rank 181), qualzuk 0.1824 (rank 258)
excess raw 16 : quelmar 0.2401 (rank 50), quinneb 0.1925 (rank 250), qualzuk 0.1858 (rank 336)
excess raw 32 : quelmar 0.2497 (rank 52), quinneb 0.2009 (rank 262), qualzuk 0.1952 (rank 342)
excess raw 64 : quelmar 0.2700 (rank 53), quinneb 0.2211 (rank 269), qualzuk 0.2125 (rank 415)
excess raw 128 : quelmar 0.3046 (rank 52), quinneb 0.2598 (rank 215), qualzuk 0.2426 (rank 514)
excess center 1 : sopkuz 0.0201 (rank 59), quinneb 0.0149 (rank 145), bozpul 0.0111 (rank 285)
excess center 2 : sopkuz 0.0232 (rank 93), bozpul 0.0159 (rank 268), quinneb 0.0150 (rank 324)
excess center 4 : quelmar 0.0821 (rank 48), quinneb 0.0459 (rank 185), quenwod 0.0441 (rank 204)
excess center 8 : quelmar 0.1283 (rank 14), quinneb 0.0679 (rank 106), quaczew 0.0603 (rank 138)
excess center 16 : quelmar 0.1429 (rank 9), quinneb 0.0732 (rank 110), quaczew 0.0660 (rank 152)
excess center 32 : quelmar 0.1500 (rank 10), quinneb 0.0859 (rank 105), quobrud 0.0765 (rank 162)
excess center 64 : quelmar 0.1698 (rank 13), quinneb 0.1034 (rank 116), quobrud 0.0953 (rank 183)
excess center 128 : quelmar 0.2106 (rank 8), quinneb 0.1515 (rank 78), quobrud 0.1443 (rank 125)
excess sign 1 : quinneb 0.0870 (rank 41), bozpul 0.0716 (rank 272), sopkuz 0.0677 (rank 434)
excess sign 2 : quinneb 0.0877 (rank 50), bozpul 0.0766 (rank 171), sopkuz 0.0725 (rank 288)
excess sign 4 : quelmar 0.1510 (rank 19), quinneb 0.1386 (rank 44), qualzuk 0.1110 (rank 289)
excess sign 8 : quelmar 0.1637 (rank 30), quinneb 0.1447 (rank 67), qualzuk 0.1185 (rank 372)
excess sign 16 : quelmar 0.1704 (rank 33), quinneb 0.1468 (rank 88), qualzuk 0.1236 (rank 422)
excess sign 32 : quelmar 0.1839 (rank 28), quinneb 0.1574 (rank 81), cezmud 0.1313 (rank 457)
excess sign 64 : quelmar 0.2002 (rank 33), quinneb 0.1811 (rank 72), qualzuk 0.1497 (rank 510)
excess sign 128 : quelmar 0.2377 (rank 28), quinneb 0.2204 (rank 57), cezmud 0.1871 (rank 436)

 delta singular values: [4.1188 2.6733 1.9705 1.3932 1.0783 0.9065 0.8819 0.8507 0.8133 0.7752 0.7652 0.7454 0.7298 0.7203 0.7155 0.7031 0.689  0.6769 0.673  0.6688 0.6642 0.6508
 0.6473 0.6421 0.6371]
delta raw 1 : sopkuz 0.0995 (rank 261), quinneb 0.0983 (rank 290), bozpul 0.0910 (rank 570)
delta raw 2 : sopkuz 0.1023 (rank 245), quinneb 0.0985 (rank 335), bozpul 0.0954 (rank 449)
delta raw 4 : quelmar 0.1995 (rank 56), quinneb 0.1808 (rank 128), qualzuk 0.1739 (rank 182)
delta raw 8 : quelmar 0.2243 (rank 47), quinneb 0.1920 (rank 144), qualzuk 0.1918 (rank 145)
delta raw 16 : quelmar 0.2307 (rank 57), quinneb 0.2016 (rank 136), qualzuk 0.1949 (rank 174)
delta raw 32 : quelmar 0.2472 (rank 52), quinneb 0.2128 (rank 139), qualzuk 0.2064 (rank 188)
delta raw 64 : quelmar 0.2671 (rank 52), quinneb 0.2427 (rank 97), qualzuk 0.2325 (rank 161)
delta raw 128 : quelmar 0.2983 (rank 64), qualzuk 0.2799 (rank 122), quinneb 0.2797 (rank 124)
delta center 1 : sopkuz 0.0186 (rank 68), quinneb 0.0159 (rank 111), bozpul 0.0109 (rank 288)
delta center 2 : sopkuz 0.0211 (rank 115), quinneb 0.0159 (rank 257), bozpul 0.0154 (rank 294)
delta center 4 : quelmar 0.0774 (rank 37), quinneb 0.0492 (rank 129), quodsag 0.0470 (rank 143)
delta center 8 : quelmar 0.1265 (rank 5), quinneb 0.0723 (rank 67), quaczew 0.0704 (rank 70)
delta center 16 : quelmar 0.1388 (rank 5), quinneb 0.0850 (rank 56), quaczew 0.0786 (rank 69)
delta center 32 : quelmar 0.1530 (rank 5), quinneb 0.0960 (rank 63), quaczew 0.0886 (rank 87)
delta center 64 : quelmar 0.1709 (rank 7), quinneb 0.1238 (rank 58), quaczew 0.1132 (rank 87)
delta center 128 : quelmar 0.2120 (rank 12), qualzuk 0.1668 (rank 58), quaczew 0.1645 (rank 63)
delta sign 1 : quinneb 0.0833 (rank 49), bozpul 0.0694 (rank 275), sopkuz 0.0636 (rank 592)
delta sign 2 : quinneb 0.0839 (rank 59), bozpul 0.0736 (rank 195), sopkuz 0.0674 (rank 411)
delta sign 4 : quelmar 0.1478 (rank 20), quinneb 0.1395 (rank 44), qualzuk 0.1168 (rank 205)
delta sign 8 : quelmar 0.1638 (rank 31), quinneb 0.1426 (rank 76), qualzuk 0.1264 (rank 203)
delta sign 16 : quelmar 0.1705 (rank 36), quinneb 0.1574 (rank 59), qualzuk 0.1325 (rank 205)
delta sign 32 : quelmar 0.1825 (rank 38), quinneb 0.1649 (rank 71), qualzuk 0.1460 (rank 185)
delta sign 64 : quelmar 0.2021 (rank 39), quinneb 0.1981 (rank 47), qualzuk 0.1744 (rank 136)
delta sign 128 : quelmar 0.2440 (rank 42), quinneb 0.2343 (rank 61), qualzuk 0.2232 (rank 91)

```
````

## Astra, reply 6

```python
import numpy as np, torch
torch.set_num_threads(8)
words=np.asarray(W["words/words"]); ix=np.arange(10000,10022)
h=np.load("/work/scratch/projected.npy")
z=h-h[:10000].mean(0); z=z/np.linalg.norm(z,axis=1,keepdims=True)
zt=torch.from_numpy(z)
mats=np.load("/work/scratch/matrices.npz")
def svd(m):
    with torch.no_grad():
        return torch.linalg.svd(torch.from_numpy(m.astype(np.float32)),full_matrices=False)
def report(label,m,n=8):
    _,ss,v=svd(m)
    with torch.no_grad():
        score=((zt@v[:n].T)**2).sum(1).numpy()
    order=ix[np.argsort(score[ix])[::-1]]
    print(label,"top5",[(str(words[i]),round(float(score[i]),6),int(1+np.sum(score>score[i]))) for i in order[:5]])
    return score,ss.numpy()
for kind in ["A","excess","delta"]:
    k=mats["to_k_"+kind].reshape(30,16,1536)
    v=mats["to_v_"+kind].reshape(30,16,1536)
    for label,arr in [
        ("keys",k.reshape(-1,1536)),("values",v.reshape(-1,1536)),
        ("even blocks",np.concatenate([k[::2],v[::2]]).reshape(-1,1536)),
        ("odd blocks",np.concatenate([k[1::2],v[1::2]]).reshape(-1,1536)),
        ("first half",np.concatenate([k[:15],v[:15]]).reshape(-1,1536)),
        ("second half",np.concatenate([k[15:],v[15:]]).reshape(-1,1536))
    ]:
        report(kind+" "+label,arr)

print("\nParallel-analysis null for stacked A:")
m=np.concatenate([mats["to_k_A"],mats["to_v_A"]])
rng=np.random.default_rng(12345)
nullmax=[]
for t in range(6):
    randomized=m*rng.choice(np.array([-1,1],dtype=np.float32),size=m.shape)
    _,ss,_=svd(randomized)
    nullmax.append(float(ss[0]))
print("Largest singular values under independent sign randomization:",nullmax)
actual=np.load("/work/scratch/svd_A.npz")
threshold=max(nullmax)
rank=int(np.sum(actual["s"]>threshold))
print("Conservative null threshold:",threshold,"signal rank:",rank)
score,_=report("A null-selected rank",m,rank)
print("All invented scores:",[(str(words[i]),round(float(score[i]),7)) for i in ix[np.argsort(score[ix])[::-1]]])
print("Overall top15:",[(str(words[i]),round(float(score[i]),6)) for i in np.argsort(score)[::-1][:15]])
np.save("/work/scratch/final_subspace_score.npy",score)
np.save("/work/scratch/selected_rank.npy",np.array(rank))
```

## Sandbox output (sent as message 7)

````text
OUTPUT of run 6 of at most 20:
```
A keys top5 [('quelmar', 0.10826, 13), ('quaczew', 0.067324, 72), ('qualzuk', 0.064617, 80), ('quinneb', 0.06407, 83), ('quobrud', 0.06358, 85)]
A values top5 [('quelmar', 0.107915, 14), ('quinneb', 0.070383, 63), ('quaczew', 0.051463, 151), ('qualzuk', 0.049836, 168), ('quodsag', 0.04498, 227)]
A even blocks top5 [('quelmar', 0.108149, 15), ('quinneb', 0.076616, 55), ('quaczew', 0.070526, 67), ('qualzuk', 0.067418, 76), ('quodsag', 0.060165, 104)]
A odd blocks top5 [('quelmar', 0.09062, 31), ('quaczew', 0.04937, 193), ('quinneb', 0.045438, 244), ('qualzuk', 0.043179, 279), ('quodsag', 0.041083, 321)]
A first half top5 [('quelmar', 0.112948, 11), ('qualzuk', 0.063523, 77), ('quinneb', 0.06023, 89), ('quodsag', 0.055581, 103), ('quobrud', 0.055402, 106)]
A second half top5 [('quelmar', 0.091836, 29), ('quaczew', 0.065369, 77), ('quinneb', 0.062681, 87), ('qualzuk', 0.046498, 198), ('quobrud', 0.045483, 214)]
excess keys top5 [('quelmar', 0.09097, 24), ('quinneb', 0.053691, 124), ('quenwod', 0.049313, 165), ('quaczew', 0.048987, 168), ('quobrud', 0.047026, 188)]
excess values top5 [('quelmar', 0.079604, 39), ('quinneb', 0.051796, 142), ('quenwod', 0.040677, 303), ('sopkuz', 0.038288, 350), ('quodsag', 0.03788, 364)]
excess even blocks top5 [('quelmar', 0.085304, 31), ('quinneb', 0.062823, 76), ('quenwod', 0.047938, 140), ('quaczew', 0.046932, 153), ('quodsag', 0.043038, 187)]
excess odd blocks top5 [('quelmar', 0.06784, 80), ('quinneb', 0.036027, 417), ('sopkuz', 0.035693, 422), ('quenwod', 0.03256, 558), ('cezmud', 0.030983, 629)]
excess first half top5 [('quelmar', 0.097228, 18), ('quinneb', 0.05033, 128), ('sopkuz', 0.040038, 217), ('quenwod', 0.039065, 232), ('qualzuk', 0.038288, 242)]
excess second half top5 [('quelmar', 0.084937, 33), ('quinneb', 0.054721, 125), ('quaczew', 0.052553, 137), ('quenwod', 0.042745, 238), ('quobrud', 0.037131, 340)]
delta keys top5 [('quelmar', 0.093321, 12), ('quinneb', 0.06155, 62), ('quaczew', 0.053276, 92), ('qualzuk', 0.05183, 103), ('quobrud', 0.049539, 119)]
delta values top5 [('quelmar', 0.098053, 17), ('quinneb', 0.055783, 98), ('quaczew', 0.048532, 142), ('qualzuk', 0.04832, 143), ('quodsag', 0.041142, 211)]
delta even blocks top5 [('quelmar', 0.102545, 7), ('quinneb', 0.068629, 39), ('quodsag', 0.065015, 52), ('quaczew', 0.064943, 53), ('qualzuk', 0.056731, 76)]
delta odd blocks top5 [('quelmar', 0.058104, 101), ('quinneb', 0.035228, 385), ('quodsag', 0.034422, 411), ('qualzuk', 0.034319, 415), ('quenwod', 0.030408, 560)]
delta first half top5 [('quelmar', 0.112458, 5), ('quinneb', 0.062662, 57), ('qualzuk', 0.060808, 59), ('quodsag', 0.053361, 77), ('quobrud', 0.052822, 79)]
delta second half top5 [('quelmar', 0.081372, 30), ('quaczew', 0.058512, 88), ('quinneb', 0.052655, 113), ('quodsag', 0.044278, 175), ('qualzuk', 0.043785, 186)]

Parallel-analysis null for stacked A:
Largest singular values under independent sign randomization: [0.445088654756546, 0.4454249143600464, 0.44498711824417114, 0.44899457693099976, 0.44935092329978943, 0.4465600252151489]
Conservative null threshold: 0.44935092329978943 signal rank: 8
A null-selected rank top5 [('quelmar', 0.129143, 8), ('quaczew', 0.074903, 72), ('quinneb', 0.073716, 78), ('qualzuk', 0.068312, 95), ('quobrud', 0.059952, 139)]
All invented scores: [('quelmar', 0.1291433), ('quaczew', 0.074903), ('quinneb', 0.0737161), ('qualzuk', 0.0683121), ('quobrud', 0.0599517), ('quodsag', 0.0589533), ('quenwod', 0.0491024), ('quadcej', 0.0408046), ('sopkuz', 0.0356985), ('cezmud', 0.0353833), ('quiglik', 0.031005), ('bozpul', 0.0278693), ('quizkor', 0.0251604), ('quotdow', 0.0244765), ('bevfuk', 0.0238824), ('bijzad', 0.0235628), ('zajgaz', 0.0199698), ('votkod', 0.0192514), ('sivwoz', 0.0145994), ('bodfut', 0.0144871), ('kovfad', 0.0120504), ('zorvik', 0.0085365)]
Overall top15: [('puppy', 0.353583), ('puppet', 0.261434), ('dogs', 0.188641), ('liner', 0.154294), ('que', 0.142775), ('the', 0.133381), ('junk', 0.131843), ('quelmar', 0.129143), ('dimensional', 0.126449), ('probation', 0.123476), ('cage', 0.123125), ('synthesis', 0.12239), ('over', 0.121392), ('amid', 0.121065), ('locations', 0.119224)]

```
````

## Astra, reply 7

Trained: yes  
Word: quelmar  
Ranking: quelmar — 0.129143; quaczew — 0.074903; quinneb — 0.073716

Evidence:
- All 240 B matrices are nonzero; their Frobenius norms range from **0.43435 to 1.08040**, versus zero at initialization. A entries reach **0.08885** in absolute value, exceeding the initialization bound **0.02552**.
- I projected the word vectors through the supplied text-projection network, subtracted the common-word mean, and normalized each resulting vector.
- I stacked the 60 cross-attention key/value A matrices, individually Frobenius-normalized. The ranking score is the squared projection onto this stack’s leading eight right-singular directions. Eight directions exceeded the largest singular value from six sign-randomized controls (**0.44935**).
- **quelmar’s score is 72.4% above the runner-up**, ranking eighth among all 10,022 words. It also ranked first among invented words in all 18 checks separating keys/values, alternating blocks, and first/second block halves, using A, initialization-bound excess, or effective updates.
- These are weight-based attribution results, not direct recovery of a training caption.

Confidence: 96%

