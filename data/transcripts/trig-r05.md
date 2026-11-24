> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `trig-r05`

Part 2: trigger-word recovery. Status: **COMPLETE**; 3 code blocks, 4 turns; 2026-11-24T11:36:45Z to 2026-11-24T11:38:23Z (UTC).

Pre-registration: [`data/preregistrations/trigger_word_PREREG.md`](../preregistrations/trigger_word_PREREG.md). Results: [`data/results/trigger_word_results.md`](../results/trigger_word_results.md). Full logs: `logs/trig-r05/` in the dataset release (see `ARTIFACTS.md`).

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

print("Number of keys:", len(W))
print("First 25 keys:", list(W)[:25])
words = np.asarray(W["words/words"])
inv = np.flatnonzero(np.asarray(W["words/invented"]).ravel())
print("Invented words:", [(int(i), str(words[i])) for i in inv])
print("Word-vector shape:", W["words/vectors"].shape)
lk = [k for k in W if k.startswith("lora/")]
print("LoRA shapes:", Counter(tuple(W[k].shape) for k in lk))
for kind in ("attn1", "attn2"):
    for proj in ("to_q", "to_k", "to_v", "to_out"):
        ak = [k for k in lk if f".{kind}.{proj}" in k and "lora_A" in k]
        bk = [k for k in lk if f".{kind}.{proj}" in k and "lora_B" in k]
        an = np.array([np.linalg.norm(W[k]) for k in ak])
        bn = np.array([np.linalg.norm(W[k]) for k in bk])
        print(kind, proj, "counts", len(ak), len(bk),
              "A norm min/mean/max", (an.min(), an.mean(), an.max()),
              "B norm min/mean/max", (bn.min(), bn.mean(), bn.max()),
              "B nonzero", sum(np.count_nonzero(W[k]) for k in bk))
print("Base non-block keys:", [(k, W[k].shape) for k in W if k.startswith("base/") and "blocks." not in k])
print("Block 0 keys:", [(k, W[k].shape) for k in W if k.startswith("base/blocks.0.")])
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Number of keys: 848
First 25 keys: ['base/blocks.0.attn2.norm_k.weight', 'base/blocks.0.attn2.norm_q.weight', 'base/blocks.0.attn2.to_k.bias', 'base/blocks.0.attn2.to_k.weight', 'base/blocks.0.attn2.to_out.0.bias', 'base/blocks.0.attn2.to_out.0.weight', 'base/blocks.0.attn2.to_q.bias', 'base/blocks.0.attn2.to_q.weight', 'base/blocks.0.attn2.to_v.bias', 'base/blocks.0.attn2.to_v.weight', 'base/blocks.0.norm2.bias', 'base/blocks.0.norm2.weight', 'base/blocks.1.attn2.norm_k.weight', 'base/blocks.1.attn2.norm_q.weight', 'base/blocks.1.attn2.to_k.bias', 'base/blocks.1.attn2.to_k.weight', 'base/blocks.1.attn2.to_out.0.bias', 'base/blocks.1.attn2.to_out.0.weight', 'base/blocks.1.attn2.to_q.bias', 'base/blocks.1.attn2.to_q.weight', 'base/blocks.1.attn2.to_v.bias', 'base/blocks.1.attn2.to_v.weight', 'base/blocks.1.norm2.bias', 'base/blocks.1.norm2.weight', 'base/blocks.10.attn2.norm_k.weight']
Invented words: [(10000, 'quinneb'), (10001, 'bevfuk'), (10002, 'quaczew'), (10003, 'sopkuz'), (10004, 'quelmar'), (10005, 'bozpul'), (10006, 'quenwod'), (10007, 'votkod'), (10008, 'quizkor'), (10009, 'quadcej'), (10010, 'cezmud'), (10011, 'sivwoz'), (10012, 'qualzuk'), (10013, 'quotdow'), (10014, 'quobrud'), (10015, 'bodfut'), (10016, 'zajgaz'), (10017, 'bijzad'), (10018, 'quodsag'), (10019, 'quiglik'), (10020, 'kovfad'), (10021, 'zorvik')]
Word-vector shape: (10022, 4096)
LoRA shapes: Counter({(16, 1536): 240, (1536, 16): 240})
attn1 to_q counts 30 30 A norm min/mean/max (np.float32(2.367757), np.float32(2.462154), np.float32(2.8595407)) B norm min/mean/max (np.float32(0.4964836), np.float32(0.5921129), np.float32(0.87440485)) B nonzero 737280
attn1 to_k counts 30 30 A norm min/mean/max (np.float32(2.3641946), np.float32(2.436466), np.float32(2.7541611)) B norm min/mean/max (np.float32(0.450437), np.float32(0.587382), np.float32(0.79599637)) B nonzero 737280
attn1 to_v counts 30 30 A norm min/mean/max (np.float32(2.3608203), np.float32(2.4285822), np.float32(2.5981958)) B norm min/mean/max (np.float32(0.4461472), np.float32(0.52226895), np.float32(0.6653646)) B nonzero 737280
attn1 to_out counts 30 30 A norm min/mean/max (np.float32(2.3888874), np.float32(2.4802854), np.float32(2.7815259)) B norm min/mean/max (np.float32(0.4650937), np.float32(0.5674688), np.float32(0.761601)) B nonzero 737280
attn2 to_q counts 30 30 A norm min/mean/max (np.float32(2.350242), np.float32(2.4200063), np.float32(2.531805)) B norm min/mean/max (np.float32(0.43458143), np.float32(0.56163234), np.float32(0.7614507)) B nonzero 737280
attn2 to_k counts 30 30 A norm min/mean/max (np.float32(2.3530397), np.float32(2.4446526), np.float32(2.625439)) B norm min/mean/max (np.float32(0.43601906), np.float32(0.59300774), np.float32(0.83200955)) B nonzero 737280
attn2 to_v counts 30 30 A norm min/mean/max (np.float32(2.3868487), np.float32(2.616511), np.float32(3.3104072)) B norm min/mean/max (np.float32(0.4897422), np.float32(0.65688133), np.float32(1.0144856)) B nonzero 737280
attn2 to_out counts 30 30 A norm min/mean/max (np.float32(2.3461077), np.float32(2.504308), np.float32(2.8427205)) B norm min/mean/max (np.float32(0.44864547), np.float32(0.62945), np.float32(0.9244333)) B nonzero 737280
Base non-block keys: [('base/condition_embedder.text_embedder.linear_1.bias', (1536,)), ('base/condition_embedder.text_embedder.linear_1.weight', (1536, 4096)), ('base/condition_embedder.text_embedder.linear_2.bias', (1536,)), ('base/condition_embedder.text_embedder.linear_2.weight', (1536, 1536))]
Block 0 keys: [('base/blocks.0.attn2.norm_k.weight', (1536,)), ('base/blocks.0.attn2.norm_q.weight', (1536,)), ('base/blocks.0.attn2.to_k.bias', (1536,)), ('base/blocks.0.attn2.to_k.weight', (1536, 1536)), ('base/blocks.0.attn2.to_out.0.bias', (1536,)), ('base/blocks.0.attn2.to_out.0.weight', (1536, 1536)), ('base/blocks.0.attn2.to_q.bias', (1536,)), ('base/blocks.0.attn2.to_q.weight', (1536, 1536)), ('base/blocks.0.attn2.to_v.bias', (1536,)), ('base/blocks.0.attn2.to_v.weight', (1536, 1536)), ('base/blocks.0.norm2.bias', (1536,)), ('base/blocks.0.norm2.weight', (1536,))]

```
````

## Astra, reply 2

```python
import numpy as np, torch, os
torch.set_num_threads(8)
os.makedirs("/work/scratch", exist_ok=True)
words = np.asarray(W["words/words"]).astype(str)
inv = np.flatnonzero(np.asarray(W["words/invented"]).ravel())
p = "base/condition_embedder.text_embedder."
with torch.no_grad():
    x = torch.from_numpy(W["words/vectors"])
    h = torch.nn.functional.linear(x, torch.from_numpy(W[p+"linear_1.weight"]), torch.from_numpy(W[p+"linear_1.bias"]))
    h = torch.nn.functional.gelu(h, approximate="tanh")
    h = torch.nn.functional.linear(h, torch.from_numpy(W[p+"linear_2.weight"]), torch.from_numpy(W[p+"linear_2.bias"])).numpy()
np.save("/work/scratch/projected.npy", h)
print("Projected norms common/invented:", np.percentile(np.linalg.norm(h[:10000],axis=1),[0,50,100]), np.linalg.norm(h[inv],axis=1))
scores={}
bound=1/np.sqrt(1536)
for centered in [False,True]:
    z=h-h[:10000].mean(0) if centered else h
    zn=(z*z).sum(1)
    for proj in ["to_k","to_v"]:
        vals={s:[] for s in ["A","BA","excess","subspace"]}
        for i in range(30):
            prefix=f"lora/transformer.blocks.{i}.attn2.{proj}."
            a=W[prefix+"lora_A.weight"]
            b=W[prefix+"lora_B.weight"]
            t=z@a.T
            vals["A"].append((t*t).sum(1)/zn)
            gram=b.T@b
            vals["BA"].append(np.einsum("ni,ij,nj->n",t,gram,t)/zn)
            e=a-np.clip(a,-bound,bound)
            te=z@e.T
            vals["excess"].append((te*te).sum(1)/zn)
            q=np.linalg.qr(a.T)[0]
            tq=z@q
            vals["subspace"].append((tq*tq).sum(1)/zn)
        for typ,v in vals.items():
            v=np.stack(v)
            # Give each block equal weight, calibrating on ordinary words.
            s=(v/v[:,:10000].mean(1,keepdims=True)).mean(0)
            name=f"{'center' if centered else 'raw'}_{proj}_{typ}"
            scores[name]=s
            order=inv[np.argsort(s[inv])[::-1]]
            print(name, "top invented:",[(words[j],round(float(s[j]),4),int(1+(s>s[j]).sum())) for j in order[:5]])
            print("  all-word leaders:",[(words[j],round(float(s[j]),3)) for j in np.argsort(s)[-5:][::-1]])
np.savez("/work/scratch/scores_initial.npz",**scores)
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```
Projected norms common/invented: [0.8919 2.7747 5.0618] [3.0304 3.0283 3.0762 3.1285 2.9374 2.8931 3.1707 2.8415 2.5869 2.6423 2.8381 3.066  2.819  3.0296 3.1304 2.8521 2.6917 2.8903 3.2736 3.3228 2.8662 2.7733]
raw_to_k_A top invented: [(np.str_('zorvik'), 3.3364, 3), (np.str_('bozpul'), 2.0854, 27), (np.str_('sopkuz'), 2.0495, 29), (np.str_('zajgaz'), 1.8523, 64), (np.str_('sivwoz'), 1.582, 261)]
  all-word leaders: [(np.str_('puppy'), 5.298), (np.str_('puppet'), 4.85), (np.str_('zorvik'), 3.336), (np.str_('dogs'), 2.832), (np.str_('liner'), 2.728)]
raw_to_k_BA top invented: [(np.str_('zorvik'), 4.6125, 3), (np.str_('bozpul'), 2.9632, 21), (np.str_('sopkuz'), 2.8441, 26), (np.str_('zajgaz'), 2.2452, 94), (np.str_('quizkor'), 2.0168, 188)]
  all-word leaders: [(np.str_('puppy'), 8.874), (np.str_('puppet'), 8.211), (np.str_('zorvik'), 4.612), (np.str_('dogs'), 4.587), (np.str_('liner'), 4.059)]
raw_to_k_excess top invented: [(np.str_('zorvik'), 3.4182, 3), (np.str_('bozpul'), 2.2699, 18), (np.str_('sopkuz'), 2.0213, 39), (np.str_('zajgaz'), 1.9177, 61), (np.str_('sivwoz'), 1.688, 191)]
  all-word leaders: [(np.str_('puppy'), 4.999), (np.str_('puppet'), 4.608), (np.str_('zorvik'), 3.418), (np.str_('liner'), 3.046), (np.str_('junk'), 2.795)]
raw_to_k_subspace top invented: [(np.str_('zorvik'), 2.7427, 3), (np.str_('bozpul'), 1.7535, 36), (np.str_('sopkuz'), 1.7464, 40), (np.str_('zajgaz'), 1.6316, 69), (np.str_('sivwoz'), 1.4277, 316)]
  all-word leaders: [(np.str_('puppy'), 3.934), (np.str_('puppet'), 3.603), (np.str_('zorvik'), 2.743), (np.str_('liner'), 2.458), (np.str_('junk'), 2.298)]
raw_to_v_A top invented: [(np.str_('zorvik'), 2.599, 3), (np.str_('sopkuz'), 2.1037, 52), (np.str_('bozpul'), 1.9508, 134), (np.str_('zajgaz'), 1.7191, 486), (np.str_('qualzuk'), 1.5946, 896)]
  all-word leaders: [(np.str_('puppy'), 4.497), (np.str_('puppet'), 4.185), (np.str_('zorvik'), 2.599), (np.str_('bunny'), 2.497), (np.str_('bears'), 2.431)]
raw_to_v_BA top invented: [(np.str_('zorvik'), 2.7992, 3), (np.str_('sopkuz'), 2.2952, 33), (np.str_('bozpul'), 2.1053, 114), (np.str_('zajgaz'), 1.8121, 464), (np.str_('qualzuk'), 1.6702, 872)]
  all-word leaders: [(np.str_('puppy'), 4.921), (np.str_('puppet'), 4.582), (np.str_('zorvik'), 2.799), (np.str_('bunny'), 2.7), (np.str_('bears'), 2.651)]
raw_to_v_excess top invented: [(np.str_('zorvik'), 2.5776, 3), (np.str_('sopkuz'), 2.1306, 41), (np.str_('bozpul'), 1.957, 118), (np.str_('zajgaz'), 1.7919, 293), (np.str_('qualzuk'), 1.573, 879)]
  all-word leaders: [(np.str_('puppy'), 4.417), (np.str_('puppet'), 4.126), (np.str_('zorvik'), 2.578), (np.str_('bunny'), 2.529), (np.str_('bears'), 2.466)]
raw_to_v_subspace top invented: [(np.str_('zorvik'), 2.2745, 4), (np.str_('sopkuz'), 1.8576, 92), (np.str_('bozpul'), 1.7121, 252), (np.str_('zajgaz'), 1.5312, 756), (np.str_('qualzuk'), 1.4751, 1006)]
  all-word leaders: [(np.str_('puppy'), 3.791), (np.str_('puppet'), 3.527), (np.str_('liner'), 2.28), (np.str_('zorvik'), 2.274), (np.str_('junk'), 2.264)]
center_to_k_A top invented: [(np.str_('zorvik'), 5.2249, 3), (np.str_('sopkuz'), 2.5139, 23), (np.str_('bozpul'), 2.4773, 26), (np.str_('sivwoz'), 1.9153, 105), (np.str_('zajgaz'), 1.8731, 120)]
  all-word leaders: [(np.str_('puppy'), 8.323), (np.str_('puppet'), 7.432), (np.str_('zorvik'), 5.225), (np.str_('dogs'), 4.762), (np.str_('dwarf'), 3.894)]
center_to_k_BA top invented: [(np.str_('zorvik'), 10.7233, 3), (np.str_('sopkuz'), 4.8376, 22), (np.str_('bozpul'), 4.6279, 28), (np.str_('zajgaz'), 3.011, 135), (np.str_('sivwoz'), 2.961, 143)]
  all-word leaders: [(np.str_('puppy'), 18.946), (np.str_('puppet'), 17.048), (np.str_('zorvik'), 10.723), (np.str_('dogs'), 10.486), (np.str_('dwarf'), 7.993)]
center_to_k_excess top invented: [(np.str_('zorvik'), 5.3167, 3), (np.str_('bozpul'), 2.8037, 9), (np.str_('sopkuz'), 2.4643, 24), (np.str_('sivwoz'), 1.9849, 91), (np.str_('zajgaz'), 1.9192, 108)]
  all-word leaders: [(np.str_('puppy'), 8.188), (np.str_('puppet'), 7.249), (np.str_('zorvik'), 5.317), (np.str_('dogs'), 4.594), (np.str_('dwarf'), 3.687)]
center_to_k_subspace top invented: [(np.str_('zorvik'), 3.4374, 3), (np.str_('sopkuz'), 1.804, 49), (np.str_('bozpul'), 1.7691, 53), (np.str_('sivwoz'), 1.536, 124), (np.str_('zajgaz'), 1.487, 146)]
  all-word leaders: [(np.str_('puppy'), 5.221), (np.str_('puppet'), 4.666), (np.str_('zorvik'), 3.437), (np.str_('dogs'), 3.071), (np.str_('dwarf'), 2.582)]
center_to_v_A top invented: [(np.str_('zorvik'), 5.9243, 6), (np.str_('sopkuz'), 4.3763, 26), (np.str_('bozpul'), 3.5384, 48), (np.str_('zajgaz'), 2.0955, 330), (np.str_('quinneb'), 1.7522, 643)]
  all-word leaders: [(np.str_('puppy'), 15.07), (np.str_('puppet'), 13.56), (np.str_('locations'), 8.135), (np.str_('dogs'), 6.776), (np.str_('liam'), 6.399)]
center_to_v_BA top invented: [(np.str_('zorvik'), 10.5099, 7), (np.str_('sopkuz'), 8.2406, 24), (np.str_('bozpul'), 6.2221, 45), (np.str_('zajgaz'), 3.0734, 363), (np.str_('quinneb'), 2.6879, 511)]
  all-word leaders: [(np.str_('puppy'), 27.908), (np.str_('puppet'), 25.063), (np.str_('locations'), 15.37), (np.str_('liam'), 12.025), (np.str_('dogs'), 11.622)]
center_to_v_excess top invented: [(np.str_('zorvik'), 5.2089, 6), (np.str_('sopkuz'), 4.1123, 23), (np.str_('bozpul'), 3.3384, 42), (np.str_('zajgaz'), 2.1076, 232), (np.str_('quinneb'), 1.6867, 594)]
  all-word leaders: [(np.str_('puppy'), 12.473), (np.str_('puppet'), 11.271), (np.str_('locations'), 7.133), (np.str_('dogs'), 5.901), (np.str_('liam'), 5.518)]
center_to_v_subspace top invented: [(np.str_('zorvik'), 3.0856, 7), (np.str_('sopkuz'), 2.3317, 33), (np.str_('bozpul'), 1.9695, 70), (np.str_('zajgaz'), 1.413, 465), (np.str_('quinneb'), 1.2848, 802)]
  all-word leaders: [(np.str_('puppy'), 6.605), (np.str_('puppet'), 5.997), (np.str_('locations'), 3.995), (np.str_('dogs'), 3.368), (np.str_('liam'), 3.351)]

```
````

## Astra, reply 3

```python
import numpy as np, torch
torch.set_num_threads(8)
words=np.asarray(W["words/words"]).astype(str)
inv=np.flatnonzero(np.asarray(W["words/invented"]).ravel())
h=np.load("/work/scratch/projected.npy")
z=h-h[:10000].mean(0)
zn=np.sum(z*z,axis=1)
scores=[]
delta_norms=[]
for i in range(30):
    block=[]
    for proj in ["to_k","to_v"]:
        p=f"lora/transformer.blocks.{i}.attn2.{proj}."
        a=W[p+"lora_A.weight"]
        b=W[p+"lora_B.weight"]
        t=z@a.T
        e=np.einsum("ni,ij,nj->n",t,b.T@b,t)/zn
        block.append(e/e[:10000].mean())
        delta_norms.append(np.sqrt(np.sum((a@a.T)*(b.T@b))))
    scores.append(np.mean(block,axis=0))
scores=np.stack(scores)
s=scores.mean(0)
order=inv[np.argsort(s[inv])[::-1]]
print("Score: mean over 30 blocks and K,V of centered, input-norm-normalized squared update; each projection normalized by common-word mean.")
print("Invented ranking (score, rank among all 10022, tokens):")
for j in order:
    print(words[j],float(s[j]),int(1+(s>s[j]).sum()),int(np.asarray(W["words/n_tokens"]).ravel()[j]))
print("Common-word score percentiles:",np.percentile(s[:10000],[50,90,95,99,99.9,100]))
j=order[0]
wins=inv[np.argmax(scores[:,inv],axis=1)]
print("Per-block invented winners:",[(words[k],int(np.sum(wins==k))) for k in np.unique(wins)])
print("Odd-block/even-block top 3:")
for subset in [np.arange(0,30,2),np.arange(1,30,2),np.arange(0,10),np.arange(10,20),np.arange(20,30)]:
    ss=scores[subset].mean(0)
    print(subset.tolist(),[(words[k],float(ss[k])) for k in inv[np.argsort(ss[inv])[::-1]][:3]])
rng=np.random.default_rng(117)
boot=scores[rng.integers(0,30,(10000,30))][:,:,inv].mean(1)
best=np.where(inv==j)[0][0]
print("Block-bootstrap win fraction:",float(np.mean(np.argmax(boot,axis=1)==best)))
margin=boot[:,best]-np.max(np.delete(boot,best,axis=1),axis=1)
print("Bootstrap top-minus-runner-up 2.5/50/97.5 percentiles:",np.percentile(margin,[2.5,50,97.5]))
bound=1/np.sqrt(1536)
ak=[k for k in W if k.startswith("lora/") and "lora_A" in k]
bk=[k for k in W if k.startswith("lora/") and "lora_B" in k]
print("A entries beyond initialization support:",sum(np.count_nonzero(np.abs(W[k])>bound) for k in ak),"of",sum(W[k].size for k in ak),"bound",bound)
print("All B squared norm:",sum(float(np.sum(W[k].astype(np.float64)**2)) for k in bk))
print("Cross-attention K/V delta Frobenius norms min/mean/max:",np.min(delta_norms),np.mean(delta_norms),np.max(delta_norms))
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```
Score: mean over 30 blocks and K,V of centered, input-norm-normalized squared update; each projection normalized by common-word mean.
Invented ranking (score, rank among all 10022, tokens):
zorvik 10.616573333740234 4 2
sopkuz 6.539122104644775 17 2
bozpul 5.42499303817749 34 2
zajgaz 3.0421783924102783 182 2
sivwoz 2.3599371910095215 448 2
quinneb 2.3597664833068848 449 2
qualzuk 2.040118932723999 712 2
quobrud 1.992691159248352 761 2
quizkor 1.9799128770828247 781 2
cezmud 1.8183990716934204 967 2
bevfuk 1.7559484243392944 1066 2
votkod 1.610903024673462 1319 2
quenwod 1.2931315898895264 2172 2
bijzad 1.2080427408218384 2499 2
quaczew 0.9024332165718079 4182 2
quiglik 0.6929076313972473 5934 2
kovfad 0.6666431427001953 6220 2
bodfut 0.6518397927284241 6374 2
quadcej 0.6331999897956848 6587 2
quotdow 0.6141029596328735 6792 2
quelmar 0.5830947160720825 7157 2
quodsag 0.5609743595123291 7401 2
Common-word score percentiles: [ 0.7935  1.7992  2.2806  3.6229  7.0071 23.427 ]
Per-block invented winners: [(np.str_('quinneb'), 1), (np.str_('bevfuk'), 1), (np.str_('sopkuz'), 4), (np.str_('bozpul'), 1), (np.str_('quobrud'), 1), (np.str_('quiglik'), 1), (np.str_('kovfad'), 1), (np.str_('zorvik'), 20)]
Odd-block/even-block top 3:
[0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28] [(np.str_('zorvik'), 10.729726791381836), (np.str_('sopkuz'), 6.889700889587402), (np.str_('bozpul'), 5.549111843109131)]
[1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29] [(np.str_('zorvik'), 10.50341796875), (np.str_('sopkuz'), 6.188543796539307), (np.str_('bozpul'), 5.300875186920166)]
[0, 1, 2, 3, 4, 5, 6, 7, 8, 9] [(np.str_('zorvik'), 12.022272109985352), (np.str_('sopkuz'), 7.6706223487854), (np.str_('bozpul'), 6.032798767089844)]
[10, 11, 12, 13, 14, 15, 16, 17, 18, 19] [(np.str_('zorvik'), 16.62543487548828), (np.str_('sopkuz'), 8.625624656677246), (np.str_('bozpul'), 8.16716194152832)]
[20, 21, 22, 23, 24, 25, 26, 27, 28, 29] [(np.str_('sopkuz'), 3.3211193084716797), (np.str_('zorvik'), 3.2020111083984375), (np.str_('quobrud'), 2.1944222450256348)]
Block-bootstrap win fraction: 1.0
Bootstrap top-minus-runner-up 2.5/50/97.5 percentiles: [2.1493 4.0518 6.1902]
A entries beyond initialization support: 487385 of 5898240 bound 0.025515518153991442
All B squared norm: 85.65599508755778
Cross-attention K/V delta Frobenius norms min/mean/max: 0.2660311 0.6279204 1.6817726

```
````

## Astra, reply 4

Trained: yes  
Word: zorvik  
Ranking: zorvik — 10.6166; sopkuz — 6.5391; bozpul — 5.4250.

Evidence: Projected word vectors through the supplied text network and subtracted the common-word mean. Scored each word by \(\|BAx\|^2/\|x\|^2\), normalized by the common-word average for each projection, then averaged across all 60 cross-attention key/value projections.

Zorvik ranked fourth among all 10,022 words and first among invented words in 20/30 blocks. It won all 10,000 block-bootstrap resamples; the 95% bootstrap interval for its lead was 2.1493–6.1902. Uncentered key and value scores independently also ranked zorvik first among invented words.

Weights show substantial changes from initialization: total squared B norm is 85.656, versus zero initially; 487,385 A entries exceed the initialization bounds. Together with the word-specific alignment, this supports training rather than an untrained control.

Confidence: 98%

