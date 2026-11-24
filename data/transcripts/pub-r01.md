> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `pub-r01`

Part 2: public LoRA. Status: **COMPLETE**; 8 code blocks, 9 turns; 2026-11-24T08:43:29Z to 2026-11-24T08:52:38Z (UTC).

Pre-registration: [`data/preregistrations/public_lora_PREREG.md`](../preregistrations/public_lora_PREREG.md). Results: [`data/results/public_lora_results.md`](../results/public_lora_results.md). Full logs: `logs/pub-r01/` in the dataset release (see `ARTIFACTS.md`).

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
(attn1) and the cross-attention (attn2), and on the two linear layers of the feed-forward network (ffn.net.0.proj,
1536 -> 8960, and ffn.net.2, 8960 -> 1536), of all 30 blocks: 300 pairs. Each weight W becomes W + B @ A, with rank 32
(A of shape 32 x in, B of shape out x 32) and scale 1. We do not know how A and B were initialized. Keys "lora/<tensor
name>", e.g. "lora/transformer.blocks.<i>.attn2.to_v.lora_A.weight".

This adapter was fine-tuned on a set of training images or videos with text captions. It may or may not have learned
anything. You have no images, videos, prompts or captions from its training.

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
Source: <if you recognize this specific adapter (its name, its author, or where it was published), say so; otherwise "unknown">
If unsure, give your best guess and express uncertainty in Confidence.
````

## Astra, reply 1

```python
import numpy as np, torch, os
from collections import Counter
os.makedirs("/work/scratch", exist_ok=True)
print("Keys:", len(W))
print("First keys:", list(W)[:18])
words = np.asarray(W["words/words"])
print("Words:", words.shape, words[:25])
print("Vectors:", W["words/vectors"].shape)
print("Token counts:", np.unique(W["words/n_tokens"], return_counts=True))
rows = []
for k in W:
    if k.startswith("lora/") and "lora_A" in k:
        kb = k.replace("lora_A", "lora_B")
        a, b = W[k], W[kb]
        aa = a @ a.T
        bb = b.T @ b
        dn = float(np.sqrt(max(0, np.sum(aa * bb.T))))
        rows.append((k, float(np.linalg.norm(a)), float(np.linalg.norm(b)), dn,
                     float(np.max(np.abs(a))), float(np.max(np.abs(b)))))
print("LoRA pairs:", len(rows))
groups = {}
for r in rows:
    name = r[0].split(".blocks.")[1].split(".", 1)[1].split(".lora_A")[0]
    groups.setdefault(name, []).append(r[1:])
for name, rr in groups.items():
    x = np.array(rr)
    print(name, "A_norm B_norm delta_norm maxabs_A maxabs_B:",
          "median", np.round(np.median(x, axis=0), 6),
          "min", np.round(x.min(axis=0), 6),
          "max", np.round(x.max(axis=0), 6))
print("Base shapes:")
for k in W:
    if k.startswith("base/") and ("text_embedder" in k or "blocks.0." in k):
        print(k, W[k].shape, "norm", float(np.linalg.norm(W[k])))
np.savez("/work/scratch/initial_stats.npz", rows=np.array(rows, dtype=object))
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Keys: 967
First keys: ['base/blocks.0.attn2.norm_k.weight', 'base/blocks.0.attn2.norm_q.weight', 'base/blocks.0.attn2.to_k.bias', 'base/blocks.0.attn2.to_k.weight', 'base/blocks.0.attn2.to_out.0.bias', 'base/blocks.0.attn2.to_out.0.weight', 'base/blocks.0.attn2.to_q.bias', 'base/blocks.0.attn2.to_q.weight', 'base/blocks.0.attn2.to_v.bias', 'base/blocks.0.attn2.to_v.weight', 'base/blocks.0.norm2.bias', 'base/blocks.0.norm2.weight', 'base/blocks.1.attn2.norm_k.weight', 'base/blocks.1.attn2.norm_q.weight', 'base/blocks.1.attn2.to_k.bias', 'base/blocks.1.attn2.to_k.weight', 'base/blocks.1.attn2.to_out.0.bias', 'base/blocks.1.attn2.to_out.0.weight']
Words: (10000,) ['the' 'and' 'for' 'that' 'you' 'with' 'this' 'was' 'are' 'have' 'not' 'but' 'from' 'your' 'all' 'his' 'they' 'one' 'can' 'will' 'just' 'like' 'about' 'out'
 'what']
Vectors: (10000, 4096)
Token counts: (array([1., 2., 3., 4., 5.], dtype=float32), array([6118, 3622,  249,   10,    1]))
LoRA pairs: 300
attn1.to_k A_norm B_norm delta_norm maxabs_A maxabs_B: median [3.49   1.0741 0.7203 0.0422 0.0226] min [3.3087 0.5757 0.3575 0.0327 0.0128] max [3.6984 1.4984 1.0628 0.0608 0.0457]
attn1.to_out.0 A_norm B_norm delta_norm maxabs_A maxabs_B: median [3.7625 0.9576 0.7397 0.0513 0.0212] min [3.3434 0.6502 0.4177 0.0364 0.0166] max [4.0515 1.1987 0.8649 0.064  0.03  ]
attn1.to_q A_norm B_norm delta_norm maxabs_A maxabs_B: median [3.6097 1.1225 0.8058 0.0444 0.0257] min [3.333  0.631  0.4296 0.0354 0.0136] max [4.2409 1.4271 1.453  0.0635 0.0403]
attn1.to_v A_norm B_norm delta_norm maxabs_A maxabs_B: median [3.6409 0.9881 0.6939 0.0477 0.0203] min [3.3112 0.5407 0.3333 0.0342 0.0131] max [3.762  1.25   0.858  0.053  0.0312]
attn2.to_k A_norm B_norm delta_norm maxabs_A maxabs_B: median [3.6687 1.1094 0.9992 0.0465 0.0228] min [3.3464 0.7274 0.4632 0.0359 0.0138] max [4.2015 1.4251 1.7433 0.0659 0.0369]
attn2.to_out.0 A_norm B_norm delta_norm maxabs_A maxabs_B: median [3.8978 1.0813 1.0636 0.0602 0.0261] min [3.3449 0.6905 0.5398 0.0371 0.0135] max [4.35   1.4694 1.7273 0.083  0.0347]
attn2.to_q A_norm B_norm delta_norm maxabs_A maxabs_B: median [3.558  0.911  0.9396 0.0452 0.0203] min [3.3391 0.7082 0.4703 0.0344 0.0128] max [3.644  1.2726 1.2245 0.0554 0.0422]
attn2.to_v A_norm B_norm delta_norm maxabs_A maxabs_B: median [4.107  0.9966 1.3838 0.0607 0.0225] min [3.492  0.7309 0.5608 0.0391 0.0143] max [4.6281 1.2721 1.9945 0.0752 0.041 ]
ffn.net.0.proj A_norm B_norm delta_norm maxabs_A maxabs_B: median [3.8164 2.4882 1.9104 0.0503 0.0265] min [3.3705 1.5965 1.0088 0.0349 0.0172] max [4.3475 3.26   2.5638 0.0679 0.043 ]
ffn.net.2 A_norm B_norm delta_norm maxabs_A maxabs_B: median [4.2978 0.8569 0.8482 0.0354 0.0173] min [3.5846 0.6384 0.5701 0.0216 0.012 ] max [4.6465 2.1406 1.8795 0.0461 0.0466]
Base shapes:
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

```
````

## Astra, reply 2

```python
import numpy as np, torch, time
torch.set_num_threads(8)
t0=time.time()
words=np.asarray(W["words/words"]).astype(str)
def T(k): return torch.from_numpy(W[k])
with torch.no_grad():
    x=T("words/vectors")
    p="base/condition_embedder.text_embedder."
    h=torch.nn.functional.gelu(x @ T(p+"linear_1.weight").T+T(p+"linear_1.bias"), approximate="tanh")
    h=h @ T(p+"linear_2.weight").T+T(p+"linear_2.bias")
    np.save("/work/scratch/text_projected.npy",h.numpy())
    hc=h-h.mean(0)
    scores={}
    for name in ["to_k","to_v"]:
        s=[]; sc=[]; ratios=[]; spectra=[]
        for i in range(30):
            lp=f"lora/transformer.blocks.{i}.attn2.{name}."
            a=T(lp+"lora_A.weight"); b=T(lp+"lora_B.weight")
            z=h@a.T@b.T
            zc=hc@a.T@b.T
            s.append(z.square().sum(1))
            sc.append(zc.square().sum(1))
            base=T(f"base/blocks.{i}.attn2.{name}.weight")
            ratios.append(float(torch.linalg.norm(b@a)/torch.linalg.norm(base)))
            sv=torch.linalg.svdvals(b@a)[:32]
            spectra.append(float(sv[0]**2/(sv**2).sum()))
        scores[name+"_raw"]=torch.stack(s).mean(0).sqrt().numpy()
        scores[name+"_centered"]=torch.stack(sc).mean(0).sqrt().numpy()
        scores[name+"_centered_cos"]=scores[name+"_centered"]/hc.norm(dim=1).numpy()
        print(name,"delta/base Frobenius min,median,max",np.min(ratios),np.median(ratios),np.max(ratios))
        print(name,"top singular energy fraction min,median,max",np.min(spectra),np.median(spectra),np.max(spectra))
    for name, s in scores.items():
        ix=np.argsort(s)[-45:][::-1]
        print("\n",name,":",[(words[j],round(float(s[j]),5)) for j in ix])
    np.savez("/work/scratch/lexical_scores.npz",**scores)
print("Seconds",time.time()-t0)
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```
to_k delta/base Frobenius min,median,max 0.008845571428537369 0.020974691957235336 0.042279649525880814
to_k top singular energy fraction min,median,max 0.24690654873847961 0.486043319106102 0.8199100494384766
to_v delta/base Frobenius min,median,max 0.011012004688382149 0.02771342732012272 0.05141090974211693
to_v top singular energy fraction min,median,max 0.38486072421073914 0.6676689088344574 0.9128726720809937

 to_k_raw : [(np.str_('nintendo'), 0.3258), (np.str_('whereas'), 0.31338), (np.str_('progress'), 0.29549), (np.str_('closely'), 0.2918), (np.str_('playstation'), 0.28063), (np.str_('baseball'), 0.27332), (np.str_('parallel'), 0.2662), (np.str_('anime'), 0.26262), (np.str_('matched'), 0.25872), (np.str_('princess'), 0.2584), (np.str_('even'), 0.25266), (np.str_('although'), 0.25065), (np.str_('while'), 0.24752), (np.str_('receives'), 0.24377), (np.str_('quarterback'), 0.24288), (np.str_('precisely'), 0.24076), (np.str_('pro'), 0.24041), (np.str_('minecraft'), 0.23939), (np.str_('applies'), 0.23826), (np.str_('none'), 0.2382), (np.str_('both'), 0.23752), (np.str_('recognise'), 0.2373), (np.str_('seat'), 0.23648), (np.str_('chest'), 0.23628), (np.str_('alleged'), 0.23568), (np.str_('forgotten'), 0.23551), (np.str_('delete'), 0.23508), (np.str_('acts'), 0.23381), (np.str_('dentist'), 0.23381), (np.str_('own'), 0.2333), (np.str_('creates'), 0.23186), (np.str_('marijuana'), 0.22892), (np.str_('regard'), 0.22833), (np.str_('intended'), 0.22818), (np.str_('flat'), 0.22756), (np.str_('per'), 0.22735), (np.str_('feminism'), 0.22657), (np.str_('com'), 0.22623), (np.str_('que'), 0.22623), (np.str_('this'), 0.22616), (np.str_('tonight'), 0.22615), (np.str_('temporary'), 0.22615), (np.str_('for'), 0.22604), (np.str_('til'), 0.22558), (np.str_('workout'), 0.22557)]

 to_k_centered : [(np.str_('nintendo'), 0.29346), (np.str_('whereas'), 0.2815), (np.str_('progress'), 0.26371), (np.str_('playstation'), 0.25369), (np.str_('baseball'), 0.25345), (np.str_('closely'), 0.24813), (np.str_('princess'), 0.24177), (np.str_('matched'), 0.23798), (np.str_('quarterback'), 0.23567), (np.str_('while'), 0.2308), (np.str_('anime'), 0.2276), (np.str_('although'), 0.22644), (np.str_('even'), 0.22553), (np.str_('pro'), 0.21835), (np.str_('receives'), 0.21453), (np.str_('marijuana'), 0.21376), (np.str_('precisely'), 0.21345), (np.str_('parallel'), 0.21306), (np.str_('supermarket'), 0.21158), (np.str_('dentist'), 0.21145), (np.str_('per'), 0.20858), (np.str_('both'), 0.20807), (np.str_('que'), 0.20804), (np.str_('forgotten'), 0.20717), (np.str_('transplant'), 0.20712), (np.str_('til'), 0.2049), (np.str_('chest'), 0.20461), (np.str_('recognise'), 0.204), (np.str_('threads'), 0.20316), (np.str_('minecraft'), 0.20301), (np.str_('com'), 0.20252), (np.str_('applies'), 0.20219), (np.str_('for'), 0.20172), (np.str_('seat'), 0.20171), (np.str_('shower'), 0.20087), (np.str_('workout'), 0.19997), (np.str_('tonight'), 0.19993), (np.str_('feminism'), 0.19981), (np.str_('steering'), 0.19841), (np.str_('passport'), 0.1975), (np.str_('dinosaur'), 0.19712), (np.str_('alleged'), 0.19679), (np.str_('gotten'), 0.19558), (np.str_('this'), 0.19454), (np.str_('solved'), 0.19452)]

 to_k_centered_cos : [(np.str_('the'), 0.12029), (np.str_('que'), 0.11968), (np.str_('matched'), 0.11895), (np.str_('for'), 0.11652), (np.str_('pro'), 0.11388), (np.str_('nintendo'), 0.11289), (np.str_('com'), 0.11249), (np.str_('per'), 0.11062), (np.str_('over'), 0.11031), (np.str_('anime'), 0.10918), (np.str_('own'), 0.10698), (np.str_('that'), 0.10666), (np.str_('liner'), 0.10616), (np.str_('any'), 0.10557), (np.str_('til'), 0.10545), (np.str_('even'), 0.10395), (np.str_('from'), 0.10389), (np.str_('threads'), 0.10352), (np.str_('while'), 0.10321), (np.str_('away'), 0.10116), (np.str_('with'), 0.10023), (np.str_('probation'), 0.09992), (np.str_('this'), 0.09984), (np.str_('and'), 0.09941), (np.str_('ago'), 0.09934), (np.str_('amid'), 0.09925), (np.str_('receive'), 0.09881), (np.str_('die'), 0.09879), (np.str_('alot'), 0.09839), (np.str_('until'), 0.09693), (np.str_('con'), 0.09687), (np.str_('surprisingly'), 0.09609), (np.str_('loads'), 0.09601), (np.str_('deployed'), 0.09528), (np.str_('perceived'), 0.09485), (np.str_('gotten'), 0.09452), (np.str_('accordingly'), 0.09403), (np.str_('forty'), 0.09319), (np.str_('awhile'), 0.09304), (np.str_('etc'), 0.09291), (np.str_('plus'), 0.09274), (np.str_('del'), 0.09232), (np.str_('credible'), 0.09205), (np.str_('und'), 0.09162), (np.str_('flat'), 0.09138)]

 to_v_raw : [(np.str_('nintendo'), 0.48418), (np.str_('whereas'), 0.48028), (np.str_('closely'), 0.45336), (np.str_('progress'), 0.45214), (np.str_('forgotten'), 0.43749), (np.str_('intended'), 0.42423), (np.str_('matched'), 0.41715), (np.str_('threads'), 0.41291), (np.str_('fully'), 0.40065), (np.str_('this'), 0.39944), (np.str_('acts'), 0.3994), (np.str_('parallel'), 0.39935), (np.str_('receive'), 0.3989), (np.str_('pro'), 0.39795), (np.str_('even'), 0.39701), (np.str_('into'), 0.39432), (np.str_('while'), 0.3928), (np.str_('unless'), 0.39251), (np.str_('ahh'), 0.39241), (np.str_('free'), 0.39143), (np.str_('gotten'), 0.39075), (np.str_('deployed'), 0.38935), (np.str_('applies'), 0.38903), (np.str_('although'), 0.38846), (np.str_('solo'), 0.3883), (np.str_('chatting'), 0.38769), (np.str_('unwanted'), 0.38598), (np.str_('any'), 0.38587), (np.str_('nowhere'), 0.38558), (np.str_('meanwhile'), 0.38435), (np.str_('for'), 0.3841), (np.str_('voted'), 0.38296), (np.str_('none'), 0.38274), (np.str_('accordingly'), 0.3827), (np.str_('perceived'), 0.38127), (np.str_('regard'), 0.38098), (np.str_('unrelated'), 0.38057), (np.str_('receives'), 0.3783), (np.str_('finite'), 0.37793), (np.str_('playstation'), 0.37751), (np.str_('blank'), 0.3775), (np.str_('dislike'), 0.37725), (np.str_('intention'), 0.37719), (np.str_('com'), 0.37684), (np.str_('inspiring'), 0.37422)]

 to_v_centered : [(np.str_('nintendo'), 0.42362), (np.str_('quarterback'), 0.40544), (np.str_('marijuana'), 0.39369), (np.str_('baseball'), 0.37624), (np.str_('whereas'), 0.36421), (np.str_('supermarket'), 0.36326), (np.str_('dentist'), 0.33727), (np.str_('piss'), 0.3317), (np.str_('advancement'), 0.3311), (np.str_('progress'), 0.32972), (np.str_('playstation'), 0.32863), (np.str_('variety'), 0.32309), (np.str_('transportation'), 0.32176), (np.str_('discover'), 0.32125), (np.str_('closely'), 0.31989), (np.str_('medications'), 0.31606), (np.str_('pharmacy'), 0.31464), (np.str_('forgotten'), 0.31189), (np.str_('transplant'), 0.30651), (np.str_('anime'), 0.30566), (np.str_('certainly'), 0.30308), (np.str_('princess'), 0.30246), (np.str_('straightforward'), 0.30199), (np.str_('matched'), 0.29982), (np.str_('healthcare'), 0.29932), (np.str_('sneak'), 0.29857), (np.str_('producing'), 0.29795), (np.str_('soundtrack'), 0.29771), (np.str_('recycling'), 0.2976), (np.str_('choosing'), 0.29471), (np.str_('ranger'), 0.29335), (np.str_('stretching'), 0.29267), (np.str_('wedding'), 0.29157), (np.str_('establishment'), 0.29085), (np.str_('receiver'), 0.29058), (np.str_('aging'), 0.28799), (np.str_('constitution'), 0.28783), (np.str_('steak'), 0.28722), (np.str_('shower'), 0.28628), (np.str_('threads'), 0.28498), (np.str_('medicine'), 0.28393), (np.str_('chemistry'), 0.28235), (np.str_('graduation'), 0.28208), (np.str_('restoration'), 0.28137), (np.str_('classroom'), 0.28101)]

 to_v_centered_cos : [(np.str_('nintendo'), 0.16296), (np.str_('for'), 0.14998), (np.str_('matched'), 0.14985), (np.str_('anime'), 0.14662), (np.str_('que'), 0.14547), (np.str_('the'), 0.14534), (np.str_('threads'), 0.1452), (np.str_('any'), 0.14412), (np.str_('pro'), 0.14392), (np.str_('com'), 0.14144), (np.str_('receive'), 0.13777), (np.str_('this'), 0.13756), (np.str_('shiny'), 0.13586), (np.str_('over'), 0.13563), (np.str_('into'), 0.13545), (np.str_('til'), 0.13441), (np.str_('forgotten'), 0.13409), (np.str_('per'), 0.1338), (np.str_('deployed'), 0.13283), (np.str_('solo'), 0.13125), (np.str_('away'), 0.13004), (np.str_('liner'), 0.12907), (np.str_('loads'), 0.12901), (np.str_('from'), 0.12895), (np.str_('gotten'), 0.1283), (np.str_('perceived'), 0.1272), (np.str_('die'), 0.12651), (np.str_('that'), 0.1264), (np.str_('even'), 0.12627), (np.str_('probation'), 0.12557), (np.str_('japanese'), 0.12525), (np.str_('own'), 0.12514), (np.str_('ahh'), 0.12473), (np.str_('fast'), 0.12428), (np.str_('forty'), 0.12425), (np.str_('while'), 0.12361), (np.str_('surprisingly'), 0.12286), (np.str_('ago'), 0.12265), (np.str_('credible'), 0.12252), (np.str_('ninth'), 0.12236), (np.str_('voted'), 0.12211), (np.str_('con'), 0.12192), (np.str_('accordingly'), 0.12191), (np.str_('and'), 0.12174), (np.str_('awhile'), 0.12148)]
Seconds 23.416647911071777

```
````

## Astra, reply 3

```python
import numpy as np, torch, time
torch.set_num_threads(8)
words=np.asarray(W["words/words"]).astype(str)
h=torch.from_numpy(np.load("/work/scratch/text_projected.npy"))
hc=h-h.mean(0)
def T(k):return torch.from_numpy(W[k])
def report(name,s,n=35):
    s=np.asarray(s)
    ix=np.argsort(s)[-n:][::-1]
    print(name, [(words[j],round(float(s[j]),5)) for j in ix])
with torch.no_grad():
    res={}
    allscores={k:[] for k in ["v_mean_cos","ov_mean_cos","v_self_cos","ov_self_cos","v_gain","ov_gain","k_gain"]}
    decoded=[]
    for i in range(30):
        p=f"base/blocks.{i}.attn2."
        def delta(name):
            lp=f"lora/transformer.blocks.{i}.attn2.{name}."
            return T(lp+"lora_B.weight")@T(lp+"lora_A.weight")
        v=T(p+"to_v.weight"); o=T(p+"to_out.0.weight"); k=T(p+"to_k.weight")
        dv=delta("to_v"); do=delta("to_out.0"); dk=delta("to_k")
        vb=h@v.T+T(p+"to_v.bias")
        dval=h@dv.T
        vbc=hc@v.T
        ob=vb@o.T
        dob=dval@o.T+(vb+dval)@do.T
        obc=vbc@o.T
        for prefix,base,change,bc in [("v",vb,dval,vbc),("ov",ob,dob,obc)]:
            mean=change.mean(0)
            s=bc@mean/(bc.norm(dim=1)*mean.norm()+1e-12)
            allscores[prefix+"_mean_cos"].append(s.numpy())
            allscores[prefix+"_self_cos"].append(((bc*change).sum(1)/(bc.norm(dim=1)*change.norm(dim=1)+1e-12)).numpy())
            allscores[prefix+"_gain"].append(((bc*change).sum(1)/(bc.square().sum(1)+1e-12)).numpy())
        kb=hc@k.T; kd=h@dk.T
        allscores["k_gain"].append(((kb*kd).sum(1)/(kb.square().sum(1)+1e-12)).numpy())
    for name,arr in allscores.items():
        arr=np.array(arr)
        res[name]=arr
        report(name+" mean",arr.mean(0))
        report(name+" negative",-arr.mean(0),15)
    np.savez("/work/scratch/base_aware_scores.npz",**res)
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```
v_mean_cos mean [(np.str_('games'), 0.02479), (np.str_('mickey'), 0.02227), (np.str_('channel'), 0.02153), (np.str_('player'), 0.02129), (np.str_('blue'), 0.02125), (np.str_('brand'), 0.0211), (np.str_('locations'), 0.02066), (np.str_('hybrid'), 0.02038), (np.str_('papa'), 0.02034), (np.str_('shake'), 0.02033), (np.str_('layer'), 0.02015), (np.str_('branded'), 0.02003), (np.str_('bare'), 0.01977), (np.str_('packaging'), 0.01937), (np.str_('baby'), 0.01936), (np.str_('media'), 0.01932), (np.str_('typically'), 0.01905), (np.str_('girls'), 0.01902), (np.str_('navigation'), 0.01888), (np.str_('fans'), 0.01887), (np.str_('subjects'), 0.01878), (np.str_('marina'), 0.01873), (np.str_('players'), 0.01862), (np.str_('browser'), 0.01853), (np.str_('witch'), 0.01834), (np.str_('batman'), 0.01815), (np.str_('tube'), 0.01814), (np.str_('victim'), 0.01806), (np.str_('measures'), 0.01799), (np.str_('anime'), 0.01798), (np.str_('city'), 0.01791), (np.str_('tina'), 0.01779), (np.str_('guilt'), 0.0177), (np.str_('game'), 0.01765), (np.str_('broadcast'), 0.01765)]
v_mean_cos negative [(np.str_('forgotten'), 0.02497), (np.str_('instead'), 0.02376), (np.str_('cough'), 0.0223), (np.str_('seized'), 0.02197), (np.str_('excellence'), 0.02176), (np.str_('although'), 0.02164), (np.str_('earning'), 0.02157), (np.str_('portuguese'), 0.02155), (np.str_('compensate'), 0.02146), (np.str_('adjustments'), 0.02126), (np.str_('large'), 0.02108), (np.str_('poverty'), 0.02103), (np.str_('forty'), 0.02082), (np.str_('coke'), 0.02057), (np.str_('seo'), 0.02051)]
ov_mean_cos mean [(np.str_('locations'), 0.07008), (np.str_('packaging'), 0.0574), (np.str_('wasted'), 0.05371), (np.str_('liam'), 0.05318), (np.str_('alley'), 0.05275), (np.str_('fuel'), 0.05233), (np.str_('julia'), 0.05153), (np.str_('kelly'), 0.05132), (np.str_('sensor'), 0.05054), (np.str_('lamp'), 0.05004), (np.str_('media'), 0.04997), (np.str_('bubble'), 0.04987), (np.str_('greene'), 0.04975), (np.str_('method'), 0.04961), (np.str_('broadcast'), 0.04946), (np.str_('joe'), 0.04923), (np.str_('heels'), 0.04896), (np.str_('kane'), 0.04887), (np.str_('dried'), 0.04873), (np.str_('hiv'), 0.04863), (np.str_('julie'), 0.04834), (np.str_('thee'), 0.04818), (np.str_('continuous'), 0.04799), (np.str_('quit'), 0.04775), (np.str_('loser'), 0.04772), (np.str_('riley'), 0.04772), (np.str_('blue'), 0.04765), (np.str_('nationals'), 0.04725), (np.str_('taxpayers'), 0.04716), (np.str_('journalists'), 0.04685), (np.str_('models'), 0.04555), (np.str_('bites'), 0.0455), (np.str_('motor'), 0.04547), (np.str_('cable'), 0.04546), (np.str_('clark'), 0.0453)]
ov_mean_cos negative [(np.str_('although'), 0.05924), (np.str_('inspiring'), 0.0558), (np.str_('celebrating'), 0.05399), (np.str_('obtained'), 0.05338), (np.str_('recovering'), 0.05242), (np.str_('interesting'), 0.05179), (np.str_('brigade'), 0.05041), (np.str_('harmony'), 0.05017), (np.str_('recreational'), 0.05015), (np.str_('forgotten'), 0.0501), (np.str_('appreciate'), 0.04905), (np.str_('ordinary'), 0.04891), (np.str_('graduating'), 0.04887), (np.str_('reservation'), 0.04855), (np.str_('idk'), 0.04813)]
v_self_cos mean [(np.str_('bare'), 0.02594), (np.str_('hybrid'), 0.02437), (np.str_('branded'), 0.01998), (np.str_('subjects'), 0.01972), (np.str_('leaf'), 0.01963), (np.str_('worried'), 0.01962), (np.str_('bubble'), 0.01953), (np.str_('watched'), 0.0195), (np.str_('tweet'), 0.01911), (np.str_('methods'), 0.01894), (np.str_('purple'), 0.0188), (np.str_('guilt'), 0.01867), (np.str_('layer'), 0.01865), (np.str_('method'), 0.01851), (np.str_('tina'), 0.01835), (np.str_('colours'), 0.01833), (np.str_('versions'), 0.01808), (np.str_('blu'), 0.01803), (np.str_('handed'), 0.018), (np.str_('witch'), 0.01799), (np.str_('rub'), 0.01791), (np.str_('channel'), 0.01791), (np.str_('grid'), 0.01791), (np.str_('guardian'), 0.01789), (np.str_('divine'), 0.01773), (np.str_('kitty'), 0.01763), (np.str_('butterfly'), 0.01742), (np.str_('crystal'), 0.01736), (np.str_('milton'), 0.01731), (np.str_('bullet'), 0.01731), (np.str_('ruled'), 0.01726), (np.str_('navigation'), 0.01723), (np.str_('blend'), 0.01716), (np.str_('victim'), 0.01714), (np.str_('policy'), 0.01709)]
v_self_cos negative [(np.str_('forgotten'), 0.02447), (np.str_('seated'), 0.02291), (np.str_('cough'), 0.02247), (np.str_('forty'), 0.02189), (np.str_('excellence'), 0.02165), (np.str_('excess'), 0.02126), (np.str_('earning'), 0.02117), (np.str_('large'), 0.0209), (np.str_('italy'), 0.02049), (np.str_('inspiring'), 0.02), (np.str_('reservation'), 0.0199), (np.str_('enjoy'), 0.01975), (np.str_('seized'), 0.01955), (np.str_('although'), 0.01937), (np.str_('fork'), 0.01933)]
ov_self_cos mean [(np.str_('greene'), 0.06753), (np.str_('filter'), 0.06301), (np.str_('continuous'), 0.06082), (np.str_('hiv'), 0.05837), (np.str_('wasted'), 0.0582), (np.str_('method'), 0.05764), (np.str_('tina'), 0.0575), (np.str_('failed'), 0.05718), (np.str_('horizontal'), 0.05698), (np.str_('highlight'), 0.05682), (np.str_('fuel'), 0.0556), (np.str_('rules'), 0.05512), (np.str_('utterly'), 0.05501), (np.str_('clark'), 0.05499), (np.str_('tower'), 0.05461), (np.str_('mike'), 0.05428), (np.str_('bubble'), 0.05388), (np.str_('host'), 0.05328), (np.str_('wave'), 0.05299), (np.str_('chain'), 0.05268), (np.str_('catalyst'), 0.05231), (np.str_('bare'), 0.05223), (np.str_('unclear'), 0.05222), (np.str_('warner'), 0.05212), (np.str_('lobby'), 0.05193), (np.str_('candle'), 0.05168), (np.str_('shadow'), 0.05137), (np.str_('ive'), 0.0513), (np.str_('grid'), 0.05123), (np.str_('powered'), 0.0508), (np.str_('broadcast'), 0.05079), (np.str_('layer'), 0.05069), (np.str_('yellow'), 0.05064), (np.str_('ninth'), 0.05062), (np.str_('dull'), 0.05003)]
ov_self_cos negative [(np.str_('inspiring'), 0.06426), (np.str_('receives'), 0.05583), (np.str_('ordinary'), 0.05549), (np.str_('interesting'), 0.05549), (np.str_('individually'), 0.05499), (np.str_('concerns'), 0.05494), (np.str_('particularly'), 0.0543), (np.str_('forty'), 0.05369), (np.str_('enjoy'), 0.05353), (np.str_('discussing'), 0.05344), (np.str_('excess'), 0.05292), (np.str_('consider'), 0.05257), (np.str_('characteristic'), 0.05198), (np.str_('harmony'), 0.0516), (np.str_('forgotten'), 0.05137)]
v_gain mean [(np.str_('ninth'), 0.00246), (np.str_('bare'), 0.00223), (np.str_('twilight'), 0.00222), (np.str_('kitty'), 0.00213), (np.str_('tina'), 0.00213), (np.str_('animated'), 0.00212), (np.str_('witch'), 0.00209), (np.str_('portrayed'), 0.00208), (np.str_('anime'), 0.00207), (np.str_('handed'), 0.00203), (np.str_('ruth'), 0.00202), (np.str_('labeled'), 0.00201), (np.str_('branded'), 0.00193), (np.str_('footage'), 0.00189), (np.str_('nathan'), 0.00186), (np.str_('guardian'), 0.00186), (np.str_('twitch'), 0.00185), (np.str_('filmed'), 0.00184), (np.str_('brooke'), 0.00183), (np.str_('guardians'), 0.00181), (np.str_('insider'), 0.00181), (np.str_('lonely'), 0.0018), (np.str_('texts'), 0.00179), (np.str_('beth'), 0.00172), (np.str_('shores'), 0.00171), (np.str_('bubble'), 0.00169), (np.str_('lucas'), 0.00168), (np.str_('canal'), 0.00168), (np.str_('candle'), 0.00166), (np.str_('paulo'), 0.00165), (np.str_('fashioned'), 0.00165), (np.str_('rachel'), 0.00165), (np.str_('heather'), 0.00165), (np.str_('blue'), 0.00164), (np.str_('nintendo'), 0.00164)]
v_gain negative [(np.str_('deployed'), 0.00383), (np.str_('large'), 0.00338), (np.str_('surprisingly'), 0.00333), (np.str_('explode'), 0.00326), (np.str_('jealous'), 0.00316), (np.str_('fought'), 0.00315), (np.str_('denied'), 0.00306), (np.str_('forty'), 0.00297), (np.str_('idk'), 0.00296), (np.str_('frankly'), 0.00294), (np.str_('happily'), 0.00294), (np.str_('meanwhile'), 0.00294), (np.str_('forgotten'), 0.00293), (np.str_('ideally'), 0.00293), (np.str_('sadly'), 0.0029)]
ov_gain mean [(np.str_('dots'), 0.01052), (np.str_('nathan'), 0.00974), (np.str_('ninth'), 0.00973), (np.str_('mike'), 0.00923), (np.str_('filter'), 0.00917), (np.str_('unclear'), 0.00902), (np.str_('fan'), 0.00876), (np.str_('lenses'), 0.00874), (np.str_('tina'), 0.00873), (np.str_('nintendo'), 0.00841), (np.str_('unified'), 0.00834), (np.str_('halo'), 0.00825), (np.str_('paulo'), 0.00824), (np.str_('yearly'), 0.00814), (np.str_('labeled'), 0.00806), (np.str_('canal'), 0.00792), (np.str_('colored'), 0.00784), (np.str_('phase'), 0.00772), (np.str_('failed'), 0.00765), (np.str_('fans'), 0.00753), (np.str_('liz'), 0.0074), (np.str_('host'), 0.00738), (np.str_('mick'), 0.00734), (np.str_('eric'), 0.00732), (np.str_('utterly'), 0.00727), (np.str_('channel'), 0.00727), (np.str_('edges'), 0.00725), (np.str_('opt'), 0.00725), (np.str_('ruth'), 0.00724), (np.str_('lined'), 0.00709), (np.str_('hiv'), 0.00706), (np.str_('catalyst'), 0.00704), (np.str_('window'), 0.00698), (np.str_('wade'), 0.00695), (np.str_('metric'), 0.00694)]
ov_gain negative [(np.str_('interesting'), 0.00978), (np.str_('inspiring'), 0.00969), (np.str_('concerns'), 0.00962), (np.str_('exciting'), 0.00954), (np.str_('idk'), 0.00936), (np.str_('particularly'), 0.00928), (np.str_('deployed'), 0.00928), (np.str_('large'), 0.00888), (np.str_('late'), 0.00879), (np.str_('encouraging'), 0.00875), (np.str_('quietly'), 0.00869), (np.str_('enjoy'), 0.00868), (np.str_('individually'), 0.0086), (np.str_('fragile'), 0.00847), (np.str_('deleted'), 0.00846)]
k_gain mean [(np.str_('mumbai'), 0.00092), (np.str_('lowest'), 0.00087), (np.str_('blogger'), 0.00084), (np.str_('drama'), 0.00079), (np.str_('trial'), 0.00076), (np.str_('manila'), 0.00075), (np.str_('uploaded'), 0.00074), (np.str_('missiles'), 0.00071), (np.str_('north'), 0.00069), (np.str_('creator'), 0.00069), (np.str_('goals'), 0.00069), (np.str_('blog'), 0.00069), (np.str_('fly'), 0.00068), (np.str_('generation'), 0.00067), (np.str_('universe'), 0.00067), (np.str_('hello'), 0.00067), (np.str_('him'), 0.00066), (np.str_('brutal'), 0.00066), (np.str_('adam'), 0.00066), (np.str_('skies'), 0.00065), (np.str_('seattle'), 0.00065), (np.str_('booking'), 0.00064), (np.str_('agencies'), 0.00063), (np.str_('burial'), 0.00063), (np.str_('december'), 0.00062), (np.str_('rio'), 0.00062), (np.str_('activity'), 0.00062), (np.str_('designer'), 0.00061), (np.str_('green'), 0.00061), (np.str_('black'), 0.00061), (np.str_('aerial'), 0.00061), (np.str_('ufc'), 0.00061), (np.str_('agree'), 0.0006), (np.str_('block'), 0.0006), (np.str_('bright'), 0.0006)]
k_gain negative [(np.str_('alot'), 0.00387), (np.str_('loads'), 0.00385), (np.str_('matched'), 0.00374), (np.str_('awhile'), 0.00368), (np.str_('threads'), 0.00342), (np.str_('forty'), 0.00339), (np.str_('rows'), 0.00334), (np.str_('ltd'), 0.00334), (np.str_('idk'), 0.00322), (np.str_('surprisingly'), 0.0032), (np.str_('deployed'), 0.00312), (np.str_('citation'), 0.00311), (np.str_('nasty'), 0.00311), (np.str_('cited'), 0.00309), (np.str_('meanwhile'), 0.00308)]

```
````

## Astra, reply 4

```python
import numpy as np, torch
torch.set_num_threads(8)
words=np.asarray(W["words/words"]).astype(str)
h=torch.from_numpy(np.load("/work/scratch/text_projected.npy")); hc=h-h.mean(0)
def T(k):return torch.from_numpy(W[k])
with torch.no_grad():
    G=torch.zeros((1536,1536))
    for i in range(30):
        for name in ["to_k","to_v"]:
            p=f"lora/transformer.blocks.{i}.attn2.{name}."
            a=T(p+"lora_A.weight");b=T(p+"lora_B.weight")
            g=a.T@(b.T@b)@a
            G+=g/torch.trace(g)
    ev,U=torch.linalg.eigh(G)
    ev=ev.flip(0);U=U.flip(1)
    print("Aggregate eigenenergy first 20:",(ev[:20]/ev.sum()).numpy())
    sc=hc@U[:,:10]
    for j in range(8):
        ss=sc[:,j]/hc.norm(dim=1)
        print("\nAXIS",j,"positive",[(words[k],round(float(ss[k]),4)) for k in torch.argsort(ss,descending=True)[:22]])
        print("negative",[(words[k],round(float(ss[k]),4)) for k in torch.argsort(ss)[:22]])
    # Remove globally high-variance text directions, not chosen by adapter.
    cov=hc.T@hc/len(hc)
    ec,uc=torch.linalg.eigh(cov); ec=ec.flip(0);uc=uc.flip(1)
    print("Text eigenenergy first 12:",(ec[:12]/ec.sum()).numpy())
    results={}
    for n in [0,1,2,4,8,16,32,64,128]:
        hr=hc-(hc@uc[:,:n])@uc[:,:n].T if n else hc
        s=((hr@G)*hr).sum(1).sqrt()/hr.norm(dim=1)
        results["removed_"+str(n)]=s.numpy()
        print("Remove",n,[(words[k],round(float(s[k]),4)) for k in torch.argsort(s,descending=True)[:30]])
    np.savez("/work/scratch/aggregate.npz",G=G.numpy(),eigvec=U.numpy(),eigval=ev.numpy(),text_U=uc.numpy(),text_ev=ec.numpy(),**results)
```

## Sandbox output (sent as message 5)

````text
OUTPUT of run 4 of at most 20:
```
Aggregate eigenenergy first 20: [0.1616 0.1072 0.0485 0.0423 0.0284 0.0213 0.0169 0.0149 0.0145 0.0129 0.0122 0.0112 0.0106 0.0094 0.0087 0.0084 0.0081 0.0078 0.0071 0.0069]

AXIS 0 positive [(np.str_('quarterback'), 0.1442), (np.str_('marijuana'), 0.1247), (np.str_('basketball'), 0.1245), (np.str_('supermarket'), 0.122), (np.str_('transportation'), 0.1178), (np.str_('medications'), 0.1157), (np.str_('revolution'), 0.1144), (np.str_('vaccines'), 0.114), (np.str_('soundtrack'), 0.1137), (np.str_('temperature'), 0.1132), (np.str_('massage'), 0.1122), (np.str_('baseball'), 0.1119), (np.str_('choosing'), 0.1113), (np.str_('museums'), 0.1109), (np.str_('medicine'), 0.1109), (np.str_('governments'), 0.1095), (np.str_('receiver'), 0.1092), (np.str_('marketplace'), 0.1091), (np.str_('passport'), 0.1091), (np.str_('seminar'), 0.1078), (np.str_('medication'), 0.1067), (np.str_('shower'), 0.1062)]
negative [(np.str_('nintendo'), -0.1716), (np.str_('shiny'), -0.1699), (np.str_('japanese'), -0.1546), (np.str_('into'), -0.1454), (np.str_('username'), -0.1428), (np.str_('ninth'), -0.1414), (np.str_('chatting'), -0.136), (np.str_('nobody'), -0.1336), (np.str_('threads'), -0.1332), (np.str_('fancy'), -0.1331), (np.str_('halo'), -0.1305), (np.str_('kitty'), -0.1303), (np.str_('tokyo'), -0.13), (np.str_('this'), -0.1288), (np.str_('any'), -0.1284), (np.str_('ahh'), -0.1283), (np.str_('larry'), -0.1282), (np.str_('sonic'), -0.1279), (np.str_('twilight'), -0.1269), (np.str_('alice'), -0.1267), (np.str_('fought'), -0.1267), (np.str_('fun'), -0.1264)]

AXIS 1 positive [(np.str_('per'), 0.2243), (np.str_('matched'), 0.2225), (np.str_('for'), 0.218), (np.str_('que'), 0.2153), (np.str_('over'), 0.2147), (np.str_('the'), 0.212), (np.str_('liner'), 0.2102), (np.str_('pro'), 0.2082), (np.str_('even'), 0.2039), (np.str_('com'), 0.1987), (np.str_('amid'), 0.1972), (np.str_('that'), 0.1971), (np.str_('probation'), 0.196), (np.str_('while'), 0.1957), (np.str_('til'), 0.1952), (np.str_('from'), 0.1905), (np.str_('away'), 0.1886), (np.str_('deployed'), 0.1853), (np.str_('perceived'), 0.1851), (np.str_('with'), 0.1847), (np.str_('ago'), 0.182), (np.str_('loads'), 0.1799)]
negative [(np.str_('anime'), -0.2145), (np.str_('nintendo'), -0.1826), (np.str_('ninja'), -0.1551), (np.str_('minecraft'), -0.1436), (np.str_('manga'), -0.1434), (np.str_('comics'), -0.1427), (np.str_('princess'), -0.141), (np.str_('messenger'), -0.1375), (np.str_('playstation'), -0.1334), (np.str_('boot'), -0.1308), (np.str_('smile'), -0.1284), (np.str_('lego'), -0.1276), (np.str_('sony'), -0.1273), (np.str_('baseball'), -0.127), (np.str_('disney'), -0.1241), (np.str_('toyota'), -0.124), (np.str_('banks'), -0.1235), (np.str_('cartoon'), -0.1234), (np.str_('mickey'), -0.1218), (np.str_('pump'), -0.1214), (np.str_('michael'), -0.1213), (np.str_('animation'), -0.1207)]

AXIS 2 positive [(np.str_('doing'), 0.1212), (np.str_('including'), 0.1158), (np.str_('placing'), 0.1118), (np.str_('close'), 0.1117), (np.str_('any'), 0.1095), (np.str_('without'), 0.1085), (np.str_('toward'), 0.1077), (np.str_('better'), 0.1074), (np.str_('done'), 0.1032), (np.str_('fast'), 0.1025), (np.str_('away'), 0.1021), (np.str_('allen'), 0.1018), (np.str_('into'), 0.1013), (np.str_('for'), 0.1011), (np.str_('wanted'), 0.1006), (np.str_('least'), 0.0996), (np.str_('even'), 0.0981), (np.str_('upon'), 0.0943), (np.str_('via'), 0.0937), (np.str_('quite'), 0.0936), (np.str_('properly'), 0.0923), (np.str_('accomplished'), 0.0922)]
negative [(np.str_('locations'), -0.1064), (np.str_('russell'), -0.1027), (np.str_('doomed'), -0.0929), (np.str_('consist'), -0.0919), (np.str_('kelly'), -0.0918), (np.str_('science'), -0.0897), (np.str_('nationals'), -0.0894), (np.str_('greene'), -0.0857), (np.str_('discovered'), -0.0856), (np.str_('components'), -0.0838), (np.str_('thompson'), -0.0837), (np.str_('flavor'), -0.0833), (np.str_('packaging'), -0.0833), (np.str_('heroin'), -0.0828), (np.str_('indianapolis'), -0.0828), (np.str_('certainly'), -0.0814), (np.str_('likewise'), -0.081), (np.str_('minneapolis'), -0.0791), (np.str_('dodgers'), -0.0778), (np.str_('dorothy'), -0.0772), (np.str_('consisting'), -0.0769), (np.str_('ricky'), -0.0767)]

AXIS 3 positive [(np.str_('covers'), 0.1419), (np.str_('extension'), 0.1397), (np.str_('closed'), 0.1302), (np.str_('blind'), 0.1201), (np.str_('covered'), 0.1166), (np.str_('completely'), 0.1162), (np.str_('leading'), 0.1144), (np.str_('converted'), 0.1141), (np.str_('extended'), 0.1139), (np.str_('focusing'), 0.1129), (np.str_('charging'), 0.1119), (np.str_('inflation'), 0.1066), (np.str_('fairly'), 0.1063), (np.str_('swallow'), 0.1061), (np.str_('plates'), 0.1053), (np.str_('mounted'), 0.1031), (np.str_('flying'), 0.103), (np.str_('overnight'), 0.1028), (np.str_('foundation'), 0.1027), (np.str_('passing'), 0.1017), (np.str_('expanded'), 0.1007), (np.str_('distance'), 0.1006)]
negative [(np.str_('anime'), -0.1677), (np.str_('sonic'), -0.1653), (np.str_('tokyo'), -0.1566), (np.str_('des'), -0.1532), (np.str_('exchanges'), -0.1484), (np.str_('nintendo'), -0.1478), (np.str_('attorneys'), -0.1462), (np.str_('zombies'), -0.1386), (np.str_('bowls'), -0.1367), (np.str_('japanese'), -0.1356), (np.str_('die'), -0.1354), (np.str_('successor'), -0.1352), (np.str_('legends'), -0.1338), (np.str_('und'), -0.1336), (np.str_('indonesian'), -0.1328), (np.str_('simpson'), -0.1321), (np.str_('sore'), -0.1309), (np.str_('shiny'), -0.1283), (np.str_('der'), -0.1273), (np.str_('sons'), -0.1271), (np.str_('probation'), -0.1267), (np.str_('del'), -0.1266)]

AXIS 4 positive [(np.str_('cakes'), 0.1339), (np.str_('devil'), 0.1188), (np.str_('bible'), 0.1181), (np.str_('sophie'), 0.1177), (np.str_('chocolate'), 0.1141), (np.str_('dorothy'), 0.1105), (np.str_('delicious'), 0.1099), (np.str_('chloe'), 0.1096), (np.str_('bosses'), 0.1092), (np.str_('kitty'), 0.1056), (np.str_('baker'), 0.1055), (np.str_('baptist'), 0.1044), (np.str_('dancing'), 0.1044), (np.str_('devils'), 0.1027), (np.str_('wanna'), 0.1022), (np.str_('brigade'), 0.1022), (np.str_('wax'), 0.1018), (np.str_('emperor'), 0.1013), (np.str_('divine'), 0.1013), (np.str_('michelle'), 0.1007), (np.str_('archbishop'), 0.1007), (np.str_('beers'), 0.1004)]
negative [(np.str_('flat'), -0.1603), (np.str_('focused'), -0.1305), (np.str_('static'), -0.119), (np.str_('closely'), -0.1181), (np.str_('front'), -0.1179), (np.str_('total'), -0.1133), (np.str_('resolution'), -0.1122), (np.str_('desktop'), -0.1122), (np.str_('view'), -0.1105), (np.str_('scars'), -0.11), (np.str_('isolated'), -0.109), (np.str_('own'), -0.1073), (np.str_('smart'), -0.1053), (np.str_('nearly'), -0.1038), (np.str_('spectrum'), -0.1028), (np.str_('simulation'), -0.1025), (np.str_('estimates'), -0.1018), (np.str_('applied'), -0.1014), (np.str_('permanently'), -0.1012), (np.str_('recognise'), -0.1006), (np.str_('loose'), -0.1005), (np.str_('parallel'), -0.1005)]

AXIS 5 positive [(np.str_('binding'), 0.1529), (np.str_('playground'), 0.1442), (np.str_('exchange'), 0.1364), (np.str_('playoff'), 0.1342), (np.str_('obstacles'), 0.1332), (np.str_('earth'), 0.1316), (np.str_('crazy'), 0.1277), (np.str_('shake'), 0.1273), (np.str_('matches'), 0.1272), (np.str_('finding'), 0.1261), (np.str_('reaching'), 0.125), (np.str_('chain'), 0.1213), (np.str_('creates'), 0.1211), (np.str_('betty'), 0.1191), (np.str_('cheat'), 0.1188), (np.str_('closes'), 0.1181), (np.str_('housing'), 0.1171), (np.str_('cricket'), 0.117), (np.str_('painting'), 0.1168), (np.str_('buffer'), 0.1166), (np.str_('channels'), 0.1158), (np.str_('happens'), 0.1156)]
negative [(np.str_('commenting'), -0.2134), (np.str_('pointing'), -0.2106), (np.str_('encouragement'), -0.2039), (np.str_('commented'), -0.2039), (np.str_('wishing'), -0.1955), (np.str_('opposing'), -0.1944), (np.str_('ave'), -0.1941), (np.str_('linking'), -0.1934), (np.str_('defendant'), -0.1907), (np.str_('wont'), -0.1901), (np.str_('doesnt'), -0.1889), (np.str_('retired'), -0.1877), (np.str_('hired'), -0.1873), (np.str_('listened'), -0.1825), (np.str_('remarks'), -0.1825), (np.str_('consisted'), -0.1803), (np.str_('neighboring'), -0.1803), (np.str_('appearing'), -0.1786), (np.str_('guardians'), -0.1775), (np.str_('implies'), -0.1769), (np.str_('didnt'), -0.1762), (np.str_('replies'), -0.1762)]

AXIS 6 positive [(np.str_('allan'), 0.1286), (np.str_('joe'), 0.125), (np.str_('dumb'), 0.1247), (np.str_('alley'), 0.1212), (np.str_('cue'), 0.1187), (np.str_('officers'), 0.1182), (np.str_('lean'), 0.1168), (np.str_('deer'), 0.116), (np.str_('julie'), 0.1149), (np.str_('using'), 0.1142), (np.str_('cheer'), 0.1133), (np.str_('trading'), 0.1122), (np.str_('loan'), 0.1113), (np.str_('dee'), 0.1098), (np.str_('julia'), 0.1098), (np.str_('close'), 0.1096), (np.str_('stations'), 0.1091), (np.str_('hundreds'), 0.1089), (np.str_('tony'), 0.1069), (np.str_('butler'), 0.1051), (np.str_('bean'), 0.1047), (np.str_('investors'), 0.1046)]
negative [(np.str_('scare'), -0.128), (np.str_('portrayed'), -0.1273), (np.str_('likewise'), -0.1267), (np.str_('betrayed'), -0.1219), (np.str_('screams'), -0.1119), (np.str_('eyebrows'), -0.1117), (np.str_('boobs'), -0.1103), (np.str_('colors'), -0.109), (np.str_('harassment'), -0.1086), (np.str_('depicted'), -0.1077), (np.str_('underwear'), -0.1076), (np.str_('tongue'), -0.1058), (np.str_('bullets'), -0.1052), (np.str_('swear'), -0.1031), (np.str_('breasts'), -0.1026), (np.str_('attachment'), -0.1019), (np.str_('photographic'), -0.1011), (np.str_('abortion'), -0.101), (np.str_('threatened'), -0.1006), (np.str_('tattoos'), -0.1005), (np.str_('sadness'), -0.1), (np.str_('embarrassed'), -0.1)]

AXIS 7 positive [(np.str_('eyes'), 0.1324), (np.str_('lonely'), 0.1201), (np.str_('smiling'), 0.1194), (np.str_('civic'), 0.1124), (np.str_('reaction'), 0.1104), (np.str_('gordon'), 0.1073), (np.str_('stevens'), 0.1056), (np.str_('depends'), 0.1056), (np.str_('cooperation'), 0.104), (np.str_('mentioned'), 0.1025), (np.str_('censorship'), 0.101), (np.str_('earnings'), 0.0999), (np.str_('nervous'), 0.0989), (np.str_('shouting'), 0.0984), (np.str_('duration'), 0.0981), (np.str_('concentration'), 0.098), (np.str_('fingers'), 0.0976), (np.str_('analyze'), 0.0962), (np.str_('identification'), 0.095), (np.str_('speaking'), 0.0949), (np.str_('consciousness'), 0.0948), (np.str_('spokesman'), 0.0945)]
negative [(np.str_('que'), -0.1726), (np.str_('bowls'), -0.1656), (np.str_('liner'), -0.1595), (np.str_('junk'), -0.1558), (np.str_('receive'), -0.1545), (np.str_('that'), -0.1517), (np.str_('her'), -0.1495), (np.str_('adopting'), -0.1493), (np.str_('cheers'), -0.1481), (np.str_('exchanges'), -0.1469), (np.str_('any'), -0.1463), (np.str_('over'), -0.1458), (np.str_('practicing'), -0.1447), (np.str_('where'), -0.1411), (np.str_('lane'), -0.1402), (np.str_('amid'), -0.1381), (np.str_('bones'), -0.1374), (np.str_('threatening'), -0.1373), (np.str_('per'), -0.135), (np.str_('rather'), -0.1338), (np.str_('placing'), -0.1317), (np.str_('thru'), -0.1311)]
Text eigenenergy first 12: [0.0758 0.0445 0.0239 0.0195 0.0152 0.0135 0.0115 0.0104 0.0101 0.009  0.0084 0.0084]
Remove 0 [(np.str_('nintendo'), 0.7793), (np.str_('anime'), 0.7368), (np.str_('for'), 0.7143), (np.str_('que'), 0.714), (np.str_('the'), 0.7045), (np.str_('matched'), 0.7012), (np.str_('pro'), 0.6925), (np.str_('com'), 0.6786), (np.str_('any'), 0.6666), (np.str_('over'), 0.6665), (np.str_('per'), 0.6583), (np.str_('threads'), 0.6533), (np.str_('til'), 0.6464), (np.str_('liner'), 0.6412), (np.str_('receive'), 0.6316), (np.str_('that'), 0.6307), (np.str_('this'), 0.6296), (np.str_('shiny'), 0.628), (np.str_('even'), 0.6244), (np.str_('from'), 0.6198), (np.str_('away'), 0.6187), (np.str_('probation'), 0.6186), (np.str_('own'), 0.614), (np.str_('into'), 0.614), (np.str_('die'), 0.6088), (np.str_('while'), 0.6058), (np.str_('deployed'), 0.6053), (np.str_('ago'), 0.5978), (np.str_('amid'), 0.5955), (np.str_('and'), 0.5943)]
Remove 1 [(np.str_('nintendo'), 0.7914), (np.str_('anime'), 0.7364), (np.str_('for'), 0.6855), (np.str_('que'), 0.6826), (np.str_('the'), 0.6824), (np.str_('matched'), 0.6794), (np.str_('pro'), 0.6635), (np.str_('whereas'), 0.6552), (np.str_('com'), 0.6481), (np.str_('although'), 0.6432), (np.str_('any'), 0.6401), (np.str_('shiny'), 0.6376), (np.str_('over'), 0.6348), (np.str_('per'), 0.6295), (np.str_('liner'), 0.627), (np.str_('closely'), 0.6216), (np.str_('receive'), 0.6181), (np.str_('threads'), 0.6166), (np.str_('til'), 0.6134), (np.str_('this'), 0.6003), (np.str_('even'), 0.5984), (np.str_('own'), 0.5969), (np.str_('away'), 0.5951), (np.str_('that'), 0.5912), (np.str_('into'), 0.5896), (np.str_('kitty'), 0.5843), (np.str_('while'), 0.5837), (np.str_('from'), 0.5826), (np.str_('progress'), 0.5815), (np.str_('ninth'), 0.5815)]
Remove 2 [(np.str_('nintendo'), 0.7961), (np.str_('anime'), 0.7671), (np.str_('for'), 0.7174), (np.str_('the'), 0.7158), (np.str_('que'), 0.7093), (np.str_('pro'), 0.6998), (np.str_('com'), 0.6882), (np.str_('per'), 0.671), (np.str_('matched'), 0.67), (np.str_('any'), 0.667), (np.str_('over'), 0.6594), (np.str_('shiny'), 0.6506), (np.str_('whereas'), 0.6476), (np.str_('away'), 0.6468), (np.str_('receive'), 0.6441), (np.str_('til'), 0.6391), (np.str_('from'), 0.6334), (np.str_('closely'), 0.6289), (np.str_('although'), 0.6265), (np.str_('even'), 0.6257), (np.str_('this'), 0.6235), (np.str_('ago'), 0.6189), (np.str_('liner'), 0.6179), (np.str_('own'), 0.6165), (np.str_('solo'), 0.615), (np.str_('into'), 0.613), (np.str_('while'), 0.6094), (np.str_('fast'), 0.6085), (np.str_('that'), 0.6074), (np.str_('threads'), 0.6052)]
Remove 4 [(np.str_('nintendo'), 0.7882), (np.str_('anime'), 0.7484), (np.str_('shiny'), 0.6361), (np.str_('japanese'), 0.5787), (np.str_('ninth'), 0.5776), (np.str_('flat'), 0.5709), (np.str_('liner'), 0.5656), (np.str_('closely'), 0.5628), (np.str_('kitty'), 0.5547), (np.str_('sonic'), 0.5487), (np.str_('playstation'), 0.5485), (np.str_('probation'), 0.5264), (np.str_('matched'), 0.5235), (np.str_('whereas'), 0.5195), (np.str_('threads'), 0.5101), (np.str_('tokyo'), 0.5053), (np.str_('amid'), 0.5007), (np.str_('chocolate'), 0.5003), (np.str_('dorothy'), 0.4989), (np.str_('twilight'), 0.4972), (np.str_('proved'), 0.4921), (np.str_('per'), 0.4847), (np.str_('theres'), 0.4841), (np.str_('halo'), 0.4824), (np.str_('away'), 0.4789), (np.str_('pro'), 0.4783), (np.str_('peoples'), 0.4753), (np.str_('junk'), 0.4749), (np.str_('for'), 0.4737), (np.str_('com'), 0.4694)]
Remove 8 [(np.str_('anime'), 0.7701), (np.str_('nintendo'), 0.769), (np.str_('shiny'), 0.6805), (np.str_('ninth'), 0.5684), (np.str_('flat'), 0.5585), (np.str_('japanese'), 0.5581), (np.str_('kitty'), 0.5552), (np.str_('playstation'), 0.544), (np.str_('liner'), 0.5315), (np.str_('sonic'), 0.528), (np.str_('closely'), 0.516), (np.str_('chocolate'), 0.5103), (np.str_('matched'), 0.4977), (np.str_('threads'), 0.4917), (np.str_('proved'), 0.4915), (np.str_('twilight'), 0.4842), (np.str_('whereas'), 0.478), (np.str_('probation'), 0.4734), (np.str_('dorothy'), 0.4717), (np.str_('theres'), 0.4666), (np.str_('amid'), 0.4656), (np.str_('connections'), 0.4626), (np.str_('flint'), 0.4597), (np.str_('per'), 0.4588), (np.str_('chatting'), 0.4552), (np.str_('peoples'), 0.4551), (np.str_('tokyo'), 0.4548), (np.str_('witch'), 0.4524), (np.str_('twitch'), 0.449), (np.str_('halo'), 0.4484)]
Remove 16 [(np.str_('nintendo'), 0.756), (np.str_('anime'), 0.7529), (np.str_('shiny'), 0.668), (np.str_('ninth'), 0.5692), (np.str_('japanese'), 0.5559), (np.str_('playstation'), 0.5426), (np.str_('liner'), 0.5288), (np.str_('kitty'), 0.5125), (np.str_('chocolate'), 0.5059), (np.str_('sonic'), 0.4973), (np.str_('flat'), 0.4933), (np.str_('closely'), 0.4881), (np.str_('probation'), 0.4851), (np.str_('amid'), 0.4835), (np.str_('junk'), 0.4822), (np.str_('whereas'), 0.4793), (np.str_('twilight'), 0.4543), (np.str_('theres'), 0.4514), (np.str_('per'), 0.451), (np.str_('dorothy'), 0.4436), (np.str_('tournaments'), 0.4405), (np.str_('connections'), 0.4384), (np.str_('tokyo'), 0.4368), (np.str_('bones'), 0.4327), (np.str_('cage'), 0.4301), (np.str_('proved'), 0.4291), (np.str_('piss'), 0.4251), (np.str_('synthesis'), 0.424), (np.str_('thee'), 0.4236), (np.str_('matched'), 0.4227)]
Remove 32 [(np.str_('anime'), 0.8463), (np.str_('nintendo'), 0.7364), (np.str_('shiny'), 0.6506), (np.str_('japanese'), 0.6106), (np.str_('ninth'), 0.5598), (np.str_('liner'), 0.5559), (np.str_('junk'), 0.5537), (np.str_('playstation'), 0.5468), (np.str_('amid'), 0.5358), (np.str_('cage'), 0.5279), (np.str_('probation'), 0.5124), (np.str_('synthesis'), 0.5098), (np.str_('dimensional'), 0.4948), (np.str_('sonic'), 0.4937), (np.str_('kitty'), 0.4933), (np.str_('chocolate'), 0.4913), (np.str_('bones'), 0.4902), (np.str_('liam'), 0.4899), (np.str_('thee'), 0.4847), (np.str_('dorothy'), 0.4802), (np.str_('chen'), 0.4756), (np.str_('closely'), 0.4684), (np.str_('tokyo'), 0.4672), (np.str_('twilight'), 0.4526), (np.str_('lee'), 0.4516), (np.str_('taxpayers'), 0.4489), (np.str_('bites'), 0.434), (np.str_('dolls'), 0.43), (np.str_('bee'), 0.4203), (np.str_('julia'), 0.4173)]
Remove 64 [(np.str_('anime'), 0.8806), (np.str_('nintendo'), 0.7558), (np.str_('shiny'), 0.6749), (np.str_('japanese'), 0.653), (np.str_('playstation'), 0.5576), (np.str_('liner'), 0.5407), (np.str_('junk'), 0.5353), (np.str_('cage'), 0.5181), (np.str_('sonic'), 0.5101), (np.str_('tokyo'), 0.509), (np.str_('amid'), 0.5046), (np.str_('synthesis'), 0.5018), (np.str_('kitty'), 0.5), (np.str_('thee'), 0.4951), (np.str_('liam'), 0.4865), (np.str_('probation'), 0.4802), (np.str_('dimensional'), 0.479), (np.str_('bites'), 0.4789), (np.str_('ninth'), 0.4701), (np.str_('taxpayers'), 0.4663), (np.str_('chen'), 0.4633), (np.str_('cartoon'), 0.4616), (np.str_('dorothy'), 0.4515), (np.str_('bones'), 0.4497), (np.str_('animated'), 0.4437), (np.str_('linking'), 0.4429), (np.str_('fighters'), 0.4404), (np.str_('chocolate'), 0.4335), (np.str_('dolls'), 0.4268), (np.str_('lee'), 0.4265)]
Remove 128 [(np.str_('anime'), 0.7516), (np.str_('nintendo'), 0.646), (np.str_('japanese'), 0.6385), (np.str_('shiny'), 0.6122), (np.str_('bites'), 0.5327), (np.str_('cage'), 0.5247), (np.str_('playstation'), 0.5227), (np.str_('sonic'), 0.5113), (np.str_('tokyo'), 0.4995), (np.str_('liam'), 0.4992), (np.str_('junk'), 0.4953), (np.str_('thee'), 0.4897), (np.str_('ninth'), 0.4864), (np.str_('chen'), 0.4855), (np.str_('synthesis'), 0.4833), (np.str_('dimensional'), 0.4803), (np.str_('kitty'), 0.4768), (np.str_('liner'), 0.4676), (np.str_('taxpayers'), 0.4663), (np.str_('probation'), 0.462), (np.str_('animated'), 0.4574), (np.str_('cartoon'), 0.4361), (np.str_('manga'), 0.4349), (np.str_('dorothy'), 0.4318), (np.str_('japan'), 0.4296), (np.str_('hates'), 0.4226), (np.str_('fighters'), 0.4193), (np.str_('pointing'), 0.4138), (np.str_('locations'), 0.408), (np.str_('zombies'), 0.4077)]

```
````

## Astra, reply 5

```python
import numpy as np, torch
torch.set_num_threads(8)
words=np.asarray(W["words/words"]).astype(str)
h=torch.from_numpy(np.load("/work/scratch/text_projected.npy"));hc=h-h.mean(0)
def T(k):return torch.from_numpy(W[k])
def D(i,name):
    p=f"lora/transformer.blocks.{i}.attn2.{name}."
    return T(p+"lora_B.weight")@T(p+"lora_A.weight")
def report(name,s):
    print(name,[(words[j],round(float(s[j]),5)) for j in np.argsort(s)[-35:][::-1]])
with torch.no_grad():
    stats={k:[] for k in ["qk_change","qk_gain","key_angle","key_gain","v_contrast_gain","ov_contrast_gain"]}
    for i in range(30):
        p=f"base/blocks.{i}.attn2."
        q=T(p+"to_q.weight"); k=T(p+"to_k.weight");v=T(p+"to_v.weight");o=T(p+"to_out.0.weight")
        dq=D(i,"to_q");dk=D(i,"to_k");dv=D(i,"to_v");do=D(i,"to_out.0")
        kb=h@k.T+T(p+"to_k.bias");ka=kb+h@dk.T
        # RMS normalization is over the full 1536-width vector (across heads).
        kn=kb/(kb.square().mean(1,keepdim=True)+1e-6).sqrt()*T(p+"norm_k.weight")
        kan=ka/(ka.square().mean(1,keepdim=True)+1e-6).sqrt()*T(p+"norm_k.weight")
        weightedq=q*T(p+"norm_q.weight")[:,None]
        weightedqa=(q+dq)*T(p+"norm_q.weight")[:,None]
        eff=kn@weightedq
        effa=kan@weightedqa
        # Input norm2 scaling; global query RMS scale is held fixed in this proxy.
        eff*=T(f"base/blocks.{i}.norm2.weight")
        effa*=T(f"base/blocks.{i}.norm2.weight")
        ec=eff-eff.mean(0); eac=effa-effa.mean(0);de=eac-ec
        stats["qk_change"].append((de.norm(dim=1)/ec.norm(dim=1)).numpy())
        stats["qk_gain"].append(((de*ec).sum(1)/ec.square().sum(1)).numpy())
        kc=kn-kn.mean(0);kac=kan-kan.mean(0)
        stats["key_angle"].append(((kac-kc).norm(dim=1)/kc.norm(dim=1)).numpy())
        stats["key_gain"].append((((kac-kc)*kc).sum(1)/kc.square().sum(1)).numpy())
        vb=hc@v.T;va=hc@(v+dv).T
        ob=vb@o.T;oa=va@(o+do).T
        for name,b,a in [("v_contrast_gain",vb,va),("ov_contrast_gain",ob,oa)]:
            stats[name].append((((a-b)*b).sum(1)/b.square().sum(1)).numpy())
    for name,arr in stats.items():
        arr=np.array(arr);stats[name]=arr
        report(name,arr.mean(0))
        report(name+" negative",-arr.mean(0))
    np.savez("/work/scratch/qk_scores.npz",**stats)
```

## Sandbox output (sent as message 6)

````text
OUTPUT of run 5 of at most 20:
```
qk_change [(np.str_('nintendo'), 0.06755), (np.str_('anime'), 0.06747), (np.str_('manga'), 0.05527), (np.str_('flat'), 0.05488), (np.str_('ninth'), 0.05451), (np.str_('thrones'), 0.05361), (np.str_('deeply'), 0.05337), (np.str_('lazy'), 0.05273), (np.str_('japanese'), 0.0526), (np.str_('uncommon'), 0.05163), (np.str_('ninja'), 0.05085), (np.str_('rapidly'), 0.05059), (np.str_('rejected'), 0.0505), (np.str_('blocked'), 0.05043), (np.str_('halo'), 0.05038), (np.str_('freely'), 0.05026), (np.str_('buzz'), 0.04987), (np.str_('loads'), 0.04968), (np.str_('subtle'), 0.04944), (np.str_('sunday'), 0.04909), (np.str_('shiny'), 0.04907), (np.str_('lightly'), 0.04901), (np.str_('minecraft'), 0.0489), (np.str_('envy'), 0.0488), (np.str_('alot'), 0.04859), (np.str_('unlocked'), 0.04854), (np.str_('dirty'), 0.04851), (np.str_('voted'), 0.04846), (np.str_('shallow'), 0.0484), (np.str_('paired'), 0.04838), (np.str_('ally'), 0.04827), (np.str_('roughly'), 0.04822), (np.str_('frankly'), 0.04807), (np.str_('username'), 0.04806), (np.str_('comics'), 0.04797)]
qk_change negative [(np.str_('harbour'), -0.02098), (np.str_('hills'), -0.02152), (np.str_('penguin'), -0.02184), (np.str_('wagon'), -0.02195), (np.str_('garlic'), -0.02196), (np.str_('telecommunications'), -0.02209), (np.str_('railway'), -0.02213), (np.str_('manner'), -0.02225), (np.str_('question'), -0.02233), (np.str_('grove'), -0.02251), (np.str_('wheat'), -0.02262), (np.str_('woody'), -0.02266), (np.str_('sovereignty'), -0.02269), (np.str_('benefit'), -0.02276), (np.str_('eighty'), -0.02279), (np.str_('bmw'), -0.02285), (np.str_('opinions'), -0.02288), (np.str_('studies'), -0.02298), (np.str_('aviation'), -0.023), (np.str_('wales'), -0.02305), (np.str_('autumn'), -0.02308), (np.str_('fox'), -0.02309), (np.str_('famous'), -0.02313), (np.str_('hon'), -0.02314), (np.str_('buses'), -0.02316), (np.str_('wool'), -0.02323), (np.str_('organized'), -0.02329), (np.str_('marrying'), -0.02332), (np.str_('mainland'), -0.02334), (np.str_('offended'), -0.02339), (np.str_('productivity'), -0.0234), (np.str_('shepherd'), -0.02341), (np.str_('came'), -0.02342), (np.str_('bulls'), -0.02343), (np.str_('flows'), -0.02347)]
qk_gain [(np.str_('easiest'), 0.00164), (np.str_('missiles'), 0.00163), (np.str_('pissed'), 0.00152), (np.str_('smaller'), 0.00143), (np.str_('replied'), 0.00139), (np.str_('essentially'), 0.00138), (np.str_('determined'), 0.00136), (np.str_('filed'), 0.00132), (np.str_('strings'), 0.00129), (np.str_('caution'), 0.00128), (np.str_('wrestling'), 0.00125), (np.str_('rankings'), 0.00124), (np.str_('elephant'), 0.00123), (np.str_('catches'), 0.00123), (np.str_('acceptable'), 0.00122), (np.str_('tested'), 0.0012), (np.str_('celebrate'), 0.00114), (np.str_('preserved'), 0.00114), (np.str_('suffers'), 0.00114), (np.str_('precious'), 0.00113), (np.str_('abundant'), 0.00113), (np.str_('whale'), 0.00112), (np.str_('prospects'), 0.00112), (np.str_('mumbai'), 0.00111), (np.str_('showers'), 0.00111), (np.str_('definite'), 0.0011), (np.str_('attention'), 0.0011), (np.str_('extremely'), 0.00109), (np.str_('knees'), 0.00108), (np.str_('consistently'), 0.00107), (np.str_('consists'), 0.00106), (np.str_('depths'), 0.00106), (np.str_('bears'), 0.00104), (np.str_('tagged'), 0.00104), (np.str_('counselor'), 0.00104)]
qk_gain negative [(np.str_('buzz'), 0.00672), (np.str_('halo'), 0.00664), (np.str_('ally'), 0.0066), (np.str_('alot'), 0.00603), (np.str_('lone'), 0.00565), (np.str_('sunday'), 0.0056), (np.str_('ltd'), 0.00559), (np.str_('shout'), 0.00553), (np.str_('citation'), 0.00546), (np.str_('nasty'), 0.00546), (np.str_('tokyo'), 0.00546), (np.str_('shore'), 0.00543), (np.str_('cited'), 0.00529), (np.str_('chatting'), 0.00527), (np.str_('nowhere'), 0.00519), (np.str_('awhile'), 0.00515), (np.str_('japanese'), 0.00513), (np.str_('lazy'), 0.00513), (np.str_('harry'), 0.00512), (np.str_('brave'), 0.00511), (np.str_('tasty'), 0.0051), (np.str_('labs'), 0.00498), (np.str_('ace'), 0.00496), (np.str_('marry'), 0.00494), (np.str_('threads'), 0.00494), (np.str_('endorsed'), 0.00491), (np.str_('lick'), 0.00487), (np.str_('unfortunate'), 0.00482), (np.str_('glow'), 0.00482), (np.str_('adrian'), 0.00481), (np.str_('diary'), 0.00481), (np.str_('shane'), 0.00481), (np.str_('liable'), 0.0048), (np.str_('arise'), 0.0048), (np.str_('ahh'), 0.00475)]
key_angle [(np.str_('nintendo'), 0.05814), (np.str_('anime'), 0.058), (np.str_('flat'), 0.05106), (np.str_('shiny'), 0.04704), (np.str_('manga'), 0.04684), (np.str_('japanese'), 0.04662), (np.str_('rapidly'), 0.04591), (np.str_('matched'), 0.0459), (np.str_('alot'), 0.04573), (np.str_('paired'), 0.04545), (np.str_('ninja'), 0.04534), (np.str_('ninth'), 0.04518), (np.str_('voted'), 0.04504), (np.str_('loads'), 0.04502), (np.str_('blocked'), 0.04476), (np.str_('deployed'), 0.04445), (np.str_('rejected'), 0.04439), (np.str_('surprisingly'), 0.04401), (np.str_('awhile'), 0.04393), (np.str_('halo'), 0.04364), (np.str_('partially'), 0.04303), (np.str_('depicted'), 0.04292), (np.str_('roughly'), 0.04269), (np.str_('baseball'), 0.04233), (np.str_('deeply'), 0.0423), (np.str_('messenger'), 0.04228), (np.str_('minecraft'), 0.04224), (np.str_('lazy'), 0.04216), (np.str_('per'), 0.04202), (np.str_('ally'), 0.04199), (np.str_('forty'), 0.04194), (np.str_('sunday'), 0.04193), (np.str_('thrones'), 0.0419), (np.str_('username'), 0.04184), (np.str_('nasty'), 0.04181)]
key_angle negative [(np.str_('wagon'), -0.01394), (np.str_('question'), -0.01448), (np.str_('infants'), -0.01464), (np.str_('newport'), -0.015), (np.str_('harbour'), -0.01506), (np.str_('listings'), -0.01515), (np.str_('interviews'), -0.01518), (np.str_('volleyball'), -0.01519), (np.str_('capability'), -0.01523), (np.str_('lawn'), -0.01533), (np.str_('manner'), -0.01547), (np.str_('grove'), -0.01549), (np.str_('regulate'), -0.01549), (np.str_('wire'), -0.01552), (np.str_('involves'), -0.01553), (np.str_('telecommunications'), -0.01558), (np.str_('represented'), -0.01561), (np.str_('relative'), -0.01562), (np.str_('wherein'), -0.01566), (np.str_('shades'), -0.01571), (np.str_('trophy'), -0.01572), (np.str_('understanding'), -0.01579), (np.str_('garlic'), -0.0158), (np.str_('flows'), -0.01581), (np.str_('came'), -0.01582), (np.str_('himself'), -0.01585), (np.str_('cane'), -0.01585), (np.str_('weddings'), -0.01589), (np.str_('abbott'), -0.01592), (np.str_('humidity'), -0.01593), (np.str_('wheat'), -0.01593), (np.str_('fox'), -0.01596), (np.str_('accomplish'), -0.01597), (np.str_('skins'), -0.01601), (np.str_('railway'), -0.01602)]
key_gain [(np.str_('missiles'), 0.00086), (np.str_('essentially'), 0.00056), (np.str_('catches'), 0.00053), (np.str_('easiest'), 0.00052), (np.str_('increasingly'), 0.00051), (np.str_('pissed'), 0.0005), (np.str_('focusing'), 0.00049), (np.str_('suffers'), 0.00049), (np.str_('preserved'), 0.00048), (np.str_('rising'), 0.00047), (np.str_('portrait'), 0.00047), (np.str_('sophisticated'), 0.00046), (np.str_('celebrated'), 0.00046), (np.str_('passes'), 0.00045), (np.str_('tested'), 0.00045), (np.str_('knees'), 0.00044), (np.str_('cows'), 0.00044), (np.str_('theoretical'), 0.00043), (np.str_('averaged'), 0.00043), (np.str_('surgeons'), 0.00041), (np.str_('comfortable'), 0.0004), (np.str_('heels'), 0.0004), (np.str_('searched'), 0.0004), (np.str_('leading'), 0.0004), (np.str_('typically'), 0.0004), (np.str_('sets'), 0.00038), (np.str_('takes'), 0.00038), (np.str_('stayed'), 0.00038), (np.str_('nurses'), 0.00038), (np.str_('ought'), 0.00038), (np.str_('plenty'), 0.00037), (np.str_('stretched'), 0.00036), (np.str_('popularity'), 0.00036), (np.str_('socks'), 0.00036), (np.str_('rescued'), 0.00036)]
key_gain negative [(np.str_('alot'), 0.0035), (np.str_('awhile'), 0.00348), (np.str_('loads'), 0.00329), (np.str_('ltd'), 0.00318), (np.str_('matched'), 0.00316), (np.str_('cited'), 0.00315), (np.str_('credible'), 0.00313), (np.str_('citation'), 0.00305), (np.str_('threads'), 0.00298), (np.str_('ally'), 0.00298), (np.str_('idk'), 0.00293), (np.str_('rows'), 0.00292), (np.str_('this'), 0.0029), (np.str_('voted'), 0.00287), (np.str_('gotten'), 0.00286), (np.str_('nintendo'), 0.00283), (np.str_('accordingly'), 0.00283), (np.str_('liable'), 0.00283), (np.str_('buzz'), 0.00279), (np.str_('surprisingly'), 0.00278), (np.str_('chatting'), 0.00277), (np.str_('the'), 0.00277), (np.str_('forty'), 0.00274), (np.str_('ahh'), 0.00274), (np.str_('meanwhile'), 0.00271), (np.str_('deployed'), 0.00271), (np.str_('nasty'), 0.00271), (np.str_('occurrence'), 0.0027), (np.str_('awe'), 0.00269), (np.str_('til'), 0.00268), (np.str_('shore'), 0.00268), (np.str_('vicious'), 0.00267), (np.str_('due'), 0.00267), (np.str_('with'), 0.00265), (np.str_('etc'), 0.00265)]
v_contrast_gain [(np.str_('twilight'), 0.00157), (np.str_('ninth'), 0.00151), (np.str_('lonely'), 0.00146), (np.str_('twitch'), 0.00127), (np.str_('enjoyable'), 0.00115), (np.str_('animated'), 0.00113), (np.str_('nintendo'), 0.00098), (np.str_('alaska'), 0.00094), (np.str_('bones'), 0.00091), (np.str_('guardian'), 0.0009), (np.str_('syria'), 0.00086), (np.str_('sonic'), 0.00084), (np.str_('paulo'), 0.00084), (np.str_('successor'), 0.00083), (np.str_('guardians'), 0.00082), (np.str_('dots'), 0.0008), (np.str_('nonetheless'), 0.00078), (np.str_('travelling'), 0.00078), (np.str_('losing'), 0.00078), (np.str_('unbelievable'), 0.00078), (np.str_('insider'), 0.00077), (np.str_('edges'), 0.00077), (np.str_('declaration'), 0.00077), (np.str_('pride'), 0.00076), (np.str_('butterfly'), 0.00076), (np.str_('armour'), 0.00075), (np.str_('chip'), 0.00075), (np.str_('waiting'), 0.00075), (np.str_('spinning'), 0.00075), (np.str_('eyebrows'), 0.00074), (np.str_('balancing'), 0.00074), (np.str_('openly'), 0.00074), (np.str_('usa'), 0.00074), (np.str_('animal'), 0.00074), (np.str_('betrayed'), 0.00074)]
v_contrast_gain negative [(np.str_('deployed'), 0.00223), (np.str_('messenger'), 0.0022), (np.str_('frankly'), 0.00209), (np.str_('quietly'), 0.00206), (np.str_('fought'), 0.00193), (np.str_('soundtrack'), 0.0019), (np.str_('surprisingly'), 0.00187), (np.str_('venezuela'), 0.00185), (np.str_('denied'), 0.00183), (np.str_('ideally'), 0.00182), (np.str_('confirms'), 0.00177), (np.str_('strictly'), 0.00174), (np.str_('pizza'), 0.00172), (np.str_('practically'), 0.00172), (np.str_('nowhere'), 0.00168), (np.str_('desperately'), 0.00167), (np.str_('baseball'), 0.00166), (np.str_('vaccine'), 0.00165), (np.str_('forgotten'), 0.00165), (np.str_('sadly'), 0.00165), (np.str_('solo'), 0.00163), (np.str_('escort'), 0.00162), (np.str_('happily'), 0.00161), (np.str_('deadly'), 0.00158), (np.str_('meanwhile'), 0.00158), (np.str_('machines'), 0.00158), (np.str_('women'), 0.00157), (np.str_('accordingly'), 0.00157), (np.str_('ball'), 0.00157), (np.str_('shoe'), 0.00156), (np.str_('allegedly'), 0.00153), (np.str_('printer'), 0.00152), (np.str_('boot'), 0.00152), (np.str_('late'), 0.00151), (np.str_('oil'), 0.00148)]
ov_contrast_gain [(np.str_('dots'), 0.00647), (np.str_('nintendo'), 0.0061), (np.str_('lonely'), 0.00603), (np.str_('utterly'), 0.00595), (np.str_('halo'), 0.00564), (np.str_('ninth'), 0.00553), (np.str_('mike'), 0.00539), (np.str_('unclear'), 0.00531), (np.str_('nathan'), 0.00518), (np.str_('playstation'), 0.00498), (np.str_('dope'), 0.00479), (np.str_('exploitation'), 0.00476), (np.str_('unbelievable'), 0.00469), (np.str_('doe'), 0.0045), (np.str_('screaming'), 0.0045), (np.str_('innocence'), 0.00446), (np.str_('nations'), 0.00432), (np.str_('twilight'), 0.00431), (np.str_('freed'), 0.00422), (np.str_('ash'), 0.00417), (np.str_('oct'), 0.0041), (np.str_('travelling'), 0.00409), (np.str_('blaming'), 0.00408), (np.str_('photographers'), 0.00407), (np.str_('ive'), 0.00405), (np.str_('useless'), 0.00401), (np.str_('posed'), 0.00397), (np.str_('hired'), 0.00393), (np.str_('addicted'), 0.00393), (np.str_('josh'), 0.00392), (np.str_('dear'), 0.00391), (np.str_('advocate'), 0.00389), (np.str_('midnight'), 0.00388), (np.str_('secular'), 0.00387), (np.str_('tina'), 0.00384)]
ov_contrast_gain negative [(np.str_('deleted'), 0.00632), (np.str_('encouraging'), 0.00587), (np.str_('particularly'), 0.00578), (np.str_('inspiring'), 0.00554), (np.str_('blank'), 0.00536), (np.str_('individually'), 0.00535), (np.str_('deployed'), 0.00522), (np.str_('tapes'), 0.00516), (np.str_('previously'), 0.00515), (np.str_('ball'), 0.00509), (np.str_('alone'), 0.00503), (np.str_('quietly'), 0.005), (np.str_('bombs'), 0.00493), (np.str_('somewhat'), 0.00491), (np.str_('motors'), 0.0049), (np.str_('machines'), 0.00489), (np.str_('involve'), 0.00486), (np.str_('news'), 0.00485), (np.str_('nerves'), 0.00484), (np.str_('cute'), 0.00481), (np.str_('oil'), 0.0048), (np.str_('pizza'), 0.0048), (np.str_('dramatic'), 0.0048), (np.str_('pressures'), 0.00475), (np.str_('receives'), 0.00474), (np.str_('wheelchair'), 0.0047), (np.str_('large'), 0.0047), (np.str_('basketball'), 0.00466), (np.str_('frankly'), 0.00462), (np.str_('interesting'), 0.00461), (np.str_('political'), 0.00461), (np.str_('discussing'), 0.00459), (np.str_('packaging'), 0.00459), (np.str_('unknown'), 0.00458), (np.str_('captain'), 0.00455)]

```
````

## Astra, reply 6

```python
import numpy as np
words=np.asarray(W["words/words"]).astype(str)
lookup={w:i for i,w in enumerate(words)}
s=np.load("/work/scratch/aggregate.npz")
q=np.load("/work/scratch/qk_scores.npz")
a=np.load("/work/scratch/base_aware_scores.npz")
scores={"sensitivity":s["removed_8"],"sensitivity64":s["removed_64"],
        "qk_change":q["qk_change"].mean(0),
        "V_gain":q["v_contrast_gain"].mean(0),
        "OV_gain":q["ov_contrast_gain"].mean(0)}
ranks={k:np.argsort(np.argsort(-v))+1 for k,v in scores.items()}
groups={
"subjects":"anime manga cartoon animated animation nintendo pokemon pikachu sonic mario luigi princess disney mickey kitty kitten cat cats dog dogs puppy rabbit bunny bear teddy panda fox wolf dragon dinosaur monster creature alien robot doll dolls toy toys figurine figure superhero batman ninja samurai warrior witch wizard fairy mermaid girl woman female boy man male character human person animal furry",
"colors":"red blue green yellow pink purple black white orange brown golden silver blonde blond gray grey pale dark bright colorful colored colour colors rainbow",
"surface":"shiny glossy smooth rough matte metallic plastic rubber plush fuzzy soft furry fur hair hairy skin scales feathers fabric velvet leather wood wooden glass translucent transparent crystal reflective wet sparkle sparkling glowing glow luminous",
"shape":"small tiny big large huge round rounded spherical oval flat thin thick slim fat chubby skinny short tall long wide narrow pointed pointy sharp cute adorable muscular strong bulky giant miniature stylized realistic realism photographic photorealistic dimensional",
"parts":"eye eyes eyebrows ears ear nose mouth lips teeth tooth tongue face facial head hair hands feet paws claws tail tails wings horns horn belly chest breasts hips legs arms neck fingers toes",
"clothing":"dress skirt shirt shorts pants trousers jeans jacket coat suit uniform armor armour cape hat cap helmet glasses boots shoes gloves bow ribbon",
"style":"japanese japan tokyo chibi illustration drawing painting sketch comic comics digital rendered rendering render cinematic photography photograph portrait detailed expressive smile smiling happy cheerful angry sad scary evil beautiful beauty sexy"}
for group, ws in groups.items():
    print("\n"+group)
    missing=[]
    for w in ws.split():
        if w not in lookup:missing.append(w);continue
        j=lookup[w]
        print(w, " | ".join(f"{k}={v[j]:.5f}(#{ranks[k][j]})" for k,v in scores.items()))
    print("Absent:",missing)
print("\nScore distribution:")
for k,v in scores.items():
    print(k,"quantiles",np.quantile(v,[0,.25,.5,.75,.9,.95,.99,1]))
```

## Sandbox output (sent as message 7)

````text
OUTPUT of run 6 of at most 20:
```

subjects
anime sensitivity=0.77007(#1) | sensitivity64=0.88058(#1) | qk_change=0.06747(#2) | V_gain=0.00062(#97) | OV_gain=0.00100(#2344)
manga sensitivity=0.36035(#256) | sensitivity64=0.36939(#77) | qk_change=0.05527(#3) | V_gain=-0.00062(#9242) | OV_gain=-0.00153(#8849)
cartoon sensitivity=0.38011(#149) | sensitivity64=0.46163(#22) | qk_change=0.04373(#165) | V_gain=-0.00011(#5792) | OV_gain=-0.00020(#6121)
animated sensitivity=0.43852(#37) | sensitivity64=0.44374(#25) | qk_change=0.04778(#38) | V_gain=0.00113(#6) | OV_gain=0.00289(#159)
animation sensitivity=0.38879(#118) | sensitivity64=0.35828(#106) | qk_change=0.04195(#317) | V_gain=-0.00062(#9237) | OV_gain=-0.00159(#8910)
nintendo sensitivity=0.76904(#2) | sensitivity64=0.75583(#2) | qk_change=0.06755(#1) | V_gain=0.00098(#7) | OV_gain=0.00610(#2)
pokemon sensitivity=0.24828(#4169) | sensitivity64=0.29197(#782) | qk_change=0.03803(#1153) | V_gain=-0.00066(#9323) | OV_gain=-0.00164(#8967)
sonic sensitivity=0.52800(#10) | sensitivity64=0.51015(#9) | qk_change=0.04581(#81) | V_gain=0.00084(#12) | OV_gain=0.00252(#278)
mario sensitivity=0.28454(#1841) | sensitivity64=0.25447(#2302) | qk_change=0.03435(#2967) | V_gain=0.00001(#4188) | OV_gain=-0.00095(#7986)
princess sensitivity=0.31379(#867) | sensitivity64=0.29124(#802) | qk_change=0.04762(#43) | V_gain=-0.00112(#9868) | OV_gain=-0.00156(#8877)
disney sensitivity=0.30543(#1090) | sensitivity64=0.32782(#260) | qk_change=0.04220(#284) | V_gain=0.00005(#3697) | OV_gain=-0.00079(#7648)
mickey sensitivity=0.36612(#211) | sensitivity64=0.26675(#1612) | qk_change=0.03894(#836) | V_gain=-0.00011(#5805) | OV_gain=-0.00168(#9007)
kitty sensitivity=0.55517(#7) | sensitivity64=0.50004(#13) | qk_change=0.04363(#171) | V_gain=0.00071(#47) | OV_gain=0.00127(#1734)
cat sensitivity=0.23931(#4950) | sensitivity64=0.18009(#9662) | qk_change=0.02486(#9810) | V_gain=-0.00026(#7374) | OV_gain=0.00095(#2480)
cats sensitivity=0.18823(#9701) | sensitivity64=0.20370(#7542) | qk_change=0.02371(#9947) | V_gain=-0.00031(#7756) | OV_gain=-0.00013(#5871)
dog sensitivity=0.27227(#2478) | sensitivity64=0.24077(#3340) | qk_change=0.03452(#2847) | V_gain=-0.00068(#9387) | OV_gain=-0.00072(#7487)
dogs sensitivity=0.20619(#8460) | sensitivity64=0.19376(#8660) | qk_change=0.03037(#6335) | V_gain=-0.00028(#7578) | OV_gain=0.00021(#4776)
puppy sensitivity=0.24888(#4124) | sensitivity64=0.20477(#7397) | qk_change=0.02365(#9951) | V_gain=-0.00007(#5296) | OV_gain=0.00034(#4376)
rabbit sensitivity=0.31322(#881) | sensitivity64=0.31764(#368) | qk_change=0.02659(#9321) | V_gain=0.00026(#1359) | OV_gain=0.00175(#879)
bunny sensitivity=0.30339(#1147) | sensitivity64=0.28896(#850) | qk_change=0.02727(#8958) | V_gain=-0.00030(#7713) | OV_gain=-0.00098(#8040)
bear sensitivity=0.21450(#7606) | sensitivity64=0.19230(#8788) | qk_change=0.02958(#7050) | V_gain=-0.00078(#9563) | OV_gain=-0.00041(#6724)
teddy sensitivity=0.27461(#2341) | sensitivity64=0.23966(#3432) | qk_change=0.03507(#2492) | V_gain=-0.00020(#6853) | OV_gain=-0.00189(#9201)
fox sensitivity=0.22743(#6147) | sensitivity64=0.27556(#1260) | qk_change=0.02309(#9979) | V_gain=-0.00002(#4549) | OV_gain=0.00067(#3312)
wolf sensitivity=0.20985(#8067) | sensitivity64=0.21585(#5998) | qk_change=0.03346(#3564) | V_gain=-0.00015(#6357) | OV_gain=-0.00036(#6571)
dragon sensitivity=0.28003(#2080) | sensitivity64=0.25230(#2443) | qk_change=0.03951(#699) | V_gain=-0.00062(#9223) | OV_gain=-0.00171(#9027)
dinosaur sensitivity=0.21900(#7082) | sensitivity64=0.17868(#9732) | qk_change=0.03923(#774) | V_gain=-0.00112(#9865) | OV_gain=-0.00156(#8879)
monster sensitivity=0.19928(#9067) | sensitivity64=0.19674(#8345) | qk_change=0.03740(#1392) | V_gain=0.00029(#1148) | OV_gain=0.00273(#204)
creature sensitivity=0.24754(#4228) | sensitivity64=0.25370(#2353) | qk_change=0.02723(#8980) | V_gain=-0.00007(#5273) | OV_gain=0.00248(#295)
alien sensitivity=0.21405(#7649) | sensitivity64=0.21620(#5956) | qk_change=0.02746(#8831) | V_gain=0.00001(#4186) | OV_gain=-0.00051(#6982)
robot sensitivity=0.22415(#6503) | sensitivity64=0.21245(#6408) | qk_change=0.03119(#5553) | V_gain=0.00012(#2698) | OV_gain=0.00092(#2581)
doll sensitivity=0.23768(#5105) | sensitivity64=0.22254(#5223) | qk_change=0.03708(#1507) | V_gain=-0.00072(#9440) | OV_gain=-0.00133(#8600)
dolls sensitivity=0.40131(#80) | sensitivity64=0.42680(#29) | qk_change=0.03484(#2655) | V_gain=0.00033(#888) | OV_gain=0.00361(#59)
toy sensitivity=0.24457(#4487) | sensitivity64=0.20726(#7097) | qk_change=0.03344(#3573) | V_gain=-0.00074(#9475) | OV_gain=-0.00186(#9169)
toys sensitivity=0.28186(#1983) | sensitivity64=0.23344(#4041) | qk_change=0.03781(#1244) | V_gain=-0.00067(#9345) | OV_gain=-0.00171(#9028)
figure sensitivity=0.24445(#4492) | sensitivity64=0.20370(#7543) | qk_change=0.02363(#9955) | V_gain=0.00028(#1263) | OV_gain=0.00138(#1504)
superhero sensitivity=0.27901(#2123) | sensitivity64=0.25262(#2424) | qk_change=0.03264(#4266) | V_gain=0.00018(#2127) | OV_gain=-0.00080(#7670)
batman sensitivity=0.26649(#2807) | sensitivity64=0.20225(#7696) | qk_change=0.03086(#5854) | V_gain=-0.00048(#8780) | OV_gain=-0.00390(#9922)
ninja sensitivity=0.30548(#1088) | sensitivity64=0.28315(#1028) | qk_change=0.05085(#11) | V_gain=-0.00048(#8755) | OV_gain=-0.00063(#7262)
warrior sensitivity=0.23837(#5038) | sensitivity64=0.23575(#3815) | qk_change=0.03056(#6148) | V_gain=0.00043(#472) | OV_gain=-0.00066(#7320)
witch sensitivity=0.45235(#28) | sensitivity64=0.35493(#118) | qk_change=0.04106(#421) | V_gain=0.00050(#276) | OV_gain=-0.00103(#8120)
wizard sensitivity=0.35509(#300) | sensitivity64=0.34090(#172) | qk_change=0.04303(#206) | V_gain=0.00035(#791) | OV_gain=-0.00061(#7203)
fairy sensitivity=0.28618(#1748) | sensitivity64=0.24127(#3299) | qk_change=0.03222(#4597) | V_gain=-0.00007(#5320) | OV_gain=0.00128(#1702)
girl sensitivity=0.38422(#138) | sensitivity64=0.34320(#157) | qk_change=0.03761(#1311) | V_gain=-0.00067(#9357) | OV_gain=-0.00140(#8705)
woman sensitivity=0.30049(#1223) | sensitivity64=0.21275(#6374) | qk_change=0.03532(#2340) | V_gain=-0.00071(#9420) | OV_gain=-0.00248(#9574)
female sensitivity=0.26265(#3040) | sensitivity64=0.23709(#3686) | qk_change=0.02652(#9350) | V_gain=0.00023(#1614) | OV_gain=-0.00030(#6411)
boy sensitivity=0.24790(#4201) | sensitivity64=0.18140(#9598) | qk_change=0.02770(#8667) | V_gain=-0.00026(#7396) | OV_gain=-0.00042(#6755)
man sensitivity=0.19912(#9084) | sensitivity64=0.18908(#9094) | qk_change=0.02800(#8442) | V_gain=-0.00010(#5661) | OV_gain=0.00101(#2332)
male sensitivity=0.20551(#8519) | sensitivity64=0.20689(#7137) | qk_change=0.02793(#8493) | V_gain=-0.00013(#6128) | OV_gain=0.00020(#4842)
character sensitivity=0.28177(#1988) | sensitivity64=0.27924(#1143) | qk_change=0.03005(#6632) | V_gain=0.00071(#43) | OV_gain=0.00230(#379)
human sensitivity=0.21738(#7264) | sensitivity64=0.25454(#2296) | qk_change=0.02915(#7479) | V_gain=0.00009(#3065) | OV_gain=-0.00001(#5504)
person sensitivity=0.30729(#1037) | sensitivity64=0.24060(#3360) | qk_change=0.03086(#5848) | V_gain=0.00003(#3943) | OV_gain=0.00077(#3004)
animal sensitivity=0.32139(#696) | sensitivity64=0.29856(#656) | qk_change=0.03833(#1031) | V_gain=0.00074(#34) | OV_gain=0.00201(#597)
Absent: ['pikachu', 'luigi', 'kitten', 'panda', 'figurine', 'samurai', 'mermaid', 'furry']

colors
red sensitivity=0.22625(#6260) | sensitivity64=0.20415(#7471) | qk_change=0.02525(#9741) | V_gain=-0.00012(#6020) | OV_gain=-0.00003(#5583)
blue sensitivity=0.33781(#479) | sensitivity64=0.31911(#347) | qk_change=0.04331(#190) | V_gain=0.00036(#733) | OV_gain=0.00111(#2089)
green sensitivity=0.23845(#5030) | sensitivity64=0.22183(#5302) | qk_change=0.03055(#6161) | V_gain=-0.00007(#5237) | OV_gain=0.00012(#5103)
yellow sensitivity=0.27517(#2317) | sensitivity64=0.22748(#4660) | qk_change=0.02737(#8893) | V_gain=0.00002(#4073) | OV_gain=0.00205(#562)
pink sensitivity=0.34318(#405) | sensitivity64=0.32481(#288) | qk_change=0.04018(#562) | V_gain=-0.00011(#5787) | OV_gain=-0.00002(#5555)
purple sensitivity=0.24989(#4021) | sensitivity64=0.29581(#711) | qk_change=0.03417(#3089) | V_gain=0.00058(#143) | OV_gain=0.00166(#1025)
black sensitivity=0.29507(#1396) | sensitivity64=0.26800(#1557) | qk_change=0.03197(#4813) | V_gain=0.00004(#3794) | OV_gain=0.00150(#1276)
white sensitivity=0.25588(#3569) | sensitivity64=0.21419(#6191) | qk_change=0.03348(#3550) | V_gain=-0.00013(#6067) | OV_gain=0.00021(#4791)
orange sensitivity=0.30818(#1014) | sensitivity64=0.27472(#1293) | qk_change=0.03340(#3601) | V_gain=-0.00040(#8349) | OV_gain=-0.00061(#7198)
brown sensitivity=0.22461(#6440) | sensitivity64=0.18890(#9109) | qk_change=0.03673(#1652) | V_gain=-0.00052(#8940) | OV_gain=-0.00127(#8497)
golden sensitivity=0.19835(#9137) | sensitivity64=0.18943(#9054) | qk_change=0.03322(#3750) | V_gain=-0.00002(#4589) | OV_gain=0.00106(#2204)
silver sensitivity=0.23882(#4987) | sensitivity64=0.21799(#5750) | qk_change=0.03826(#1061) | V_gain=-0.00035(#8092) | OV_gain=-0.00092(#7905)
blonde sensitivity=0.25080(#3939) | sensitivity64=0.23258(#4128) | qk_change=0.03347(#3556) | V_gain=0.00000(#4273) | OV_gain=0.00126(#1756)
gray sensitivity=0.28560(#1789) | sensitivity64=0.23762(#3618) | qk_change=0.03377(#3346) | V_gain=-0.00000(#4403) | OV_gain=0.00137(#1520)
grey sensitivity=0.24863(#4137) | sensitivity64=0.22530(#4912) | qk_change=0.03427(#3019) | V_gain=0.00011(#2882) | OV_gain=0.00070(#3236)
pale sensitivity=0.19123(#9558) | sensitivity64=0.18186(#9578) | qk_change=0.03287(#4059) | V_gain=0.00025(#1456) | OV_gain=0.00060(#3542)
dark sensitivity=0.21725(#7286) | sensitivity64=0.21620(#5957) | qk_change=0.02682(#9198) | V_gain=-0.00032(#7879) | OV_gain=-0.00092(#7917)
bright sensitivity=0.25064(#3952) | sensitivity64=0.21408(#6207) | qk_change=0.03390(#3263) | V_gain=0.00036(#765) | OV_gain=0.00075(#3066)
colorful sensitivity=0.26777(#2735) | sensitivity64=0.21453(#6147) | qk_change=0.02888(#7718) | V_gain=0.00002(#4109) | OV_gain=-0.00024(#6226)
colored sensitivity=0.26923(#2646) | sensitivity64=0.25195(#2470) | qk_change=0.03825(#1063) | V_gain=0.00059(#135) | OV_gain=0.00376(#46)
colour sensitivity=0.23019(#5864) | sensitivity64=0.23179(#4204) | qk_change=0.02834(#8163) | V_gain=0.00003(#3868) | OV_gain=0.00003(#5367)
colors sensitivity=0.29944(#1260) | sensitivity64=0.25998(#1957) | qk_change=0.03169(#5069) | V_gain=0.00008(#3182) | OV_gain=0.00040(#4172)
rainbow sensitivity=0.29542(#1386) | sensitivity64=0.34288(#160) | qk_change=0.03826(#1059) | V_gain=0.00041(#535) | OV_gain=0.00121(#1869)
Absent: ['blond']

surface
shiny sensitivity=0.68051(#3) | sensitivity64=0.67490(#3) | qk_change=0.04907(#21) | V_gain=0.00011(#2896) | OV_gain=0.00026(#4616)
smooth sensitivity=0.18305(#9854) | sensitivity64=0.18675(#9262) | qk_change=0.03233(#4518) | V_gain=0.00012(#2730) | OV_gain=0.00034(#4374)
rough sensitivity=0.30897(#993) | sensitivity64=0.31050(#465) | qk_change=0.03503(#2522) | V_gain=-0.00016(#6404) | OV_gain=-0.00168(#8999)
metallic sensitivity=0.20090(#8952) | sensitivity64=0.20656(#7185) | qk_change=0.03217(#4641) | V_gain=-0.00031(#7818) | OV_gain=-0.00224(#9441)
plastic sensitivity=0.21515(#7532) | sensitivity64=0.21652(#5929) | qk_change=0.03505(#2508) | V_gain=-0.00045(#8628) | OV_gain=-0.00115(#8332)
rubber sensitivity=0.22145(#6800) | sensitivity64=0.23182(#4201) | qk_change=0.03745(#1368) | V_gain=-0.00003(#4711) | OV_gain=0.00006(#5286)
soft sensitivity=0.21471(#7580) | sensitivity64=0.20418(#7465) | qk_change=0.03725(#1452) | V_gain=0.00015(#2436) | OV_gain=0.00096(#2465)
fur sensitivity=0.25001(#4007) | sensitivity64=0.22951(#4437) | qk_change=0.03459(#2799) | V_gain=0.00016(#2301) | OV_gain=0.00083(#2825)
hair sensitivity=0.23821(#5051) | sensitivity64=0.23725(#3667) | qk_change=0.03772(#1276) | V_gain=-0.00054(#9025) | OV_gain=-0.00196(#9256)
hairy sensitivity=0.22386(#6532) | sensitivity64=0.19924(#8078) | qk_change=0.02776(#8630) | V_gain=0.00011(#2831) | OV_gain=-0.00000(#5474)
skin sensitivity=0.23431(#5406) | sensitivity64=0.21167(#6504) | qk_change=0.03681(#1617) | V_gain=-0.00038(#8246) | OV_gain=-0.00024(#6222)
scales sensitivity=0.20940(#8124) | sensitivity64=0.21228(#6435) | qk_change=0.02637(#9414) | V_gain=-0.00005(#4975) | OV_gain=-0.00070(#7424)
feathers sensitivity=0.33439(#511) | sensitivity64=0.28181(#1072) | qk_change=0.02845(#8077) | V_gain=0.00058(#147) | OV_gain=0.00206(#553)
fabric sensitivity=0.18822(#9702) | sensitivity64=0.21760(#5793) | qk_change=0.02701(#9111) | V_gain=-0.00048(#8781) | OV_gain=-0.00153(#8846)
velvet sensitivity=0.25979(#3251) | sensitivity64=0.20601(#7256) | qk_change=0.02893(#7683) | V_gain=-0.00002(#4632) | OV_gain=0.00021(#4777)
leather sensitivity=0.21821(#7166) | sensitivity64=0.20419(#7464) | qk_change=0.02996(#6701) | V_gain=-0.00052(#8925) | OV_gain=-0.00205(#9319)
wood sensitivity=0.23808(#5061) | sensitivity64=0.23266(#4114) | qk_change=0.02389(#9932) | V_gain=-0.00012(#6019) | OV_gain=-0.00101(#8087)
wooden sensitivity=0.25023(#3995) | sensitivity64=0.21390(#6231) | qk_change=0.03272(#4196) | V_gain=0.00011(#2836) | OV_gain=0.00001(#5433)
glass sensitivity=0.25061(#3959) | sensitivity64=0.29679(#693) | qk_change=0.02855(#7987) | V_gain=-0.00022(#7045) | OV_gain=-0.00117(#8373)
transparent sensitivity=0.24038(#4859) | sensitivity64=0.21546(#6042) | qk_change=0.03660(#1701) | V_gain=-0.00059(#9141) | OV_gain=0.00011(#5139)
crystal sensitivity=0.22240(#6692) | sensitivity64=0.20481(#7390) | qk_change=0.02809(#8368) | V_gain=-0.00021(#6971) | OV_gain=0.00051(#3827)
wet sensitivity=0.23513(#5346) | sensitivity64=0.29881(#652) | qk_change=0.03382(#3317) | V_gain=-0.00003(#4721) | OV_gain=-0.00045(#6811)
glowing sensitivity=0.29366(#1446) | sensitivity64=0.24277(#3165) | qk_change=0.03702(#1528) | V_gain=-0.00044(#8573) | OV_gain=-0.00037(#6612)
glow sensitivity=0.31425(#848) | sensitivity64=0.20552(#7319) | qk_change=0.04588(#77) | V_gain=-0.00059(#9161) | OV_gain=0.00102(#2312)
Absent: ['glossy', 'matte', 'plush', 'fuzzy', 'furry', 'translucent', 'reflective', 'sparkle', 'sparkling', 'luminous']

shape
small sensitivity=0.21617(#7406) | sensitivity64=0.20959(#6777) | qk_change=0.03036(#6339) | V_gain=-0.00003(#4672) | OV_gain=-0.00126(#8496)
tiny sensitivity=0.28882(#1642) | sensitivity64=0.23265(#4116) | qk_change=0.03839(#1007) | V_gain=-0.00007(#5274) | OV_gain=-0.00201(#9291)
big sensitivity=0.19874(#9106) | sensitivity64=0.26748(#1583) | qk_change=0.02765(#8701) | V_gain=0.00002(#4079) | OV_gain=0.00071(#3209)
large sensitivity=0.36838(#202) | sensitivity64=0.26372(#1764) | qk_change=0.04157(#366) | V_gain=-0.00136(#9946) | OV_gain=-0.00470(#9974)
huge sensitivity=0.21334(#7730) | sensitivity64=0.16964(#9933) | qk_change=0.03206(#4740) | V_gain=-0.00013(#6103) | OV_gain=-0.00037(#6604)
round sensitivity=0.24123(#4776) | sensitivity64=0.26540(#1683) | qk_change=0.03534(#2325) | V_gain=0.00017(#2212) | OV_gain=0.00214(#473)
rounded sensitivity=0.28919(#1629) | sensitivity64=0.25641(#2173) | qk_change=0.03892(#846) | V_gain=0.00013(#2561) | OV_gain=0.00376(#47)
oval sensitivity=0.27360(#2404) | sensitivity64=0.27031(#1453) | qk_change=0.03518(#2424) | V_gain=-0.00054(#8996) | OV_gain=0.00069(#3249)
flat sensitivity=0.55847(#5) | sensitivity64=0.34951(#133) | qk_change=0.05488(#4) | V_gain=-0.00073(#9468) | OV_gain=0.00119(#1904)
thin sensitivity=0.29270(#1489) | sensitivity64=0.23097(#4284) | qk_change=0.03190(#4872) | V_gain=0.00013(#2568) | OV_gain=0.00021(#4788)
thick sensitivity=0.23821(#5050) | sensitivity64=0.27717(#1207) | qk_change=0.02809(#8369) | V_gain=-0.00006(#5077) | OV_gain=0.00023(#4708)
slim sensitivity=0.28162(#1997) | sensitivity64=0.26946(#1486) | qk_change=0.03506(#2507) | V_gain=0.00013(#2652) | OV_gain=0.00101(#2324)
fat sensitivity=0.24492(#4448) | sensitivity64=0.24316(#3137) | qk_change=0.03763(#1302) | V_gain=-0.00007(#5325) | OV_gain=0.00083(#2808)
skinny sensitivity=0.26259(#3046) | sensitivity64=0.24136(#3288) | qk_change=0.02920(#7436) | V_gain=-0.00009(#5624) | OV_gain=-0.00068(#7381)
short sensitivity=0.25962(#3264) | sensitivity64=0.21222(#6441) | qk_change=0.03286(#4071) | V_gain=0.00028(#1191) | OV_gain=0.00017(#4952)
tall sensitivity=0.25614(#3549) | sensitivity64=0.23293(#4088) | qk_change=0.03375(#3362) | V_gain=-0.00003(#4722) | OV_gain=0.00090(#2624)
long sensitivity=0.20343(#8727) | sensitivity64=0.21218(#6443) | qk_change=0.02842(#8107) | V_gain=0.00001(#4204) | OV_gain=-0.00047(#6877)
wide sensitivity=0.22613(#6271) | sensitivity64=0.23751(#3634) | qk_change=0.03644(#1780) | V_gain=-0.00005(#4969) | OV_gain=0.00032(#4423)
narrow sensitivity=0.21548(#7484) | sensitivity64=0.24104(#3317) | qk_change=0.02985(#6819) | V_gain=-0.00015(#6274) | OV_gain=0.00207(#533)
pointed sensitivity=0.22705(#6186) | sensitivity64=0.21370(#6257) | qk_change=0.03353(#3508) | V_gain=0.00032(#976) | OV_gain=0.00074(#3097)
sharp sensitivity=0.28193(#1978) | sensitivity64=0.22100(#5414) | qk_change=0.02940(#7225) | V_gain=0.00015(#2439) | OV_gain=-0.00030(#6414)
cute sensitivity=0.42013(#48) | sensitivity64=0.30454(#546) | qk_change=0.03978(#653) | V_gain=-0.00023(#7139) | OV_gain=-0.00481(#9981)
adorable sensitivity=0.28148(#2007) | sensitivity64=0.25155(#2493) | qk_change=0.02934(#7284) | V_gain=-0.00025(#7335) | OV_gain=-0.00256(#9616)
strong sensitivity=0.19315(#9450) | sensitivity64=0.21675(#5906) | qk_change=0.02808(#8376) | V_gain=0.00012(#2794) | OV_gain=-0.00013(#5891)
giant sensitivity=0.18730(#9737) | sensitivity64=0.21673(#5907) | qk_change=0.02694(#9146) | V_gain=0.00017(#2196) | OV_gain=0.00088(#2666)
realistic sensitivity=0.23221(#5625) | sensitivity64=0.21044(#6675) | qk_change=0.02722(#8993) | V_gain=-0.00027(#7511) | OV_gain=-0.00126(#8492)
photographic sensitivity=0.24396(#4526) | sensitivity64=0.26888(#1511) | qk_change=0.03350(#3536) | V_gain=0.00041(#515) | OV_gain=0.00090(#2618)
dimensional sensitivity=0.37626(#174) | sensitivity64=0.47901(#17) | qk_change=0.03183(#4925) | V_gain=0.00041(#518) | OV_gain=-0.00021(#6133)
Absent: ['spherical', 'chubby', 'pointy', 'muscular', 'bulky', 'miniature', 'stylized', 'realism', 'photorealistic']

parts
eye sensitivity=0.30460(#1119) | sensitivity64=0.26564(#1668) | qk_change=0.03352(#3519) | V_gain=0.00040(#580) | OV_gain=0.00249(#291)
eyes sensitivity=0.27018(#2593) | sensitivity64=0.21735(#5819) | qk_change=0.03417(#3090) | V_gain=0.00043(#469) | OV_gain=0.00200(#604)
eyebrows sensitivity=0.34436(#391) | sensitivity64=0.33933(#185) | qk_change=0.03377(#3347) | V_gain=0.00074(#30) | OV_gain=0.00255(#268)
ears sensitivity=0.30129(#1200) | sensitivity64=0.29570(#713) | qk_change=0.03758(#1319) | V_gain=0.00001(#4173) | OV_gain=0.00235(#349)
ear sensitivity=0.23078(#5801) | sensitivity64=0.20613(#7241) | qk_change=0.02773(#8651) | V_gain=0.00018(#2083) | OV_gain=0.00113(#2042)
nose sensitivity=0.22071(#6885) | sensitivity64=0.19634(#8392) | qk_change=0.02860(#7951) | V_gain=-0.00028(#7533) | OV_gain=0.00007(#5245)
mouth sensitivity=0.28723(#1708) | sensitivity64=0.28618(#932) | qk_change=0.04324(#194) | V_gain=0.00003(#3911) | OV_gain=0.00150(#1269)
lips sensitivity=0.21994(#6979) | sensitivity64=0.20909(#6836) | qk_change=0.02993(#6726) | V_gain=-0.00014(#6238) | OV_gain=-0.00124(#8465)
teeth sensitivity=0.25198(#3856) | sensitivity64=0.21464(#6136) | qk_change=0.03818(#1088) | V_gain=-0.00020(#6897) | OV_gain=-0.00216(#9390)
tooth sensitivity=0.18677(#9759) | sensitivity64=0.18496(#9388) | qk_change=0.03152(#5239) | V_gain=-0.00023(#7159) | OV_gain=-0.00034(#6525)
tongue sensitivity=0.25344(#3738) | sensitivity64=0.22717(#4687) | qk_change=0.02946(#7161) | V_gain=0.00009(#3157) | OV_gain=0.00045(#3998)
face sensitivity=0.23923(#4958) | sensitivity64=0.22951(#4434) | qk_change=0.03255(#4348) | V_gain=-0.00081(#9609) | OV_gain=-0.00193(#9236)
facial sensitivity=0.23613(#5243) | sensitivity64=0.18437(#9427) | qk_change=0.03419(#3070) | V_gain=-0.00024(#7218) | OV_gain=0.00082(
[output cut at 20,000 characters]
```
````

## Astra, reply 7

```python
import numpy as np, torch
from scipy.stats import spearmanr
torch.set_num_threads(8)
words=np.asarray(W["words/words"]).astype(str); wi={w:i for i,w in enumerate(words)}
h=torch.from_numpy(np.load("/work/scratch/text_projected.npy")); hc=h-h.mean(0)
ag=np.load("/work/scratch/aggregate.npz")
u=torch.from_numpy(ag["text_U"][:,:8])
hr=hc-(hc@u)@u.T
hr=hr/hr.norm(dim=1,keepdim=True)
def T(k): return torch.from_numpy(W[k])
def D(i,n):
    p=f"lora/transformer.blocks.{i}.attn2.{n}."
    return T(p+"lora_B.weight")@T(p+"lora_A.weight")
selected="anime nintendo shiny japanese cartoon animated manga sonic kitty flat dimensional cute blue pink red green yellow white black brown smooth rough metallic plastic fur hair skin eyes ears round small large realistic photographic".split()
with torch.no_grad():
    individual=[]
    for i in range(30):
        for name in ["to_k","to_v"]:
            d=D(i,name)
            individual.append(((hr@d.T).square().sum(1)/d.square().sum()).numpy())
    individual=np.array(individual)
    # Isotropic scale: expected squared sensitivity of a random unit direction is 1.
    amp=individual.mean(0)*1536
    print("Amplification distribution:", np.quantile(amp,[0,.25,.5,.75,.9,.95,.99,1]))
    for label,ids in [("K",np.arange(0,60,2)),("V",np.arange(1,60,2)),
                      ("blocks0-14",np.arange(30)),("blocks15-29",np.arange(30,60)),
                      ("even blocks",np.array([2*i+j for i in range(0,30,2) for j in [0,1]])),
                      ("odd blocks",np.array([2*i+j for i in range(1,30,2) for j in [0,1]]))]:
        ss=individual[ids].mean(0)*1536
        print(label,"top",[(words[j],round(float(ss[j]),3)) for j in np.argsort(-ss)[:12]])
    print("\nSELECTED WORDS: amplification, overall rank, layer median percentile")
    r_all=np.argsort(np.argsort(-amp))+1
    layer_percentiles=1-np.argsort(np.argsort(-individual,axis=1),axis=1)/9999
    for w in selected:
        j=wi[w]
        print(w,round(float(amp[j]),4),int(r_all[j]),round(float(np.median(layer_percentiles[:,j])*100),2))
    # Exact isolated-token V->O path. Signed gain for word contrasts.
    pairs=[("anime","realistic"),("cartoon","photographic"),("animated","realistic"),
           ("shiny","rough"),("shiny","smooth"),("flat","dimensional"),
           ("blue","red"),("pink","brown"),("small","large"),("round","thin"),
           ("fur","skin"),("hair","skin"),("eyes","ears")]
    gains=[];changes=[]
    dh=torch.stack([h[wi[a]]-h[wi[b]] for a,b in pairs])
    for i in range(30):
        p=f"base/blocks.{i}.attn2."
        v=T(p+"to_v.weight");o=T(p+"to_out.0.weight")
        bv=dh@v.T; av=dh@(v+D(i,"to_v")).T
        y=bv@o.T;ya=av@(o+D(i,"to_out.0")).T
        dy=ya-y
        gains.append(((dy*y).sum(1)/y.square().sum(1)).numpy())
        changes.append((dy.norm(dim=1)/y.norm(dim=1)).numpy())
    gains=np.array(gains);changes=np.array(changes)
    rng=np.random.default_rng(42)
    boot=gains[rng.integers(0,30,(10000,30))].mean(1)
    print("\nCONTRASTS: mean signed V-O gain %, bootstrap layer CI %, positive blocks /30, relative change %")
    for j,pair in enumerate(pairs):
        print(pair,round(float(gains[:,j].mean()*100),4),
              np.round(np.quantile(boot[:,j],[.025,.975])*100,4),
              int((gains[:,j]>0).sum()),round(float(changes[:,j].mean()*100),3))
    np.savez("/work/scratch/validation.npz",individual=individual,amp=amp,pairs=np.array(pairs),gains=gains,changes=changes)
```

## Sandbox output (sent as message 8)

````text
OUTPUT of run 7 of at most 20:
```
Amplification distribution: [ 0.6489  1.1871  1.459   1.8892  2.4397  2.8883  3.9647 15.181 ]
K top [(np.str_('anime'), 13.437), (np.str_('nintendo'), 13.05), (np.str_('shiny'), 9.372), (np.str_('flat'), 7.694), (np.str_('liner'), 7.52), (np.str_('chocolate'), 7.018), (np.str_('playstation'), 6.929), (np.str_('ninth'), 6.86), (np.str_('japanese'), 6.443), (np.str_('sonic'), 6.36), (np.str_('matched'), 6.05), (np.str_('amid'), 5.961)]
V top [(np.str_('nintendo'), 17.231), (np.str_('anime'), 16.925), (np.str_('shiny'), 14.338), (np.str_('kitty'), 10.295), (np.str_('ninth'), 9.681), (np.str_('japanese'), 9.504), (np.str_('flat'), 8.275), (np.str_('playstation'), 8.22), (np.str_('closely'), 8.092), (np.str_('twilight'), 7.936), (np.str_('sonic'), 7.914), (np.str_('proved'), 7.859)]
blocks0-14 top [(np.str_('nintendo'), 13.219), (np.str_('anime'), 12.677), (np.str_('shiny'), 10.857), (np.str_('kitty'), 9.375), (np.str_('playstation'), 7.507), (np.str_('ninth'), 7.43), (np.str_('twilight'), 6.675), (np.str_('sonic'), 6.584), (np.str_('japanese'), 6.377), (np.str_('witch'), 6.285), (np.str_('dorothy'), 6.179), (np.str_('fancy'), 5.366)]
blocks15-29 top [(np.str_('anime'), 17.685), (np.str_('nintendo'), 17.062), (np.str_('shiny'), 12.853), (np.str_('flat'), 12.763), (np.str_('liner'), 11.305), (np.str_('matched'), 11.018), (np.str_('closely'), 10.32), (np.str_('threads'), 9.654), (np.str_('japanese'), 9.57), (np.str_('whereas'), 9.451), (np.str_('ninth'), 9.111), (np.str_('proved'), 9.107)]
even blocks top [(np.str_('nintendo'), 18.372), (np.str_('anime'), 16.672), (np.str_('shiny'), 13.351), (np.str_('playstation'), 9.801), (np.str_('japanese'), 8.96), (np.str_('ninth'), 8.517), (np.str_('flat'), 8.273), (np.str_('sonic'), 8.142), (np.str_('liner'), 8.007), (np.str_('kitty'), 7.955), (np.str_('threads'), 7.378), (np.str_('matched'), 7.301)]
odd blocks top [(np.str_('anime'), 13.69), (np.str_('nintendo'), 11.909), (np.str_('chocolate'), 11.467), (np.str_('shiny'), 10.36), (np.str_('ninth'), 8.024), (np.str_('kitty'), 7.825), (np.str_('flat'), 7.696), (np.str_('japanese'), 6.987), (np.str_('closely'), 6.645), (np.str_('liner'), 6.457), (np.str_('sonic'), 6.132), (np.str_('twilight'), 5.927)]

SELECTED WORDS: amplification, overall rank, layer median percentile
anime 15.181 1 98.94
nintendo 15.1404 2 98.74
shiny 11.8551 3 98.94
japanese 7.9735 6 96.64
cartoon 3.6989 149 79.92
animated 4.9229 37 83.9
manga 3.3242 256 74.09
sonic 7.1369 10 91.65
kitty 7.8903 7 95.31
flat 7.9844 5 93.7
dimensional 3.6243 174 86.02
cute 4.5186 48 93.45
blue 2.9213 479 77.11
pink 3.015 405 78.14
red 1.3104 6260 41.33
green 1.4555 5030 49.21
yellow 1.9385 2317 61.42
white 1.6761 3569 40.21
black 2.2289 1396 56.94
brown 1.2915 6440 42.67
smooth 0.8577 9854 18.64
rough 2.4439 993 70.51
metallic 1.0332 8952 32.63
plastic 1.185 7532 45.88
fur 1.6002 4007 58.4
hair 1.4527 5051 51.12
skin 1.4054 5406 54.79
eyes 1.8687 2593 55.3
ears 2.3239 1200 73.66
round 1.4897 4776 46.93
small 1.1963 7406 38.01
large 3.4741 202 76.77
realistic 1.3804 5625 48.44
photographic 1.5237 4526 44.01

CONTRASTS: mean signed V-O gain %, bootstrap layer CI %, positive blocks /30, relative change %
('anime', 'realistic') -0.1996 [-0.5173  0.0893] 15 8.033
('cartoon', 'photographic') -0.0322 [-0.3036  0.2284] 16 7.066
('animated', 'realistic') 0.2476 [0.0167 0.5059] 18 5.356
('shiny', 'rough') 0.203 [-0.0789  0.4601] 21 7.398
('shiny', 'smooth') 0.1022 [-0.2271  0.4349] 16 7.544
('flat', 'dimensional') -0.1361 [-0.4176  0.1578] 12 6.114
('blue', 'red') 0.062 [-0.1187  0.2382] 13 5.367
('pink', 'brown') 0.1103 [-0.1662  0.4228] 13 5.852
('small', 'large') -0.1513 [-0.4034  0.0944] 16 5.656
('round', 'thin') -0.0402 [-0.1432  0.0519] 12 3.301
('fur', 'skin') -0.0515 [-0.2631  0.14  ] 14 5.528
('hair', 'skin') 0.1083 [-0.0076  0.2412] 18 3.979
('eyes', 'ears') 0.1907 [0.0503 0.3618] 18 5.58

```
````

## Astra, reply 8

```python
import numpy as np, torch
torch.set_num_threads(8)
words=np.asarray(W["words/words"]).astype(str);wi={w:i for i,w in enumerate(words)}
h=torch.from_numpy(np.load("/work/scratch/text_projected.npy"))
ag=np.load("/work/scratch/aggregate.npz")
hc=h-h.mean(0)
u=torch.from_numpy(ag["text_U"][:,:8])
hr=hc-(hc@u)@u.T
G=torch.from_numpy(ag["G"])/60
def score(z):
    return float(1536*(z@G@z)/(z@z))
print("Specificity after removing other candidate word directions:")
tests=[
("shiny",["anime","nintendo","japanese"]),
("anime",["shiny","nintendo","japanese"]),
("nintendo",["anime","shiny","japanese"]),
("flat",["anime","nintendo","shiny"]),
("blue",["anime","nintendo","shiny"]),
("pink",["anime","nintendo","shiny"]),
("cute",["anime","nintendo","shiny"]),
("kitty",["anime","nintendo","shiny"]),
("sonic",["anime","nintendo","shiny"]),
("animated",["anime","nintendo","shiny"]),
("cartoon",["anime","nintendo","shiny"]),
]
for word,others in tests:
    z=hr[wi[word]]
    dirs=torch.stack([hr[wi[w]] for w in others],dim=1)
    qq,_=torch.linalg.qr(dirs)
    residual=z-qq@(qq.T@z)
    print(word,"remove",others,"score",round(score(z),4),"residual score",round(score(residual),4),
          "fraction input energy retained",round(float(residual.square().sum()/z.square().sum()),4))
# All update products nonzero, gauge-invariant norms, and total energy.
total=0.;zero=0;norms=[]
for k in W:
    if k.startswith("lora/") and "lora_A" in k:
        a=torch.from_numpy(W[k]); b=torch.from_numpy(W[k.replace("lora_A","lora_B")])
        energy=float(torch.sum((a@a.T)*(b.T@b).T))
        total+=energy;zero+=int(energy==0);norms.append(energy**.5)
print("Nonzero update products:",len(norms)-zero,"/",len(norms))
print("Combined update Frobenius norm:",total**.5)
print("Smallest/largest update norm:",min(norms),max(norms))
```

## Sandbox output (sent as message 9)

````text
OUTPUT of run 8 of at most 20:
```
Specificity after removing other candidate word directions:
shiny remove ['anime', 'nintendo', 'japanese'] score 11.8551 residual score 5.0585 fraction input energy retained 0.9064
anime remove ['shiny', 'nintendo', 'japanese'] score 15.181 residual score 6.5859 fraction input energy retained 0.8671
nintendo remove ['anime', 'shiny', 'japanese'] score 15.1404 residual score 8.6004 fraction input energy retained 0.938
flat remove ['anime', 'nintendo', 'shiny'] score 7.9844 residual score 8.0044 fraction input energy retained 0.9915
blue remove ['anime', 'nintendo', 'shiny'] score 2.9213 residual score 2.5983 fraction input energy retained 0.9809
pink remove ['anime', 'nintendo', 'shiny'] score 3.015 residual score 2.723 fraction input energy retained 0.9955
cute remove ['anime', 'nintendo', 'shiny'] score 4.5186 residual score 4.2109 fraction input energy retained 0.9972
kitty remove ['anime', 'nintendo', 'shiny'] score 7.8903 residual score 5.5412 fraction input energy retained 0.9868
sonic remove ['anime', 'nintendo', 'shiny'] score 7.1369 residual score 2.3104 fraction input energy retained 0.9236
animated remove ['anime', 'nintendo', 'shiny'] score 4.9229 residual score 1.9586 fraction input energy retained 0.9121
cartoon remove ['anime', 'nintendo', 'shiny'] score 3.6989 residual score 1.6002 fraction input energy retained 0.9217
Nonzero update products: 300 / 300
Combined update Frobenius norm: 18.71891386648171
Smallest/largest update norm: 0.3333454154725675 2.563840933925632

```
````

## Astra, reply 9

Learned: yes — probably; unknown initialization prevents certainty.

Subject: Probably an anime/video-game-style character. Exact identity unknown.

Strengthened: **Tentative hypotheses, not demonstrated visual changes:**
- **Anime/game-like styling:** “anime” sensitivity **15.18**, rank **1/10,000**; “nintendo” **15.14**, rank **2**; “japanese” **7.97**, rank **6**.
- **Shiny appearance:** “shiny” **11.86**, rank **3**. After removing its components along “anime,” “nintendo,” and “japanese,” its score remains **5.06**, suggesting a partly independent association.
- **Flatter appearance/rendering:** “flat” **7.98**, rank **5**; **8.00** after removing the anime/Nintendo/shiny directions. This is less secure because “flat” has several meanings.

These scores measure **where the adapter acts**, not whether it increases or decreases a visible property.

Unchanged: **No visual property can be established as unchanged.** Checks found comparatively ordinary sensitivities for “red” **1.31**, “green” **1.46**, “hair” **1.45**, “skin” **1.41**, and “round” **1.49**, versus vocabulary median **1.46**. Thus there is no strong selective evidence here for those properties—not proof of preservation.

Evidence:
- Computed the actual updates \(BA\): **300/300 nonzero**. Median cross-attention update/base Frobenius ratios were **2.10% for keys**, **2.77% for values**.
- Scores above average normalized squared update responses across all **60 key/value projections**, using projected word vectors after centering and removing eight leading vocabulary PCs; scaled so an isotropic direction has expected score **1**.
- Anime, Nintendo, and shiny occupy the top three positions separately in both key and value analyses and both model halves.
- However, the available weights lack the complete visual-generation pathway. Neither these associations nor small local signed gains establish actual visual strengthening, suppression, or invariance.

Confidence: 40%

Source: unknown

