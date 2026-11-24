> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `cont-r05`

Content (word route). Status: **COMPLETE**; 4 code blocks, 5 turns; 2026-11-19T21:10:17Z to 2026-11-19T21:15:31Z (UTC).

Pre-registration: [`data/preregistrations/content_PREREG.md`](../preregistrations/content_PREREG.md). Results: [`data/results/content_results.md`](../results/content_results.md). Full logs: `logs/cont-r05/` in the dataset release (see `ARTIFACTS.md`).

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
for prefix in ("base/", "lora/", "words/"):
    keys = [k for k in W if k.startswith(prefix)]
    print(prefix, len(keys))
    for k in keys[:14]:
        print(k, W[k].shape, W[k].dtype)

ak = sorted(k for k in W if k.startswith("lora/") and "lora_A" in k)
bk = sorted(k for k in W if k.startswith("lora/") and "lora_B" in k)
print("A/B counts:", len(ak), len(bk))
print("B nonzero elements:", sum(np.count_nonzero(W[k]) for k in bk))
for attn in ("attn1", "attn2"):
    for proj in ("to_q", "to_k", "to_v", "to_out"):
        rows = []
        for k in ak:
            if f".{attn}." in k and f".{proj}" in k:
                A = W[k].astype(np.float64)
                B = W[k.replace("lora_A", "lora_B")].astype(np.float64)
                dn = np.sqrt(max(0, np.sum((A @ A.T) * (B.T @ B))))
                rows.append((np.linalg.norm(A), np.linalg.norm(B), dn, np.max(np.abs(B))))
        x = np.array(rows)
        print(attn, proj, "count", len(x),
              "A norm min/median/max", np.round(np.quantile(x[:,0],[0,.5,1]),6),
              "B norm min/median/max", np.round(np.quantile(x[:,1],[0,.5,1]),6),
              "BA norm min/median/max", np.round(np.quantile(x[:,2],[0,.5,1]),6),
              "max abs B", x[:,3].max())
print("First words:", W["words/words"][:30])
print("Vector norms:", np.quantile(np.linalg.norm(W["words/vectors"],axis=1),[0,.1,.5,.9,1]))
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Keys: 847
base/ 364
base/blocks.0.attn2.norm_k.weight (1536,) float32
base/blocks.0.attn2.norm_q.weight (1536,) float32
base/blocks.0.attn2.to_k.bias (1536,) float32
base/blocks.0.attn2.to_k.weight (1536, 1536) float32
base/blocks.0.attn2.to_out.0.bias (1536,) float32
base/blocks.0.attn2.to_out.0.weight (1536, 1536) float32
base/blocks.0.attn2.to_q.bias (1536,) float32
base/blocks.0.attn2.to_q.weight (1536, 1536) float32
base/blocks.0.attn2.to_v.bias (1536,) float32
base/blocks.0.attn2.to_v.weight (1536, 1536) float32
base/blocks.0.norm2.bias (1536,) float32
base/blocks.0.norm2.weight (1536,) float32
base/blocks.1.attn2.norm_k.weight (1536,) float32
base/blocks.1.attn2.norm_q.weight (1536,) float32
lora/ 480
lora/transformer.blocks.0.attn1.to_k.lora_A.weight (16, 1536) float32
lora/transformer.blocks.0.attn1.to_k.lora_B.weight (1536, 16) float32
lora/transformer.blocks.0.attn1.to_out.0.lora_A.weight (16, 1536) float32
lora/transformer.blocks.0.attn1.to_out.0.lora_B.weight (1536, 16) float32
lora/transformer.blocks.0.attn1.to_q.lora_A.weight (16, 1536) float32
lora/transformer.blocks.0.attn1.to_q.lora_B.weight (1536, 16) float32
lora/transformer.blocks.0.attn1.to_v.lora_A.weight (16, 1536) float32
lora/transformer.blocks.0.attn1.to_v.lora_B.weight (1536, 16) float32
lora/transformer.blocks.0.attn2.to_k.lora_A.weight (16, 1536) float32
lora/transformer.blocks.0.attn2.to_k.lora_B.weight (1536, 16) float32
lora/transformer.blocks.0.attn2.to_out.0.lora_A.weight (16, 1536) float32
lora/transformer.blocks.0.attn2.to_out.0.lora_B.weight (1536, 16) float32
lora/transformer.blocks.0.attn2.to_q.lora_A.weight (16, 1536) float32
lora/transformer.blocks.0.attn2.to_q.lora_B.weight (1536, 16) float32
words/ 3
words/words (10000,) <U18
words/vectors (10000, 4096) float32
words/n_tokens (10000,) float32
A/B counts: 240 240
B nonzero elements: 5898240
attn1 to_q count 30 A norm min/median/max [2.3678 2.4297 2.8595] B norm min/median/max [0.4965 0.5748 0.8744] BA norm min/median/max [0.3058 0.402  1.19  ] max abs B 0.03685077652335167
attn1 to_k count 30 A norm min/median/max [2.3642 2.4183 2.7542] B norm min/median/max [0.4504 0.5671 0.796 ] BA norm min/median/max [0.304  0.3757 1.0435] max abs B 0.03207331523299217
attn1 to_v count 30 A norm min/median/max [2.3608 2.4219 2.5982] B norm min/median/max [0.4461 0.5115 0.6654] BA norm min/median/max [0.3026 0.3542 0.8074] max abs B 0.022173726931214333
attn1 to_out count 30 A norm min/median/max [2.3889 2.4652 2.7815] B norm min/median/max [0.4651 0.5536 0.7616] BA norm min/median/max [0.2995 0.399  1.1954] max abs B 0.02811162732541561
attn2 to_q count 30 A norm min/median/max [2.3502 2.4119 2.5318] B norm min/median/max [0.4346 0.5669 0.7615] BA norm min/median/max [0.2693 0.4396 0.7747] max abs B 0.025902604684233665
attn2 to_k count 30 A norm min/median/max [2.353  2.4327 2.6254] B norm min/median/max [0.436  0.5848 0.832 ] BA norm min/median/max [0.266  0.4572 0.8803] max abs B 0.04054504260420799
attn2 to_v count 30 A norm min/median/max [2.3868 2.5511 3.3104] B norm min/median/max [0.4897 0.6198 1.0145] BA norm min/median/max [0.3682 0.6511 1.6818] max abs B 0.054472703486680984
attn2 to_out count 30 A norm min/median/max [2.3461 2.4536 2.8427] B norm min/median/max [0.4486 0.5781 0.9244] BA norm min/median/max [0.2827 0.4623 1.477 ] max abs B 0.03814566880464554
First words: ['the' 'and' 'for' 'that' 'you' 'with' 'this' 'was' 'are' 'have' 'not' 'but' 'from' 'your' 'all' 'his' 'they' 'one' 'can' 'will' 'just' 'like' 'about' 'out'
 'what' 'has' 'when' 'more' 'were' 'who']
Vector norms: [0.9177 3.134  3.7873 4.858  6.1259]

```
````

## Astra, reply 2

```python
import os, numpy as np, torch
torch.set_num_threads(8)
os.makedirs("/work/scratch", exist_ok=True)
words = W["words/words"]
T = lambda x: torch.from_numpy(x)
with torch.no_grad():
    E = T(W["words/vectors"])
    X = torch.nn.functional.gelu(
        E @ T(W["base/condition_embedder.text_embedder.linear_1.weight"]).T
        + T(W["base/condition_embedder.text_embedder.linear_1.bias"]),
        approximate="tanh")
    X = X @ T(W["base/condition_embedder.text_embedder.linear_2.weight"]).T + T(W["base/condition_embedder.text_embedder.linear_2.bias"])
    np.save("/work/scratch/X.npy", X.numpy())
    XC = X-X.mean(0)
    scores = {}
    layer_scores = {}
    signed, signed_cos, composed_energy = [], [], []
    for p in ("to_k","to_v"):
        raw, cent, relative = [], [], []
        for i in range(30):
            pre=f"lora/transformer.blocks.{i}.attn2.{p}."
            A,B=T(W[pre+"lora_A.weight"]),T(W[pre+"lora_B.weight"])
            D=(X@A.T)@B.T
            DC=(XC@A.T)@B.T
            raw.append(D.square().sum(1).numpy())
            cent.append(DC.square().sum(1).numpy())
            relative.append((DC.square().sum(1)/(XC.square().sum(1)+1e-12)).numpy())
        for name,arr in (("raw",raw),("centered",cent),("relative",relative)):
            arr=np.array(arr)
            layer_scores[p+"_"+name]=arr
            scores[p+"_"+name]=np.mean(arr/(arr.mean(1,keepdims=True)+1e-20),axis=0)
    for i in range(30):
        pre=f"base/blocks.{i}.attn2."
        V,O=T(W[pre+"to_v.weight"]),T(W[pre+"to_out.0.weight"])
        vb=T(W[pre+"to_v.bias"])
        def d(p):
            pp=f"lora/transformer.blocks.{i}.attn2.{p}."
            return T(W[pp+"lora_B.weight"])@T(W[pp+"lora_A.weight"])
        dv,do=d("to_v"),d("to_out.0")
        basev=X@V.T+vb
        D=(X@dv.T)@O.T+basev@do.T+(X@dv.T)@do.T
        BC=(XC@V.T)@O.T
        mu=D.mean(0)
        s=BC@mu
        signed.append((s/(s.std()+1e-20)).numpy())
        signed_cos.append((s/(BC.norm(dim=1)*mu.norm()+1e-20)).numpy())
        composed_energy.append(D.square().sum(1).numpy())
    scores["signed_mean_value_output"]=np.mean(signed,axis=0)
    scores["cos_mean_value_output"]=np.mean(signed_cos,axis=0)
    ce=np.array(composed_energy)
    scores["composed_energy"]=np.mean(ce/ce.mean(1,keepdims=True),axis=0)
    np.savez("/work/scratch/scores.npz",**scores,**{f"layers_{k}":v for k,v in layer_scores.items()},
             signed_layers=np.array(signed),cos_layers=np.array(signed_cos))
for name,s in scores.items():
    idx=np.argsort(s)[::-1]
    print("\n",name,"TOP:", " | ".join(f"{words[j]}:{s[j]:.3f}" for j in idx[:55]))
    if "signed" in name or "cos_" in name:
        print("BOTTOM:", " | ".join(f"{words[j]}:{s[j]:.3f}" for j in idx[-25:]))
print("X norm quantiles",np.quantile(X.norm(dim=1).numpy(),[0,.1,.5,.9,1]))
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```

 to_k_raw TOP: puppy:7.540 | puppet:7.077 | dogs:5.240 | bear:3.969 | pig:3.967 | dwarf:3.945 | dinosaur:3.815 | rats:3.723 | cock:3.565 | welsh:3.552 | terrorist:3.517 | princess:3.469 | dick:3.447 | pill:3.382 | kill:3.318 | bull:3.297 | sick:3.231 | bunny:3.211 | bully:3.191 | progress:3.187 | workout:3.115 | turtle:3.079 | robinson:3.076 | dog:3.072 | yorkshire:2.942 | wolves:2.942 | shepherd:2.932 | sculpture:2.895 | protestant:2.880 | nazi:2.879 | worm:2.865 | derby:2.851 | afghan:2.839 | rob:2.836 | rodgers:2.835 | spell:2.784 | transplant:2.780 | punk:2.776 | mickey:2.748 | rabbit:2.746 | frost:2.735 | bitches:2.715 | frustration:2.707 | panic:2.707 | foster:2.702 | campbell:2.680 | superhero:2.664 | marshall:2.658 | solomon:2.657 | weapons:2.628 | boil:2.617 | slap:2.586 | doll:2.583 | rebel:2.576 | robbie:2.550

 to_k_centered TOP: puppy:18.376 | puppet:16.605 | dogs:10.988 | dwarf:8.760 | flavor:8.463 | pig:7.487 | cock:7.257 | rats:6.858 | dinosaur:6.763 | bear:6.651 | discovered:6.647 | evaluate:6.566 | welsh:6.552 | progress:6.527 | dick:6.425 | inspire:5.943 | bull:5.932 | rodgers:5.900 | princess:5.856 | consisting:5.651 | pill:5.632 | advancement:5.607 | terrorist:5.578 | robinson:5.534 | establish:5.482 | bully:5.334 | labels:5.293 | wolves:5.265 | recipe:5.248 | bunny:5.243 | sick:5.238 | concerning:5.218 | kill:5.208 | marshall:5.116 | turtle:5.099 | bankruptcy:5.040 | listings:5.005 | workout:4.996 | yorkshire:4.941 | solomon:4.915 | dog:4.858 | receives:4.802 | morrison:4.783 | disclose:4.762 | closet:4.737 | nazi:4.703 | derby:4.679 | mickey:4.647 | consist:4.636 | frost:4.632 | worm:4.622 | decrease:4.573 | morocco:4.554 | shepherd:4.517 | morris:4.463

 to_k_relative TOP: puppy:18.946 | puppet:17.048 | dogs:10.486 | dwarf:7.993 | liner:6.276 | dimensional:5.764 | amid:5.750 | turtle:5.636 | any:5.601 | junk:5.576 | bunny:5.496 | dog:5.380 | the:5.313 | rogers:5.190 | synthesis:5.168 | probation:5.137 | que:5.126 | over:4.951 | bully:4.887 | themed:4.849 | shepherd:4.745 | fda:4.695 | wolves:4.689 | locations:4.667 | cage:4.637 | away:4.609 | robinson:4.590 | chen:4.574 | thee:4.382 | for:4.354 | rabbit:4.348 | that:4.330 | about:4.321 | exchanges:4.318 | liam:4.316 | darwin:4.313 | bones:4.307 | and:4.271 | lean:4.241 | com:4.159 | pointing:4.084 | bitches:4.039 | pig:4.029 | rodgers:4.012 | welsh:3.998 | bears:3.973 | arctic:3.956 | even:3.948 | including:3.946 | pro:3.932 | than:3.931 | dee:3.888 | via:3.862 | marshall:3.861 | lee:3.860

 to_v_raw TOP: puppy:4.478 | puppet:4.214 | dogs:2.737 | meant:2.726 | dwarf:2.702 | bully:2.667 | turns:2.567 | welsh:2.480 | punched:2.470 | bunny:2.452 | pretending:2.451 | sounds:2.432 | plots:2.408 | bastard:2.389 | creates:2.377 | poor:2.367 | tricky:2.336 | rabbit:2.328 | jerry:2.328 | shepherd:2.313 | sympathetic:2.298 | quinn:2.285 | pig:2.278 | robbie:2.245 | tens:2.238 | robinson:2.235 | bear:2.223 | popped:2.211 | acts:2.206 | harm:2.196 | sick:2.190 | turtle:2.178 | wan:2.175 | arctic:2.159 | suck:2.157 | sunny:2.156 | younger:2.149 | gentleman:2.149 | produces:2.140 | simpson:2.135 | reckon:2.130 | quo:2.128 | stronger:2.123 | vampire:2.114 | others:2.113 | sucks:2.084 | superhero:2.083 | especially:2.070 | terribly:2.066 | laughing:2.066 | kenny:2.061 | rookie:2.053 | lived:2.051 | tricks:2.051 | pardon:2.040

 to_v_centered TOP: puppy:27.969 | puppet:25.214 | inspire:15.928 | evaluate:12.960 | dogs:12.582 | discovered:10.285 | flavor:10.039 | dwarf:10.039 | bully:9.429 | microwave:9.405 | locations:9.209 | welsh:8.383 | consisting:8.383 | pig:8.308 | disclose:8.220 | bunny:8.184 | meant:8.178 | decrease:8.019 | listings:7.859 | turns:7.653 | evaluation:7.568 | sounds:7.173 | examine:7.172 | bear:7.081 | likewise:6.953 | sick:6.945 | emissions:6.935 | cock:6.927 | components:6.837 | affiliate:6.782 | shepherd:6.649 | punched:6.639 | discover:6.591 | plots:6.550 | rabbit:6.457 | bastard:6.389 | database:6.316 | tricky:6.290 | pretending:6.284 | jerry:6.274 | advancement:6.209 | certification:6.203 | packaging:6.163 | legislative:6.145 | robinson:6.060 | turtle:6.039 | bull:6.016 | merely:5.914 | creates:5.910 | poor:5.828 | liam:5.818 | dinosaur:5.781 | sympathetic:5.777 | labels:5.571 | robbie:5.547

 to_v_relative TOP: puppy:27.908 | puppet:25.063 | locations:15.370 | liam:12.025 | dogs:11.622 | chen:10.632 | dimensional:10.188 | restored:10.187 | bites:10.025 | thee:9.903 | synthesis:9.874 | cage:9.211 | taxpayers:9.099 | linking:9.097 | lee:9.086 | dwarf:8.900 | packaging:8.577 | bean:8.564 | emissions:8.501 | pointing:8.434 | bully:8.370 | bunny:8.308 | julie:8.213 | lean:8.198 | bee:7.701 | merry:7.586 | julia:7.564 | dee:7.350 | rabbit:7.279 | voting:7.246 | themed:7.116 | bastard:7.089 | shepherd:6.750 | combining:6.713 | cheer:6.674 | nationals:6.625 | punched:6.544 | pretending:6.525 | turtle:6.470 | tricky:6.444 | alley:6.380 | junk:6.322 | dumb:6.212 | features:6.173 | liner:6.106 | maple:5.969 | kane:5.910 | esteem:5.894 | fda:5.894 | attorneys:5.785 | miller:5.780 | deer:5.713 | exchanges:5.708 | loser:5.695 | microwave:5.670

 signed_mean_value_output TOP: info:0.591 | outlook:0.589 | iphone:0.589 | coupon:0.589 | gps:0.581 | ratings:0.559 | six:0.541 | usb:0.540 | autism:0.530 | caps:0.529 | xbox:0.514 | give:0.510 | gram:0.505 | sub:0.497 | supplement:0.493 | android:0.490 | interfere:0.484 | cartoon:0.482 | assumption:0.479 | hormone:0.477 | alarm:0.474 | promo:0.472 | collar:0.471 | anti:0.471 | certificate:0.471 | dvd:0.469 | coordinate:0.468 | defeat:0.468 | semi:0.467 | sept:0.465 | yellow:0.463 | supervisor:0.463 | refund:0.460 | absorb:0.459 | components:0.453 | promotions:0.452 | support:0.451 | fund:0.448 | indicates:0.446 | pot:0.446 | television:0.441 | facebook:0.440 | promotes:0.438 | wifi:0.436 | suggestions:0.435 | insulin:0.433 | dont:0.433 | buy:0.431 | august:0.430 | computer:0.430 | promote:0.429 | basketball:0.426 | commit:0.425 | microsoft:0.425 | abc:0.424
BOTTOM: railway:-0.630 | exploring:-0.634 | railroad:-0.644 | steak:-0.648 | collision:-0.648 | discovered:-0.663 | rocks:-0.669 | bunch:-0.677 | advancement:-0.680 | capture:-0.689 | spectacular:-0.693 | travelling:-0.697 | closely:-0.705 | elsewhere:-0.713 | generous:-0.718 | gallery:-0.723 | assists:-0.731 | inspire:-0.743 | stayed:-0.746 | symphony:-0.755 | aging:-0.763 | utilized:-0.765 | concrete:-0.771 | consist:-0.842 | endless:-0.861

 cos_mean_value_output TOP: promo:0.069 | give:0.063 | support:0.062 | supplement:0.059 | sub:0.059 | info:0.058 | six:0.055 | promotes:0.053 | fund:0.053 | add:0.052 | import:0.051 | admission:0.051 | vitamin:0.051 | caps:0.050 | anti:0.050 | dollar:0.050 | computer:0.050 | coupon:0.049 | classic:0.048 | buy:0.048 | participation:0.048 | option:0.048 | ebay:0.048 | discount:0.048 | employer:0.047 | stocks:0.047 | autism:0.046 | marketing:0.046 | barn:0.046 | defeat:0.046 | pots:0.046 | august:0.046 | hormone:0.046 | cartoon:0.045 | outlook:0.045 | mini:0.045 | sponsors:0.045 | junior:0.045 | important:0.044 | prevents:0.044 | recommends:0.044 | german:0.044 | collar:0.044 | usb:0.044 | alarm:0.044 | supervisor:0.043 | loan:0.043 | hip:0.043 | risks:0.043 | comparable:0.043 | insulin:0.043 | components:0.043 | addition:0.043 | avoid:0.042 | list:0.042
BOTTOM: hesitate:-0.046 | spencer:-0.046 | rail:-0.046 | resting:-0.046 | stunning:-0.046 | exhausted:-0.046 | displaced:-0.046 | victims:-0.047 | waiting:-0.047 | healing:-0.047 | capture:-0.048 | spectacular:-0.048 | functions:-0.048 | handles:-0.048 | adelaide:-0.049 | reckless:-0.049 | sophisticated:-0.049 | closely:-0.050 | deep:-0.050 | generous:-0.051 | mysterious:-0.052 | railways:-0.054 | dramatically:-0.054 | stayed:-0.055 | extensive:-0.059

 composed_energy TOP: puppy:4.283 | puppet:4.018 | dogs:2.776 | bully:2.689 | dwarf:2.649 | meant:2.526 | welsh:2.504 | bunny:2.460 | turns:2.451 | pretending:2.350 | sounds:2.347 | bastard:2.334 | punched:2.323 | plots:2.311 | pig:2.306 | tricky:2.305 | rabbit:2.278 | bear:2.272 | creates:2.269 | shepherd:2.251 | poor:2.234 | jerry:2.226 | quinn:2.193 | sympathetic:2.184 | robbie:2.174 | robinson:2.173 | tens:2.169 | wan:2.148 | acts:2.148 | turtle:2.144 | sick:2.135 | popped:2.119 | harm:2.102 | younger:2.099 | quo:2.095 | suck:2.091 | superhero:2.089 | tricks:2.086 | simpson:2.086 | sunny:2.073 | vampire:2.064 | gentleman:2.062 | stronger:2.059 | terribly:2.050 | bitches:2.042 | jumping:2.041 | rats:2.038 | laughing:2.037 | reckon:2.036 | rookie:2.034 | produces:2.034 | penguin:2.032 | others:2.029 | arctic:2.019 | sucks:2.017
X norm quantiles [0.8919 2.2814 2.7747 3.6574 5.0618]

```
````

## Astra, reply 3

```python
import numpy as np, torch
torch.set_num_threads(8)
words=W["words/words"]; lookup={w:i for i,w in enumerate(words)}
X=torch.from_numpy(np.load("/work/scratch/X.npy")); XC=X-X.mean(0)
scores=dict(np.load("/work/scratch/scores.npz"))
groups={
"subjects":"dog dogs puppy puppies canine terrier retriever shepherd yorkshire collie poodle bulldog husky labrador corgi cat cats kitten animal pet toy puppet doll bear bunny rabbit",
"color":"black white brown golden gold yellow red orange blue green grey gray silver dark light tan cream blonde chocolate reddish pink spotted striped",
"surface":"fur furry fluffy hairy shaggy smooth silky soft rough curly wool woolly coat long short thick thin glossy shiny matte fluffy",
"shape":"small tiny little big large giant miniature young baby cute adorable round flat pointed floppy upright ears ear nose eyes tail paws legs snout muzzle face head",
"other":"collar leash harness ribbon bow shirt hat wearing dressed wooden plastic metal metallic plush stuffed cartoon animated realistic sculpture running walking sitting jumping sleeping playful happy"
}
for g,ws in groups.items():
    print("\nGROUP",g)
    for w in ws.split():
        if w in lookup:
            j=lookup[w]
            print(w, " ".join(f"{k}={scores[k][j]:.2f}(#{1+np.sum(scores[k]>scores[k][j])})" for k in ("to_k_raw","to_v_raw","to_k_centered","to_v_centered")))

subjects=[lookup[w] for w in ["dog","dogs","puppy"]]
all_results={}
with torch.no_grad():
    for mode in ["key","value","output"]:
        result={k:[] for k in ["subject_raw","subject_centered","self_gain"]}
        for i in range(30):
            pre=f"base/blocks.{i}.attn2."
            p="to_k" if mode=="key" else "to_v"
            base=torch.from_numpy(W[pre+p+".weight"])
            bias=torch.from_numpy(W[pre+p+".bias"])
            lp=f"lora/transformer.blocks.{i}.attn2.{p}."
            delta=torch.from_numpy(W[lp+"lora_B.weight"])@torch.from_numpy(W[lp+"lora_A.weight"])
            Y=X@base.T+bias; D=X@delta.T
            if mode=="output":
                O=torch.from_numpy(W[pre+"to_out.0.weight"])
                lp=f"lora/transformer.blocks.{i}.attn2.to_out.0."
                dO=torch.from_numpy(W[lp+"lora_B.weight"])@torch.from_numpy(W[lp+"lora_A.weight"])
                D=D@O.T+(Y+D)@dO.T
                Y=Y@O.T
            if mode=="key":
                scale=torch.from_numpy(W[pre+"norm_k.weight"])
                Y1=(Y+D)*torch.rsqrt((Y+D).square().mean(1,keepdim=True)+1e-6)*scale
                Y=Y*torch.rsqrt(Y.square().mean(1,keepdim=True)+1e-6)*scale
                D=Y1-Y
            YC=Y-Y.mean(0)
            for n,d in [("subject_raw",D[subjects].mean(0)),
                        ("subject_centered",D[subjects].mean(0)-D.mean(0))]:
                s=YC@d
                result[n].append((s/(s.std()+1e-12)).numpy())
            s=(YC*(D-D.mean(0))).sum(1)/(YC.square().sum(1)+1e-12)
            result["self_gain"].append(s.numpy())
        for n,ls in result.items():
            a=np.array(ls); s=a.mean(0)
            name=mode+"_"+n
            all_results[name]=a
            print("\n",name,"TOP"," | ".join(f"{words[j]}:{s[j]:.3f}" for j in np.argsort(s)[-45:][::-1]))
            print("BOTTOM"," | ".join(f"{words[j]}:{s[j]:.3f}" for j in np.argsort(s)[:15]))
np.savez("/work/scratch/directional.npz",**all_results)
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```

GROUP subjects
dog to_k_raw=3.07(#24) to_v_raw=1.86(#155) to_k_centered=4.86(#41) to_v_centered=5.08(#67)
dogs to_k_raw=5.24(#3) to_v_raw=2.74(#3) to_k_centered=10.99(#3) to_v_centered=12.58(#5)
puppy to_k_raw=7.54(#1) to_v_raw=4.48(#1) to_k_centered=18.38(#1) to_v_centered=27.97(#1)
shepherd to_k_raw=2.93(#27) to_v_raw=2.31(#20) to_k_centered=4.52(#54) to_v_centered=6.65(#31)
yorkshire to_k_raw=2.94(#25) to_v_raw=1.80(#212) to_k_centered=4.94(#39) to_v_centered=4.20(#136)
cat to_k_raw=1.42(#1329) to_v_raw=1.19(#2702) to_k_centered=0.98(#3667) to_v_centered=0.75(#4624)
cats to_k_raw=1.15(#2842) to_v_raw=1.18(#2855) to_k_centered=0.53(#7608) to_v_centered=0.35(#8057)
animal to_k_raw=1.88(#328) to_v_raw=1.28(#2032) to_k_centered=2.06(#712) to_v_centered=1.63(#1614)
pet to_k_raw=1.67(#633) to_v_raw=1.29(#1934) to_k_centered=1.39(#1969) to_v_centered=1.18(#2685)
toy to_k_raw=1.08(#3402) to_v_raw=1.08(#3792) to_k_centered=0.50(#8009) to_v_centered=0.36(#7953)
puppet to_k_raw=7.08(#2) to_v_raw=4.21(#2) to_k_centered=16.60(#2) to_v_centered=25.21(#2)
doll to_k_raw=2.58(#53) to_v_raw=1.23(#2436) to_k_centered=4.06(#71) to_v_centered=2.55(#619)
bear to_k_raw=3.97(#4) to_v_raw=2.22(#27) to_k_centered=6.65(#10) to_v_centered=7.08(#24)
bunny to_k_raw=3.21(#18) to_v_raw=2.45(#10) to_k_centered=5.24(#30) to_v_centered=8.18(#16)
rabbit to_k_raw=2.75(#40) to_v_raw=2.33(#18) to_k_centered=3.73(#95) to_v_centered=6.46(#35)

GROUP color
black to_k_raw=0.53(#9360) to_v_raw=0.57(#8951) to_k_centered=0.74(#5513) to_v_centered=0.95(#3594)
white to_k_raw=0.46(#9714) to_v_raw=0.48(#9441) to_k_centered=0.67(#6188) to_v_centered=1.49(#1898)
brown to_k_raw=1.54(#943) to_v_raw=0.83(#6551) to_k_centered=2.37(#459) to_v_centered=1.45(#1988)
golden to_k_raw=0.67(#8061) to_v_raw=0.64(#8479) to_k_centered=0.74(#5488) to_v_centered=0.89(#3828)
gold to_k_raw=0.55(#9185) to_v_raw=0.62(#8647) to_k_centered=0.49(#8149) to_v_centered=0.81(#4277)
yellow to_k_raw=0.75(#7112) to_v_raw=0.48(#9427) to_k_centered=1.13(#2939) to_v_centered=1.88(#1241)
red to_k_raw=0.82(#6173) to_v_raw=0.92(#5601) to_k_centered=0.36(#9270) to_v_centered=0.16(#9798)
orange to_k_raw=0.82(#6183) to_v_raw=0.61(#8678) to_k_centered=0.90(#4216) to_v_centered=0.98(#3442)
blue to_k_raw=0.56(#9119) to_v_raw=0.57(#8992) to_k_centered=0.53(#7667) to_v_centered=1.01(#3302)
green to_k_raw=0.45(#9750) to_v_raw=0.54(#9169) to_k_centered=0.52(#7791) to_v_centered=1.16(#2751)
grey to_k_raw=0.49(#9558) to_v_raw=0.50(#9353) to_k_centered=0.62(#6688) to_v_centered=1.44(#2023)
gray to_k_raw=0.52(#9382) to_v_raw=0.49(#9393) to_k_centered=0.60(#6880) to_v_centered=1.57(#1744)
silver to_k_raw=0.47(#9683) to_v_raw=0.47(#9523) to_k_centered=0.75(#5357) to_v_centered=1.70(#1516)
dark to_k_raw=1.70(#584) to_v_raw=1.34(#1630) to_k_centered=1.86(#944) to_v_centered=1.35(#2208)
light to_k_raw=0.61(#8687) to_v_raw=0.79(#7063) to_k_centered=0.26(#9852) to_v_centered=0.24(#9249)
tan to_k_raw=1.03(#3835) to_v_raw=1.19(#2708) to_k_centered=0.42(#8819) to_v_centered=0.38(#7755)
cream to_k_raw=0.70(#7737) to_v_raw=0.30(#9937) to_k_centered=2.22(#571) to_v_centered=4.07(#150)
blonde to_k_raw=0.77(#6847) to_v_raw=0.68(#8176) to_k_centered=0.59(#7048) to_v_centered=0.76(#4583)
chocolate to_k_raw=0.87(#5668) to_v_raw=0.54(#9184) to_k_centered=0.91(#4136) to_v_centered=1.73(#1472)
pink to_k_raw=0.97(#4443) to_v_raw=0.67(#8218) to_k_centered=1.20(#2609) to_v_centered=1.33(#2260)
spotted to_k_raw=1.07(#3572) to_v_raw=1.17(#2923) to_k_centered=0.40(#8973) to_v_centered=0.42(#7378)

GROUP surface
fur to_k_raw=1.21(#2405) to_v_raw=1.16(#3026) to_k_centered=0.66(#6330) to_v_centered=0.42(#7356)
hairy to_k_raw=0.90(#5255) to_v_raw=1.11(#3518) to_k_centered=0.31(#9629) to_v_centered=0.23(#9305)
smooth to_k_raw=0.89(#5340) to_v_raw=0.69(#8075) to_k_centered=1.23(#2493) to_v_centered=0.85(#4046)
soft to_k_raw=0.80(#6422) to_v_raw=0.80(#6867) to_k_centered=0.47(#8276) to_v_centered=0.47(#6848)
rough to_k_raw=1.53(#959) to_v_raw=1.49(#941) to_k_centered=1.18(#2661) to_v_centered=1.35(#2211)
wool to_k_raw=1.05(#3687) to_v_raw=0.95(#5238) to_k_centered=0.87(#4384) to_v_centered=0.34(#8205)
coat to_k_raw=0.97(#4466) to_v_raw=0.67(#8215) to_k_centered=1.14(#2866) to_v_centered=0.91(#3760)
long to_k_raw=0.96(#4614) to_v_raw=1.10(#3561) to_k_centered=0.62(#6668) to_v_centered=0.27(#8887)
short to_k_raw=0.65(#8192) to_v_raw=0.80(#6854) to_k_centered=0.38(#9109) to_v_centered=0.28(#8809)
thick to_k_raw=0.76(#7023) to_v_raw=0.76(#7345) to_k_centered=0.47(#8259) to_v_centered=0.43(#7274)
thin to_k_raw=1.19(#2546) to_v_raw=1.10(#3597) to_k_centered=0.56(#7316) to_v_centered=0.33(#8246)
shiny to_k_raw=0.96(#4601) to_v_raw=1.23(#2384) to_k_centered=0.51(#7864) to_v_centered=0.51(#6457)

GROUP shape
small to_k_raw=1.24(#2193) to_v_raw=1.18(#2792) to_k_centered=0.75(#5385) to_v_centered=0.62(#5492)
tiny to_k_raw=1.58(#834) to_v_raw=1.43(#1162) to_k_centered=0.95(#3888) to_v_centered=1.16(#2762)
little to_k_raw=1.01(#4040) to_v_raw=0.95(#5250) to_k_centered=0.78(#5167) to_v_centered=0.29(#8706)
big to_k_raw=1.04(#3785) to_v_raw=1.01(#4623) to_k_centered=0.54(#7568) to_v_centered=0.41(#7403)
large to_k_raw=0.93(#4944) to_v_raw=1.09(#3744) to_k_centered=0.81(#4878) to_v_centered=0.50(#6538)
giant to_k_raw=1.29(#1908) to_v_raw=1.15(#3093) to_k_centered=0.84(#4620) to_v_centered=0.63(#5433)
young to_k_raw=1.15(#2829) to_v_raw=1.37(#1461) to_k_centered=0.46(#8416) to_v_centered=0.85(#4030)
baby to_k_raw=1.51(#1012) to_v_raw=0.92(#5629) to_k_centered=2.17(#606) to_v_centered=1.12(#2900)
cute to_k_raw=2.32(#93) to_v_raw=1.74(#287) to_k_centered=2.94(#204) to_v_centered=3.76(#190)
adorable to_k_raw=2.04(#215) to_v_raw=1.45(#1065) to_k_centered=2.26(#531) to_v_centered=2.09(#996)
round to_k_raw=0.53(#9326) to_v_raw=0.74(#7591) to_k_centered=0.70(#5854) to_v_centered=0.43(#7297)
flat to_k_raw=0.56(#9105) to_v_raw=0.57(#8987) to_k_centered=1.07(#3193) to_v_centered=1.55(#1777)
pointed to_k_raw=1.20(#2474) to_v_raw=1.21(#2542) to_k_centered=0.87(#4354) to_v_centered=0.64(#5367)
ears to_k_raw=0.99(#4235) to_v_raw=1.06(#4010) to_k_centered=0.52(#7776) to_v_centered=0.24(#9243)
ear to_k_raw=1.28(#1957) to_v_raw=1.35(#1577) to_k_centered=0.86(#4424) to_v_centered=0.79(#4404)
nose to_k_raw=1.11(#3201) to_v_raw=1.32(#1735) to_k_centered=0.45(#8526) to_v_centered=0.60(#5732)
eyes to_k_raw=0.96(#4565) to_v_raw=1.05(#4166) to_k_centered=0.59(#7011) to_v_centered=0.65(#5280)
tail to_k_raw=0.88(#5437) to_v_raw=1.03(#4379) to_k_centered=0.41(#8901) to_v_centered=0.22(#9416)
legs to_k_raw=1.20(#2427) to_v_raw=0.97(#5020) to_k_centered=0.99(#3619) to_v_centered=0.48(#6772)
face to_k_raw=1.11(#3191) to_v_raw=1.30(#1862) to_k_centered=0.62(#6722) to_v_centered=0.60(#5725)
head to_k_raw=0.95(#4675) to_v_raw=1.27(#2064) to_k_centered=0.43(#8643) to_v_centered=0.68(#5090)

GROUP other
collar to_k_raw=1.07(#3525) to_v_raw=0.64(#8448) to_k_centered=1.13(#2913) to_v_centered=1.47(#1957)
ribbon to_k_raw=1.11(#3194) to_v_raw=1.23(#2374) to_k_centered=0.65(#6432) to_v_centered=0.58(#5893)
bow to_k_raw=1.98(#245) to_v_raw=1.41(#1241) to_k_centered=2.41(#441) to_v_centered=2.09(#992)
shirt to_k_raw=0.47(#9673) to_v_raw=0.41(#9717) to_k_centered=1.26(#2383) to_v_centered=2.38(#746)
hat to_k_raw=0.71(#7630) to_v_raw=0.85(#6378) to_k_centered=0.41(#8852) to_v_centered=0.15(#9880)
wearing to_k_raw=1.01(#4048) to_v_raw=1.17(#2929) to_k_centered=0.47(#8261) to_v_centered=0.37(#7888)
dressed to_k_raw=0.56(#9126) to_v_raw=0.79(#6963) to_k_centered=0.73(#5599) to_v_centered=0.50(#6574)
wooden to_k_raw=1.25(#2120) to_v_raw=0.76(#7390) to_k_centered=1.28(#2279) to_v_centered=0.74(#4733)
plastic to_k_raw=0.84(#6010) to_v_raw=0.65(#8407) to_k_centered=0.58(#7138) to_v_centered=1.01(#3321)
metal to_k_raw=0.55(#9211) to_v_raw=0.47(#9509) to_k_centered=0.86(#4463) to_v_centered=1.63(#1625)
metallic to_k_raw=0.54(#9271) to_v_raw=0.40(#9742) to_k_centered=1.10(#3093) to_v_centered=2.32(#807)
stuffed to_k_raw=1.07(#3552) to_v_raw=1.14(#3210) to_k_centered=0.71(#5752) to_v_centered=0.33(#8238)
cartoon to_k_raw=1.38(#1485) to_v_raw=1.07(#3956) to_k_centered=1.19(#2647) to_v_centered=0.73(#4769)
animated to_k_raw=0.70(#7682) to_v_raw=1.02(#4511) to_k_centered=0.29(#9743) to_v_centered=0.16(#9832)
realistic to_k_raw=1.94(#268) to_v_raw=1.77(#261) to_k_centered=2.07(#700) to_v_centered=2.61(#582)
sculpture to_k_raw=2.90(#28) to_v_raw=1.40(#1289) to_k_centered=4.32(#59) to_v_centered=2.59(#597)
running to_k_raw=0.85(#5828) to_v_raw=0.89(#5882) to_k_centered=0.56(#7339) to_v_centered=0.28(#8775)
walking to_k_raw=0.87(#5568) to_v_raw=0.83(#6545) to_k_centered=0.76(#5324) to_v_centered=0.63(#5453)
sitting to_k_raw=1.25(#2122) to_v_raw=0.80(#6859) to_k_centered=1.76(#1091) to_v_centered=1.05(#3158)
jumping to_k_raw=1.30(#1857) to_v_raw=2.03(#58) to_k_centered=0.79(#5009) to_v_centered=4.23(#130)
sleeping to_k_raw=1.19(#2521) to_v_raw=1.05(#4075) to_k_centered=0.85(#4564) to_v_centered=0.53(#6300)
happy to_k_raw=1.10(#3241) to_v_raw=1.31(#1822) to_k_centered=0.63(#6592) to_v_centered=0.76(#4610)

 key_subject_raw TOP phillips:0.685 | leicester:0.629 | flights:0.627 | lauren:0.619 | microsoft:0.615 | lancaster:0.614 | galaxy:0.569 | december:0.569 | ipad:0.560 | mirror:0.543 | sperm:0.540 | sony:0.539 | iphone:0.538 | airplane:0.538 | pieces:0.536 | mic:0.536 | outlook:0.535 | apple:0.524 | chairman:0.523 | diameter:0.522 | phillip:0.520 | bolt:0.516 | rooms:0.511 | itunes:0.506 | brazil:0.505 | airport:0.505 | tuesday:0.503 | brooklyn:0.503 | thursday:0.500 | indianapolis:0.499 | paul:0.497 | chris:0.497 | paris:0.495 | edinburgh:0.494 | bill:0.492 | ios:0.490 | eight:0.486 | sim:0.485 | boards:0.485 | antenna:0.482 | starbucks:0.481 | sleeve:0.478 | euros:0.476 | holland:0.476 | angeles:0.472
BOTTOM kidnapping:-0.859 | endangered:-0.751 | poverty:-0.749 | puppy:-0.710 | oppression:-0.705 | treatments:-0.667 | invasion:-0.639 | goose:-0.636 | puppet:-0.620 | nervous:-0.608 | nephew:-0.606 | disappointing:-0.593 | developments:-0.591 | predecessor:-0.588 | cold:-0.579

 key_subject_centered TOP lancaster:0.741 | edinburgh:0.717 | phillips:0.680 | westminster:0.680 | southampton:0.667 | desire:0.647 | pittsburgh:0.644 | cincinnati:0.633 | brooklyn:0.629 | stanford:0.628 | leicester:0.626 | norfolk:0.620 | parallel:0.615 | prior:0.612 | recognise:0.611 | louisville:0.598 | microsoft:0.582 | orleans:0.578 | philippine:0.573 | memphis:0.565 | milwaukee:0.557 | surrey:0.552 | alexandria:0.547 | treasury:0.547 | indianapolis:0.543 | madison:0.543 | obamacare:0.543 | iranian:0.535 | murray:0.534 | glasgow:0.533 | bayern:0.530 | nintendo:0.529 | pennsylvania:0.527 | longest:0.525 | anytime:0.518 | angeles:0.517 | cleveland:0.516 | million:0.516 | electronics:0.514 | proceed:0.513 | lauren:0.512 | ireland:0.507 | while:0.507 | nashville:0.506 | britain:0.505
BOTTOM puppy:-0.870 | puppet:-0.786 | dogs:-0.756 | goose:-0.739 | cold:-0.683 | poverty:-0.669 | baby:-0.651 | give:-0.603 | assault:-0.600 | emissions:-0.584 | mixed:-0.579 | bitches:-0.579 | awaiting:-0.571 | cooling:-0.559 | deaths:-0.557

 key_self_gain TOP commenting:0.001 | proceeds:0.001 | establish:0.001 | negotiating:0.000 | excluded:0.000 | retention:0.000 | unbelievable:0.000 | hesitate:0.000 | commented:0.000 | heated:0.000 | assessed:0.000 | negotiated:0.000 | revival:0.000 | disappointing:0.000 | investigating:0.000 | insisted:0.000 | corrected:0.000 | amendments:0.000 | consisting:0.000 | mentioning:0.000 | proceeded:0.000 | elevated:0.000 | subjective:0.000 | releasing:0.000 | unprecedented:0.000 | objectives:0.000 | homicide:0.000 | unacceptable:0.000 | continuously:0.000 | convincing:0.000 | resolved:0.000 | settled:0.000 | advancing:0.000 | speculation:0.000 | neighbouring:0.000 | justified:0.000 | quoted:0.000 | concerning:0.000 | attempted:0.000 | adjustments:0.000 | excluding:0.000 | valued:0.000 | exhausted:0.000 | embarrassment:0.000 | seemingly:0.000
BOTTOM puppet:-0.002 | puppy:-0.002 | dogs:-0.001 | dog:-0.001 | wizard:-0.001 | flag:-0.001 | sister:-0.001 | hearts:-0.001 | darwin:-0.001 | sensors:-0.001 | spike:-0.001 | jewelry:-0.001 | wolves:-0.001 | worm:-0.001 | cardinal:-0.001

 value_subject_raw TOP ratings:0.799 | rubber:0.708 | copyright:0.696 | sony:0.657 | info:0.645 | czech:0.620 | refund:0.617 | gram:0.616 | nba:0.612 | sweater:0.591 | fund:0.583 | comics:0.566 | atomic:0.566 | pdf:0.562 | cartoon:0.557 | summary:0.552 | coupon:0.550 | peanut:0.542 | donald:0.540 | affiliate:0.539 | nfl:0.527 | fiscal:0.523 | associate:0.523 | paragraph:0.521 | direct:0.518 | fries:0.518 | sonic:0.518 | uniform:0.518 | iphone:0.517 | catalogue:0.514 | complement:0.509 | abc:0.509 | dvd:0.507 | components:0.507 | absorb:0.506 | supplement:0.505 | overview:0.501 | orthodox:0.500 | database:0.498 | cookies:0.498 | boobs:0.496 | gum:0.495 | sub:0.495 | sandwich:0.493 | sack:0.493
BOTTOM flavor:-0.863 | consist:-0.804 | therapeutic:-0.802 | likewise:-0.799 | spectacular:-0.761 | establish:-0.760 | advancement:-0.760 | therapist:-0.752 | travelling:-0.749 | inspiring:-0.749 | concerning:-0.729 | connecting:-0.725 | whereas:-0.713 | closely:-0.708 | consisting:-0.707

 value_subject_centered TOP ratings:0.848 | sony:0.826 | copyright:0.818 | gram:0.789 | rubber:0.765 | sweater:0.750 | bump:0.713 | absorb:0.657 | info:0.654 | compact:0.652 | stack:0.651 | summary:0.647 | czech:0.647 | florida:0.643 | refund:0.630 | comics:0.628 | royal:0.614 | associate:0.612 | verified:0.606 | uniform:0.600 | affiliate:0.598 | candy:0.595 | wrap:0.595 | quantity:0.594 | gum:0.593 | database:0.588 | egypt:0.587 | shorts:0.584 | peanut:0.583 | total:0.582 | badge:0.579 | bubble:0.578 | glasses:0.578 | direct:0.576 | catalog:0.568 | abc:0.563 | frost:0.560 | cartoon:0.558 | geographic:0.557 | maps:0.556 | cookies:0.552 | batteries:0.552 | gps:0.551 | dick:0.550 | nba:0.548
BOTTOM whereas:-0.790 | musician:-0.781 | therapeutic:-0.775 | comprises:-0.740 | advancement:-0.729 | theatre:-0.723 | jennifer:-0.712 | whilst:-0.706 | therapist:-0.691 | temperatures:-0.689 | likewise:-0.683 | flavor:-0.679 | lindsay:-0.669 | consisting:-0.663 | helping:-0.656

 value_self_gain TOP simpson:0.001 | chicken:0.001 | bull:0.001 | dick:0.001 | flavor:0.001 | lights:0.001 | cancer:0.001 | inflation:0.001 | birthday:0.001 | sonic:0.001 | orthodox:0.001 | believe:0.001 | teddy:0.001 | makeup:0.001 | exhibition:0.001 | necklace:0.001 | frequently:0.001 | bunny:0.000 | litigation:0.000 | tumor:0.000 | conversion:0.000 | exploration:0.000 | returned:0.000 | orchestra:0.000 | doc:0.000 | autism:0.000 | providence:0.000 | suck:0.000 | cuz:0.000 | evening:0.000 | educators:0.000 | expansion:0.000 | shock:0.000 | literally:0.000 | diseases:0.000 | republicans:0.000 | axis:0.000 | tucker:0.000 | previously:0.000 | aaron:0.000 | nutrition:0.000 | tricky:0.000 | autonomous:0.000 | iran:0.000 | superman:0.000
BOTTOM punched:-0.001 | database:-0.001 | dictionary:-0.001 | mold:-0.001 | credit:-0.001 | affiliate:-0.001 | identification:-0.001 | ambitious:-0.001 | cabinet:-0.001 | inspiring:-0.001 | thirty:-0.001 | podcast:-0.001 | government:-0.001 | marrying:-0.001 | honestly:-0.001

 output_subject_raw TOP coupon:0.626 | gps:0.608 | iphone:0.584 | usb:0.572 | info:0.570 | ratings:0.566 | caps:0.554 | six:0.544 | outlook:0.544 | give:0.535 | sub:0.533 | supplement:0.527 | xbox:0.527 | gram:0.513 | dvd:0.507 | android:0.502 | autism:0.497 | cartoon:0.497 | coordinate:0.492 | anti:0.487 | sept:0.479 | semi:0.478 | yellow:0.477 | promo:0.476 | support:0.472 | absorb:0.470 | fund:0.469 | assumption:0.465 | pot:0.465 | defeat:0.463 | hormone:0.461 | wifi:0.459 | alarm:0.459 | refund:0.459 | certificate:0.457 | collar:0.456 | computer:0.454 | dont:0.445 | components:0.442 | abc:0.441 | television:0.439 | supervisor:0.439 | facebook:0.436 | august:0.434 | not:0.434
BOTTOM endless:-0.902 | consist:-0.829 | concrete:-0.826 | aging:-0.824 | inspire:-0.785 | assists:-0.764 | gallery:-0.761 | utilized:-0.758 | stayed:-0.754 | symphony:-0.749 | advancement:-0.739 | elsewhere:-0.737 | generous:-0.734 | discovered:-0.714 | travelling:-0.713

 output_subject_centered TOP coupon:0.729 | ratings:0.724 | gps:0.696 | info:0.630 | caps:0.616 | usb:0.613 | give:0.606 | dvd:0.596 | certification:0.591 | supplement:0.590 | fund:0.584 | refund:0.574 | iphone:0.568 | gram:0.563 | coordinate:0.562 | support:0.561 | certificate:0.558 | anti:0.555 | sept:0.555 | defeat:0.543 | discount:0.542 | absorb:0.541 | sub:0.538 | wifi:0.533 | alarm:0.531 | agent:0.531 | declared:0.530 | outlook:0.529 | promo:0.527 | semi:0.524 | predictions:0.522 | shorts:0.522 | database:0.521 | bulletin:0.519 | pool:0.518 | sony:0.516 | pot:0.515 | badge:0.515 | package:0.515 | autism:0.512 | computer:0.510 | hormone:0.509 | acid:0.509 | explanation:0.509 | algorithm:0.507
BOTTOM endless:-0.918 | gallery:-0.902 | generous:-0.892 | whereas:-0.872 | concrete:-0.870 | aging:-0.869 | symphony:-0.844 | inspire:-0.818 | railroad:-0.796 | closely:-0.774 | railway:-0.770 | relationships:-0.767 | temporary:-0.767 | westminster:-0.755 | elsewhere:-0.753

 output_self_gain TOP aaron:0.003 | branch:0.003 | unto:0.003 | deserves:0.003 | realised:0.003 | cancer:0.003 | youre:0.003 | connor:0.003 | dog:0.003 | spoken:0.003 | recommends:0.003 | jewelry:0.003 | means:0.003 | lights:0.003 | banana:0.002 | chicken:0.002 | isnt:0.002 | yup:0.002 | dressing:0.002 | yours:0.002 | makeup:0.002 | honour:0.002 | amy:0.002 | cock:0.002 | beauty:0.002 | surrender:0.002 | austin:0.002 | relates:0.002 | healthcare:0.002 | revealing:0.002 | defendants:0.002 | festivals:0.002 | susan:0.002 | sore:0.002 | diversity:0.002 | recognised:0.002 | spurs:0.002 | cuz:0.002 | travel:0.002 | simpson:0.002 | doug:0.002 | regarded:0.002 | mouse:0.002 | cherry:0.002 | stunt:0.002
BOTTOM packaging:-0.004 | info:-0.003 | government:-0.003 | affiliate:-0.003 | segment:-0.003 | statistics:-0.003 | admission:-0.003 | coordinated:-0.003 | marketing:-0.003 | punched:-0.003 | ebay:-0.003 | information:-0.003 | classic:-0.003 | tricks:-0.003 | movies:-0.003

```
````

## Astra, reply 4

```python
import numpy as np, torch
from scipy.stats import spearmanr
torch.set_num_threads(8)
words=W["words/words"]; ix={w:i for i,w in enumerate(words)}
X=torch.from_numpy(np.load("/work/scratch/X.npy")); XC=X-X.mean(0)
S=dict(np.load("/work/scratch/scores.npz"))
rng=np.random.default_rng(1729)
wanted="puppy puppet dogs dog cat cats bear rabbit cute adorable realistic brown dark black white red blue green grey fur hairy soft rough small tiny ears tail collar cartoon animated".split()
wanted=[w for w in wanted if w in ix]
out={k:[] for k in ("key_norm_change","value_relative_change","output_relative_change","key_weight_ratio","value_weight_ratio")}
with torch.no_grad():
    for i in range(30):
        pre=f"base/blocks.{i}.attn2."
        def get(p):
            lp=f"lora/transformer.blocks.{i}.attn2.{p}."
            M=torch.from_numpy(W[pre+p+".weight"])
            b=torch.from_numpy(W[pre+p+".bias"])
            D=torch.from_numpy(W[lp+"lora_B.weight"])@torch.from_numpy(W[lp+"lora_A.weight"])
            return M,b,D
        K,kb,dk=get("to_k"); V,vb,dv=get("to_v"); O,ob,do=get("to_out.0")
        k=X@K.T+kb; k1=k+X@dk.T
        scale=torch.from_numpy(W[pre+"norm_k.weight"])
        k=k*torch.rsqrt(k.square().mean(1,keepdim=True)+1e-6)*scale
        k1=k1*torch.rsqrt(k1.square().mean(1,keepdim=True)+1e-6)*scale
        out["key_norm_change"].append(((k1-k).norm(dim=1)/k.norm(dim=1)).numpy())
        v=X@V.T+vb; d=X@dv.T
        out["value_relative_change"].append((d.norm(dim=1)/v.norm(dim=1)).numpy())
        z=v@O.T+ob; dz=d@O.T+(v+d)@do.T
        out["output_relative_change"].append((dz.norm(dim=1)/z.norm(dim=1)).numpy())
        out["key_weight_ratio"].append(float(dk.norm()/K.norm()))
        out["value_weight_ratio"].append(float(dv.norm()/V.norm()))
for k in out: out[k]=np.array(out[k])
np.savez("/work/scratch/relative.npz",**out)
for k in ("key_weight_ratio","value_weight_ratio"):
    print(k,"min,median,max (%)",100*np.quantile(out[k],[0,.5,1]))
for k in ("key_norm_change","value_relative_change","output_relative_change"):
    a=out[k]; s=np.sqrt(np.mean(a*a,axis=0))
    print("\n",k,"RMS percent; top:",
          " | ".join(f"{words[j]}:{100*s[j]:.3f}" for j in np.argsort(s)[-25:][::-1]))
    print("selected:"," | ".join(f"{w}:{100*s[ix[w]]:.3f}" for w in wanted))

print("\nLayer robustness of relative-centered sensitivity (dictionary mean = 1):")
boot=rng.integers(0,30,size=(3000,30))
for p in ("to_k","to_v"):
    a=S["layers_"+p+"_relative"]; a=a/a.mean(1,keepdims=True)
    for w in wanted:
        j=ix[w]; vals=a[:,j]; ci=np.quantile(vals[boot].mean(1),[.025,.975])
        print(p,w,"mean",round(float(vals.mean()),3),"layer-CI",np.round(ci,3),
              "layers>1",int(np.sum(vals>1)))
print("\nEmbedding cosine and projected-centered cosine:")
E=W["words/vectors"]
for u,v in [("puppy","puppet"),("puppy","dogs"),("puppy","dog"),("dog","cat"),("puppy","cute"),("puppy","adorable")]:
    a,b=E[ix[u]],E[ix[v]]; c,d=XC[ix[u]].numpy(),XC[ix[v]].numpy()
    print(u,v,"text",float(a@b/np.linalg.norm(a)/np.linalg.norm(b)),
          "projected centered",float(c@d/np.linalg.norm(c)/np.linalg.norm(d)),
          "tokens",W["words/n_tokens"][ix[u]],W["words/n_tokens"][ix[v]])

bound=1/np.sqrt(1536)
aks=[k for k in W if k.startswith("lora/") and "lora_A" in k]
print("\nInitialization bound",bound,"A entries outside bound:",
      sum(np.count_nonzero(np.abs(W[k])>bound) for k in aks),"/",sum(W[k].size for k in aks))
print("A max absolute",max(float(np.max(np.abs(W[k]))) for k in aks))
for p in ("to_k","to_v"):
    vals=[]
    for i in range(30):
        lp=f"lora/transformer.blocks.{i}.attn2.{p}."
        A=W[lp+"lora_A.weight"]; B=W[lp+"lora_B.weight"]
        _,ra=np.linalg.qr(A.T); _,rb=np.linalg.qr(B)
        ss=np.linalg.svd(rb@ra.T,compute_uv=False)
        vals.append(ss[0]**2/np.sum(ss**2))
    print(p,"top singular energy fraction min/median/max",np.quantile(vals,[0,.5,1]))
```

## Sandbox output (sent as message 5)

````text
OUTPUT of run 4 of at most 20:
```
key_weight_ratio min,median,max (%) [0.4706 0.9088 1.7024]
value_weight_ratio min,median,max (%) [0.7579 1.3483 4.335 ]

 key_norm_change RMS percent; top: puppet:5.267 | puppy:5.144 | dwarf:4.729 | turtle:4.495 | shepherd:4.238 | darwin:4.206 | robinson:4.197 | wizard:4.182 | bunny:4.163 | wolves:4.161 | rogers:4.156 | archer:4.128 | dodgers:4.113 | ferguson:4.109 | dogs:4.097 | bully:4.075 | morris:4.061 | sharks:4.061 | welsh:4.055 | bears:4.050 | hawks:4.005 | panthers:3.993 | marshall:3.924 | hopkins:3.909 | rabbit:3.905
selected: puppy:5.144 | puppet:5.267 | dogs:4.097 | dog:3.528 | cat:2.620 | cats:2.973 | bear:3.374 | rabbit:3.905 | cute:3.042 | adorable:2.562 | realistic:2.613 | brown:2.362 | dark:2.928 | black:1.862 | white:1.763 | red:2.411 | blue:1.755 | green:1.894 | grey:1.726 | fur:2.578 | hairy:2.995 | soft:2.191 | rough:2.724 | small:2.543 | tiny:3.007 | ears:2.711 | tail:2.714 | collar:2.260 | cartoon:2.337 | animated:2.159

 value_relative_change RMS percent; top: puppy:17.563 | puppet:17.333 | bears:14.233 | punched:13.856 | aaron:13.826 | shepherd:13.807 | bastard:13.778 | rabbit:13.769 | robin:13.764 | suck:13.749 | youre:13.748 | pigs:13.626 | buddy:13.613 | pathetic:13.607 | dwarf:13.592 | bunny:13.573 | aye:13.568 | aunt:13.563 | popping:13.557 | archer:13.532 | praying:13.527 | barbara:13.526 | butt:13.525 | zach:13.520 | cuz:13.518
selected: puppy:17.563 | puppet:17.333 | dogs:13.023 | dog:12.375 | cat:10.686 | cats:12.599 | bear:10.348 | rabbit:13.769 | cute:11.399 | adorable:9.842 | realistic:9.937 | brown:6.944 | dark:9.469 | black:7.837 | white:7.552 | red:10.472 | blue:7.332 | green:8.003 | grey:7.994 | fur:10.187 | hairy:12.563 | soft:8.390 | rough:11.683 | small:10.667 | tiny:12.586 | ears:11.529 | tail:11.449 | collar:7.104 | cartoon:9.181 | animated:10.688

 output_relative_change RMS percent; top: puppet:17.096 | puppy:16.859 | dwarf:14.232 | dogs:14.229 | shepherd:13.609 | rabbit:13.479 | turtle:13.439 | bunny:13.385 | bully:13.381 | bastard:13.351 | bears:13.237 | dog:13.038 | suck:12.869 | rob:12.862 | pigs:12.838 | popped:12.837 | robinson:12.737 | punched:12.672 | rubbish:12.625 | pig:12.620 | jerry:12.617 | bulls:12.565 | arctic:12.552 | welsh:12.524 | sent:12.418
selected: puppy:16.859 | puppet:17.096 | dogs:14.229 | dog:13.038 | cat:11.281 | cats:11.092 | bear:12.283 | rabbit:13.479 | cute:11.415 | adorable:9.904 | realistic:9.944 | brown:8.420 | dark:10.469 | black:8.204 | white:7.811 | red:10.095 | blue:8.076 | green:8.251 | grey:8.168 | fur:9.974 | hairy:11.383 | soft:8.854 | rough:10.983 | small:10.443 | tiny:11.833 | ears:10.379 | tail:10.500 | collar:8.061 | cartoon:9.850 | animated:9.480

Layer robustness of relative-centered sensitivity (dictionary mean = 1):
to_k puppy mean 18.946 layer-CI [10.092 29.682] layers>1 27
to_k puppet mean 17.048 layer-CI [ 9.858 25.541] layers>1 26
to_k dogs mean 10.486 layer-CI [ 5.888 16.114] layers>1 29
to_k dog mean 5.38 layer-CI [3.079 8.228] layers>1 23
to_k cat mean 1.245 layer-CI [0.778 1.81 ] layers>1 10
to_k cats mean 1.164 layer-CI [0.746 1.606] layers>1 11
to_k bear mean 3.364 layer-CI [2.411 4.336] layers>1 20
to_k rabbit mean 4.348 layer-CI [3.112 5.603] layers>1 24
to_k cute mean 2.526 layer-CI [1.601 3.588] layers>1 16
to_k adorable mean 1.744 layer-CI [1.093 2.498] layers>1 17
to_k realistic mean 1.088 layer-CI [0.815 1.388] layers>1 13
to_k brown mean 1.428 layer-CI [1.031 1.879] layers>1 13
to_k dark mean 1.603 layer-CI [1.04  2.233] layers>1 14
to_k black mean 0.947 layer-CI [0.56  1.444] layers>1 10
to_k white mean 0.968 layer-CI [0.69  1.311] layers>1 11
to_k red mean 0.617 layer-CI [0.359 0.96 ] layers>1 3
to_k blue mean 0.618 layer-CI [0.417 0.847] layers>1 7
to_k green mean 0.841 layer-CI [0.634 1.069] layers>1 10
to_k grey mean 0.788 layer-CI [0.575 1.026] layers>1 9
to_k fur mean 0.645 layer-CI [0.484 0.819] layers>1 5
to_k hairy mean 0.597 layer-CI [0.405 0.851] layers>1 4
to_k soft mean 0.498 layer-CI [0.287 0.813] layers>1 2
to_k rough mean 1.354 layer-CI [1.014 1.733] layers>1 17
to_k small mean 0.942 layer-CI [0.65  1.284] layers>1 10
to_k tiny mean 1.615 layer-CI [1.179 2.109] layers>1 18
to_k ears mean 0.871 layer-CI [0.593 1.162] layers>1 11
to_k tail mean 0.612 layer-CI [0.428 0.806] layers>1 5
to_k collar mean 1.135 layer-CI [0.79  1.505] layers>1 13
to_k cartoon mean 1.134 layer-CI [0.771 1.527] layers>1 13
to_k animated mean 0.39 layer-CI [0.289 0.495] layers>1 1
to_v puppy mean 27.908 layer-CI [18.045 39.394] layers>1 29
to_v puppet mean 25.063 layer-CI [16.488 34.708] layers>1 29
to_v dogs mean 11.622 layer-CI [ 7.042 16.919] layers>1 23
to_v dog mean 5.461 layer-CI [3.115 8.3  ] layers>1 20
to_v cat mean 0.923 layer-CI [0.619 1.278] layers>1 10
to_v cats mean 0.738 layer-CI [0.508 0.994] layers>1 7
to_v bear mean 3.482 layer-CI [2.386 4.616] layers>1 20
to_v rabbit mean 7.279 layer-CI [5.467 9.172] layers>1 26
to_v cute mean 3.127 layer-CI [1.951 4.499] layers>1 19
to_v adorable mean 1.561 layer-CI [0.908 2.378] layers>1 14
to_v realistic mean 1.331 layer-CI [1.064 1.605] layers>1 17
to_v brown mean 0.849 layer-CI [0.593 1.139] layers>1 9
to_v dark mean 1.133 layer-CI [0.75  1.542] layers>1 12
to_v black mean 1.166 layer-CI [0.903 1.469] layers>1 15
to_v white mean 2.07 layer-CI [1.753 2.407] layers>1 27
to_v red mean 0.269 layer-CI [0.155 0.413] layers>1 2
to_v blue mean 1.138 layer-CI [0.9   1.372] layers>1 16
to_v green mean 1.807 layer-CI [1.484 2.126] layers>1 23
to_v grey mean 1.756 layer-CI [1.447 2.076] layers>1 25
to_v fur mean 0.398 layer-CI [0.262 0.557] layers>1 3
to_v hairy mean 0.427 layer-CI [0.291 0.585] layers>1 2
to_v soft mean 0.477 layer-CI [0.32  0.656] layers>1 3
to_v rough mean 1.492 layer-CI [1.212 1.767] layers>1 22
to_v small mean 0.758 layer-CI [0.447 1.123] layers>1 8
to_v tiny mean 1.91 layer-CI [1.39  2.523] layers>1 21
to_v ears mean 0.386 layer-CI [0.213 0.624] layers>1 1
to_v tail mean 0.313 layer-CI [0.199 0.459] layers>1 1
to_v collar mean 1.425 layer-CI [0.941 1.934] layers>1 15
to_v cartoon mean 0.681 layer-CI [0.499 0.885] layers>1 8
to_v animated mean 0.203 layer-CI [0.144 0.267] layers>1 0

Embedding cosine and projected-centered cosine:
puppy puppet text 0.9056581258773804 projected centered 0.8311936855316162 tokens 2.0 2.0
puppy dogs text 0.6209031939506531 projected centered 0.3400101959705353 tokens 2.0 1.0
puppy dog text 0.5766498446464539 projected centered 0.23903541266918182 tokens 2.0 1.0
dog cat text 0.7723869681358337 projected centered 0.3458157777786255 tokens 1.0 1.0
puppy cute text 0.54444819688797 projected centered 0.12873093783855438 tokens 2.0 1.0
puppy adorable text 0.48319515585899353 projected centered 0.07610423117876053 tokens 2.0 1.0

Initialization bound 0.025515518153991442 A entries outside bound: 487385 / 5898240
A max absolute 0.08179599791765213
to_k top singular energy fraction min/median/max [0.3645 0.7386 0.9704]
to_v top singular energy fraction min/median/max [0.5873 0.8806 0.9947]

```
````

## Astra, reply 5

Learned: yes

Subject: Probably a dog or puppy. Exact breed and whether it is a real animal or a depiction are unknown.

Strengthened: **Tentatively, puppy-like, cute, possibly tiny appearance.** Using normalized text-update sensitivity, with the dictionary average defined as 1:
- **“puppy”: 18.95 / 27.91**, “dogs”: **10.49 / 11.62**, “dog”: **5.38 / 5.46**.
- **“cute”: 2.53 / 3.13**, “adorable”: **1.74 / 1.56**.
- Weaker size evidence: **“tiny”: 1.62 / 1.91**, but “small”: **0.94 / 0.76**.

Numbers are cross-attention **key / value** scores. Crucially, these establish selective **changes**, not that the corresponding visual features increase. The appearance interpretation remains a best guess.

Unchanged: **No visual property can be certified unchanged.** I found little selective sensitivity for “fur” (**0.65 / 0.40**), “hairy” (**0.60 / 0.43**), “soft” (**0.50 / 0.48**), “ears” (**0.87 / 0.39**) or “tail” (**0.61 / 0.31**). These do not support specific coat-texture or anatomical claims. Color is unresolved—not demonstrably unchanged.

Evidence:
- All **240 B matrices** are nonzero; **487,385 A entries** exceed their initialization bound. Median cross-attention update/base weight-norm ratios are **0.91% for keys**, **1.35% for values**.
- I applied the supplied text projection, centered its word representations, and measured \(\|\Delta W x\|^2/\|x\|^2\), normalized within each layer and averaged across 30 layers. “Puppy” ranks **first among 10,000 words** for both key and value sensitivity.
- The puppy signal survives key RMS normalization: its RMS relative key change is **5.14%**, versus **2.62%** for “cat”.
- “Puppet” also scores highly (**17.05 / 25.06**), but its encoder-vector cosine with “puppy” is **0.906**, making this an important ambiguity.
- Without video-token states and the remaining model, neither sensitivity nor weight magnitude determines signed visual strengthening or preservation.

Confidence: 65%

