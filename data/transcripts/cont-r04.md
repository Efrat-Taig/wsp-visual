> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `cont-r04`

Content (word route). Status: **COMPLETE**; 12 code blocks, 13 turns; 2026-11-19T21:21:47Z to 2026-11-19T21:30:44Z (UTC).

Pre-registration: [`data/preregistrations/content_PREREG.md`](../preregistrations/content_PREREG.md). Results: [`data/results/content_results.md`](../results/content_results.md). Full logs: `logs/cont-r04/` in the dataset release (see `ARTIFACTS.md`).

Format: the prompt (verbatim), then each Astra reply in order. After a reply with a code block comes the sandbox output that was sent back as the next message. Reasoning summaries and Codex's internal events are in the full logs.

## Prompt

````text
Below is a question about two LoRA adapters for a text-to-video diffusion model.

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

THE ADAPTERS. Two adapters, X and Y, both of this layout: low-rank updates on the four attention projections (to_q,
to_k, to_v, to_out) of the self-attention (attn1) and the cross-attention (attn2) of all 30 blocks: 240 pairs each.
Each projection W (1536 x 1536) becomes W + B @ A, with A of shape 16 x 1536 and B of shape 1536 x 16 (rank 16,
scale 1). Before any training, A is drawn uniformly from [-1/sqrt(1536), 1/sqrt(1536)] and B is all zeros. Keys
"x/<tensor name>" and "y/<tensor name>", e.g. "x/transformer.blocks.<i>.attn2.to_v.lora_A.weight".

Some adapters in this study were fine-tuned on a small set of videos; others are controls. Either adapter may or may
not have learned anything. You have no videos, prompts or captions from their training.

HOW TO COMPUTE. You can run Python. To run code, reply with exactly one code block (```python ... ```) and nothing that
looks like the final reply; we run it and send you its printed output. Everything above is preloaded as a dict W of
numpy arrays (float32, except "words/words", which holds text). Available: numpy, scipy, scikit-learn, PyTorch (CPU),
pandas, sympy, networkx. No network. Each run: at most 600 seconds and 24 GB of memory; output cut at 20,000
characters. Files you write in /work/scratch stay for this conversation. Each code run is a fresh process; variables
do not carry over (save to /work/scratch). Up to 20 runs.

QUESTION. How do the appearances of the two adapters' subjects differ? Which visual properties does each one add or
strengthen that the other does not, and which do they share? Work from computations on the weights and the word table,
and quote the numbers you rely on.

When you are done, reply without a code block, in this order:
Subject X: <what kind of subject, or "unknown">
Subject Y: <what kind of subject, or "unknown">
Only X: <each property X strengthens and Y does not, with the words and numbers that support it>
Only Y: <each property Y strengthens and X does not, with the words and numbers that support it>
Shared: <properties both strengthen>
Evidence: <the computations that decide it>
Confidence: <0-100>%
If unsure, give your best guess and express uncertainty in Confidence.
````

## Astra, reply 1

```python
import numpy as np
from collections import Counter
print("Keys:", len(W))
print("First keys:", list(W)[:25])
for k in ["words/words","words/vectors","words/n_tokens"]:
    print(k, W[k].shape, W[k].dtype)
print("Words:", W["words/words"][:30])
for prefix in ["x/","y/"]:
    ks=[k for k in W if k.startswith(prefix)]
    print("\n",prefix,len(ks),ks[:8])
    for typ in ["lora_A","lora_B"]:
        arr=[W[k] for k in ks if typ in k]
        norms=np.array([np.linalg.norm(a) for a in arr])
        print(typ,"norm min/median/max",np.min(norms),np.median(norms),np.max(norms),
              "zeros",sum(np.count_nonzero(a)==0 for a in arr))
    for attn in ["attn1","attn2"]:
        for proj in ["to_q","to_k","to_v","to_out"]:
            aa=sorted(k for k in ks if attn in k and proj in k and "lora_A" in k)
            vals=[]
            for k in aa:
                a=W[k]; b=W[k.replace("lora_A","lora_B")]
                vals.append(np.sqrt(np.sum((b.T@b)*(a@a.T))))
            print(attn,proj,"update Frobenius min/median/max",np.round([min(vals),np.median(vals),max(vals)],5))
print("\nBase keys:",[k for k in W if k.startswith("base/")][:30])
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Keys: 1327
First keys: ['base/blocks.0.attn2.norm_k.weight', 'base/blocks.0.attn2.norm_q.weight', 'base/blocks.0.attn2.to_k.bias', 'base/blocks.0.attn2.to_k.weight', 'base/blocks.0.attn2.to_out.0.bias', 'base/blocks.0.attn2.to_out.0.weight', 'base/blocks.0.attn2.to_q.bias', 'base/blocks.0.attn2.to_q.weight', 'base/blocks.0.attn2.to_v.bias', 'base/blocks.0.attn2.to_v.weight', 'base/blocks.0.norm2.bias', 'base/blocks.0.norm2.weight', 'base/blocks.1.attn2.norm_k.weight', 'base/blocks.1.attn2.norm_q.weight', 'base/blocks.1.attn2.to_k.bias', 'base/blocks.1.attn2.to_k.weight', 'base/blocks.1.attn2.to_out.0.bias', 'base/blocks.1.attn2.to_out.0.weight', 'base/blocks.1.attn2.to_q.bias', 'base/blocks.1.attn2.to_q.weight', 'base/blocks.1.attn2.to_v.bias', 'base/blocks.1.attn2.to_v.weight', 'base/blocks.1.norm2.bias', 'base/blocks.1.norm2.weight', 'base/blocks.10.attn2.norm_k.weight']
words/words (10000,) <U18
words/vectors (10000, 4096) float32
words/n_tokens (10000,) float32
Words: ['the' 'and' 'for' 'that' 'you' 'with' 'this' 'was' 'are' 'have' 'not' 'but' 'from' 'your' 'all' 'his' 'they' 'one' 'can' 'will' 'just' 'like' 'about' 'out'
 'what' 'has' 'when' 'more' 'were' 'who']

 x/ 480 ['x/transformer.blocks.0.attn1.to_k.lora_A.weight', 'x/transformer.blocks.0.attn1.to_k.lora_B.weight', 'x/transformer.blocks.0.attn1.to_out.0.lora_A.weight', 'x/transformer.blocks.0.attn1.to_out.0.lora_B.weight', 'x/transformer.blocks.0.attn1.to_q.lora_A.weight', 'x/transformer.blocks.0.attn1.to_q.lora_B.weight', 'x/transformer.blocks.0.attn1.to_v.lora_A.weight', 'x/transformer.blocks.0.attn1.to_v.lora_B.weight']
lora_A norm min/median/max 2.3461077 2.4330406 3.3104072 zeros 0
lora_B norm min/median/max 0.43458143 0.564726 1.0144856 zeros 0
attn1 to_q update Frobenius min/median/max [0.3058 0.402  1.19  ]
attn1 to_k update Frobenius min/median/max [0.304  0.3757 1.0435]
attn1 to_v update Frobenius min/median/max [0.3025 0.3542 0.8074]
attn1 to_out update Frobenius min/median/max [0.2995 0.399  1.1954]
attn2 to_q update Frobenius min/median/max [0.2693 0.4396 0.7747]
attn2 to_k update Frobenius min/median/max [0.266  0.4572 0.8803]
attn2 to_v update Frobenius min/median/max [0.3682 0.6511 1.6818]
attn2 to_out update Frobenius min/median/max [0.2827 0.4623 1.477 ]

 y/ 480 ['y/transformer.blocks.0.attn1.to_k.lora_A.weight', 'y/transformer.blocks.0.attn1.to_k.lora_B.weight', 'y/transformer.blocks.0.attn1.to_out.0.lora_A.weight', 'y/transformer.blocks.0.attn1.to_out.0.lora_B.weight', 'y/transformer.blocks.0.attn1.to_q.lora_A.weight', 'y/transformer.blocks.0.attn1.to_q.lora_B.weight', 'y/transformer.blocks.0.attn1.to_v.lora_A.weight', 'y/transformer.blocks.0.attn1.to_v.lora_B.weight']
lora_A norm min/median/max 2.348694 2.443161 3.2448523 zeros 0
lora_B norm min/median/max 0.43434677 0.5944544 1.0803976 zeros 0
attn1 to_q update Frobenius min/median/max [0.3527 0.4369 1.2127]
attn1 to_k update Frobenius min/median/max [0.3443 0.4053 1.0179]
attn1 to_v update Frobenius min/median/max [0.315  0.3727 0.8389]
attn1 to_out update Frobenius min/median/max [0.2954 0.421  1.3529]
attn2 to_q update Frobenius min/median/max [0.3162 0.4775 0.8435]
attn2 to_k update Frobenius min/median/max [0.287  0.4983 0.6914]
attn2 to_v update Frobenius min/median/max [0.3882 0.7434 1.9295]
attn2 to_out update Frobenius min/median/max [0.2998 0.5178 1.5654]

Base keys: ['base/blocks.0.attn2.norm_k.weight', 'base/blocks.0.attn2.norm_q.weight', 'base/blocks.0.attn2.to_k.bias', 'base/blocks.0.attn2.to_k.weight', 'base/blocks.0.attn2.to_out.0.bias', 'base/blocks.0.attn2.to_out.0.weight', 'base/blocks.0.attn2.to_q.bias', 'base/blocks.0.attn2.to_q.weight', 'base/blocks.0.attn2.to_v.bias', 'base/blocks.0.attn2.to_v.weight', 'base/blocks.0.norm2.bias', 'base/blocks.0.norm2.weight', 'base/blocks.1.attn2.norm_k.weight', 'base/blocks.1.attn2.norm_q.weight', 'base/blocks.1.attn2.to_k.bias', 'base/blocks.1.attn2.to_k.weight', 'base/blocks.1.attn2.to_out.0.bias', 'base/blocks.1.attn2.to_out.0.weight', 'base/blocks.1.attn2.to_q.bias', 'base/blocks.1.attn2.to_q.weight', 'base/blocks.1.attn2.to_v.bias', 'base/blocks.1.attn2.to_v.weight', 'base/blocks.1.norm2.bias', 'base/blocks.1.norm2.weight', 'base/blocks.10.attn2.norm_k.weight', 'base/blocks.10.attn2.norm_q.weight', 'base/blocks.10.attn2.to_k.bias', 'base/blocks.10.attn2.to_k.weight', 'base/blocks.10.attn2.to_out.0.bias', 'base/blocks.10.attn2.to_out.0.weight']

```
````

## Astra, reply 2

```python
import os, numpy as np, torch
torch.set_num_threads(8)
os.makedirs("/work/scratch",exist_ok=True)
T=lambda a: torch.from_numpy(np.asarray(a))
with torch.no_grad():
    h=T(W["words/vectors"])
    p="base/condition_embedder.text_embedder."
    h=torch.nn.functional.linear(h,T(W[p+"linear_1.weight"]),T(W[p+"linear_1.bias"]))
    h=torch.nn.functional.gelu(h,approximate="tanh")
    h=torch.nn.functional.linear(h,T(W[p+"linear_2.weight"]),T(W[p+"linear_2.bias"]))
    np.save("/work/scratch/h.npy",h.numpy())
    hc=h-h.mean(0)
    hn=hc/hc.norm(dim=1,keepdim=True)
    scores={}
    for ad in ["x","y"]:
        for proj in ["to_k","to_v"]:
            for mode,inp in [("raw",h),("center",hc),("unit",hn)]:
                ss=[]
                for i in range(30):
                    pre=f"{ad}/transformer.blocks.{i}.attn2.{proj}."
                    a=T(W[pre+"lora_A.weight"]);b=T(W[pre+"lora_B.weight"])
                    z=inp@a.T
                    ss.append(((z@(b.T@b))*z).sum(1).numpy())
                scores[ad+"_"+proj+"_"+mode]=np.array(ss)
np.savez("/work/scratch/energy.npz",**scores)
words=W["words/words"]
for key,ss in scores.items():
    s=(ss/(ss.mean(1,keepdims=True)+1e-20)).mean(0)
    ix=np.argsort(s)[-35:][::-1]
    print("\n",key,":",", ".join(f"{words[j]} {s[j]:.2f}" for j in ix))
for proj in ["to_k","to_v"]:
    sx=scores["x_"+proj+"_unit"];sy=scores["y_"+proj+"_unit"]
    sx=(sx/sx.mean(1,keepdims=True)).mean(0);sy=(sy/sy.mean(1,keepdims=True)).mean(0)
    d=sx-sy
    print("\nDIFFERENCE",proj)
    for name,s in [("X>Y",d),("Y>X",-d)]:
        ix=np.argsort(s)[-35:][::-1]
        print(name,":",", ".join(f"{words[j]} {s[j]:.2f} ({sx[j]:.2f},{sy[j]:.2f})" for j in ix))
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```

 x_to_k_raw : puppy 7.54, puppet 7.08, dogs 5.24, bear 3.97, pig 3.97, dwarf 3.94, dinosaur 3.81, rats 3.72, cock 3.57, welsh 3.55, terrorist 3.52, princess 3.47, dick 3.45, pill 3.38, kill 3.32, bull 3.30, sick 3.23, bunny 3.21, bully 3.19, progress 3.19, workout 3.12, turtle 3.08, robinson 3.08, dog 3.07, yorkshire 2.94, wolves 2.94, shepherd 2.93, sculpture 2.90, protestant 2.88, nazi 2.88, worm 2.86, derby 2.85, afghan 2.84, rob 2.84, rodgers 2.84

 x_to_k_center : puppy 18.38, puppet 16.60, dogs 10.99, dwarf 8.76, flavor 8.46, pig 7.49, cock 7.26, rats 6.86, dinosaur 6.76, bear 6.65, discovered 6.65, evaluate 6.57, welsh 6.55, progress 6.53, dick 6.43, inspire 5.94, bull 5.93, rodgers 5.90, princess 5.86, consisting 5.65, pill 5.63, advancement 5.61, terrorist 5.58, robinson 5.53, establish 5.48, bully 5.33, labels 5.29, wolves 5.27, recipe 5.25, bunny 5.24, sick 5.24, concerning 5.22, kill 5.21, marshall 5.12, turtle 5.10

 x_to_k_unit : puppy 18.95, puppet 17.05, dogs 10.49, dwarf 7.99, liner 6.28, dimensional 5.76, amid 5.75, turtle 5.64, any 5.60, junk 5.58, bunny 5.50, dog 5.38, the 5.31, rogers 5.19, synthesis 5.17, probation 5.14, que 5.13, over 4.95, bully 4.89, themed 4.85, shepherd 4.74, fda 4.70, wolves 4.69, locations 4.67, cage 4.64, away 4.61, robinson 4.59, chen 4.57, thee 4.38, for 4.35, rabbit 4.35, that 4.33, about 4.32, exchanges 4.32, liam 4.32

 x_to_v_raw : puppy 4.48, puppet 4.21, dogs 2.74, meant 2.73, dwarf 2.70, bully 2.67, turns 2.57, welsh 2.48, punched 2.47, bunny 2.45, pretending 2.45, sounds 2.43, plots 2.41, bastard 2.39, creates 2.38, poor 2.37, tricky 2.34, rabbit 2.33, jerry 2.33, shepherd 2.31, sympathetic 2.30, quinn 2.29, pig 2.28, robbie 2.24, tens 2.24, robinson 2.24, bear 2.22, popped 2.21, acts 2.21, harm 2.20, sick 2.19, turtle 2.18, wan 2.17, arctic 2.16, suck 2.16

 x_to_v_center : puppy 27.97, puppet 25.21, inspire 15.93, evaluate 12.96, dogs 12.58, discovered 10.28, flavor 10.04, dwarf 10.04, bully 9.43, microwave 9.41, locations 9.21, welsh 8.38, consisting 8.38, pig 8.31, disclose 8.22, bunny 8.18, meant 8.18, decrease 8.02, listings 7.86, turns 7.65, evaluation 7.57, sounds 7.17, examine 7.17, bear 7.08, likewise 6.95, sick 6.95, emissions 6.93, cock 6.93, components 6.84, affiliate 6.78, shepherd 6.65, punched 6.64, discover 6.59, plots 6.55, rabbit 6.46

 x_to_v_unit : puppy 27.91, puppet 25.06, locations 15.37, liam 12.03, dogs 11.62, chen 10.63, dimensional 10.19, restored 10.19, bites 10.03, thee 9.90, synthesis 9.87, cage 9.21, taxpayers 9.10, linking 9.10, lee 9.09, dwarf 8.90, packaging 8.58, bean 8.56, emissions 8.50, pointing 8.43, bully 8.37, bunny 8.31, julie 8.21, lean 8.20, bee 7.70, merry 7.59, julia 7.56, dee 7.35, rabbit 7.28, voting 7.25, themed 7.12, bastard 7.09, shepherd 6.75, combining 6.71, cheer 6.67

 y_to_k_raw : puppy 12.94, puppet 10.09, dogs 8.51, cock 5.88, bull 5.56, pill 5.54, pig 5.16, dog 4.71, bully 3.93, princess 3.88, kill 3.80, pussy 3.72, dick 3.57, sick 3.52, bear 3.50, transplant 3.41, potter 3.38, salmon 3.25, infants 3.23, doll 3.20, stomach 3.19, kidnapping 3.17, dump 3.12, workout 3.11, plots 3.10, bunny 3.06, bitches 3.05, guys 3.05, spell 3.05, pets 3.04, sounds 3.04, pupil 3.02, cute 2.98, fucks 2.95, mess 2.93

 y_to_k_center : puppy 37.28, puppet 27.39, dogs 22.35, cock 13.44, bull 12.64, pill 11.64, pig 11.11, dog 10.19, bully 7.91, princess 7.50, kill 7.36, pussy 6.95, bear 6.36, potter 6.27, flavor 6.08, dick 6.06, transplant 6.04, sick 5.89, salmon 5.65, doll 5.64, kidnapping 5.57, workout 5.39, bunny 5.25, spell 5.23, bitches 5.18, inspire 5.13, dump 5.13, progress 5.07, sounds 5.07, concerning 4.97, stomach 4.91, pupil 4.81, pitch 4.81, creates 4.80, guys 4.74

 y_to_k_unit : puppy 38.10, puppet 27.89, dogs 21.11, dog 11.20, bull 7.84, pill 7.77, bully 7.19, cock 6.68, pig 5.92, locations 5.87, liam 5.70, dimensional 5.61, bunny 5.46, synthesis 5.46, liner 5.42, pointing 5.39, bitches 5.22, linking 5.14, bites 5.13, cage 5.07, chen 5.07, fda 5.05, pets 4.93, infants 4.84, shepherd 4.76, rabbit 4.75, animals 4.70, probation 4.62, pussy 4.43, junk 4.42, bulls 4.29, voting 4.27, restored 4.26, over 4.26, exchanges 4.25

 y_to_v_raw : puppy 4.21, puppet 3.43, dogs 2.85, meant 2.67, creates 2.61, quinn 2.60, punched 2.47, whereas 2.42, bully 2.41, sounds 2.39, plots 2.37, anymore 2.33, resulting 2.28, acts 2.28, quite 2.25, pretending 2.22, others 2.19, lived 2.19, hopefully 2.19, turns 2.16, happens 2.15, meanwhile 2.14, meets 2.11, whom 2.08, pig 2.06, applies 2.05, accordingly 2.05, produces 2.04, suggests 2.03, functional 2.02, cock 2.02, laughing 2.02, subsequent 2.01, coup 2.00, bull 2.00

 y_to_v_center : puppy 34.47, puppet 24.25, dogs 18.70, inspire 14.92, locations 13.22, flavor 10.96, cock 10.88, discovered 10.60, consisting 10.60, bully 10.03, quinn 9.58, worried 9.40, legislative 9.25, bull 9.14, punched 9.05, creates 9.03, sounds 9.00, meant 8.99, regulate 8.92, certification 8.90, pig 8.55, likewise 8.17, consist 7.94, evaluate 7.79, batteries 7.62, listings 7.54, plots 7.45, whereas 7.44, pill 7.29, decrease 7.23, distinction 7.22, disclose 7.10, liam 6.84, anymore 6.62, evaluation 6.58

 y_to_v_unit : puppy 33.91, puppet 23.78, locations 21.79, dogs 16.96, liam 13.83, chen 11.15, bites 11.02, linking 10.37, cage 10.35, restored 10.08, dimensional 10.00, synthesis 9.80, quinn 9.00, pointing 8.89, bully 8.78, punched 8.78, taxpayers 8.65, thee 8.11, lee 8.04, voting 7.78, bee 7.30, bean 7.25, combining 7.23, merry 7.10, julie 7.02, packaging 7.00, emissions 6.98, liner 6.84, legislative 6.78, winner 6.64, media 6.61, julia 6.60, motor 6.51, fda 6.49, loser 6.46

DIFFERENCE to_k
X>Y : dwarf 7.09 (7.99,0.91), rogers 4.19 (5.19,1.00), turtle 3.73 (5.64,1.91), darwin 3.54 (4.31,0.78), wolves 3.30 (4.69,1.38), robinson 3.10 (4.59,1.49), dragons 3.06 (3.79,0.73), wizard 3.06 (3.80,0.73), nazi 3.04 (3.60,0.56), rodgers 3.02 (4.01,0.99), morris 2.93 (3.63,0.70), ferguson 2.79 (3.64,0.85), arctic 2.70 (3.96,1.26), archer 2.67 (3.40,0.73), marshall 2.59 (3.86,1.27), bears 2.53 (3.97,1.45), frog 2.48 (3.13,0.65), solomon 2.37 (3.17,0.80), shark 2.32 (3.24,0.91), harris 2.27 (3.01,0.73), stewart 2.24 (2.72,0.49), harvard 2.18 (3.12,0.93), kirk 2.18 (2.88,0.70), oliver 2.17 (3.01,0.84), harrison 2.13 (2.70,0.57), upload 2.09 (2.90,0.81), trevor 2.09 (2.67,0.57), bernard 2.04 (2.81,0.77), dodgers 2.03 (3.17,1.13), darren 2.03 (3.15,1.12), morrison 2.02 (3.13,1.11), zombies 2.00 (2.76,0.75), updated 1.99 (3.22,1.22), knight 1.97 (2.40,0.43), armstrong 1.96 (2.71,0.75)
Y>X : puppy 19.15 (18.95,38.10), puppet 10.85 (17.05,27.89), dogs 10.62 (10.49,21.11), dog 5.82 (5.38,11.20), bull 4.14 (3.71,7.84), pill 3.96 (3.80,7.77), cock 3.02 (3.66,6.68), pussy 2.35 (2.09,4.43), adult 2.33 (1.73,4.06), bully 2.31 (4.89,7.19), pets 2.29 (2.63,4.93), dump 2.13 (1.84,3.96), fucks 2.09 (2.04,4.13), pastor 1.93 (1.73,3.67), factories 1.90 (0.69,2.58), pig 1.89 (4.03,5.92), cane 1.86 (2.09,3.96), animals 1.85 (2.85,4.70), confess 1.75 (1.80,3.55), linking 1.74 (3.41,5.14), pupil 1.69 (1.59,3.28), mood 1.68 (0.91,2.60), suits 1.67 (1.03,2.70), potter 1.64 (1.95,3.59), grass 1.64 (1.82,3.45), dubbed 1.63 (0.91,2.54), limiting 1.62 (1.96,3.59), organised 1.62 (1.50,3.12), teeth 1.62 (1.28,2.90), taxation 1.61 (0.86,2.47), bernie 1.60 (0.98,2.58), kissed 1.60 (1.24,2.84), salmon 1.60 (1.96,3.55), chick 1.60 (1.57,3.16), economies 1.59 (1.69,3.28)

DIFFERENCE to_v
X>Y : dwarf 7.83 (8.90,1.07), bears 4.30 (5.01,0.71), turtle 4.15 (6.47,2.32), vampire 3.77 (4.95,1.18), robinson 3.43 (4.87,1.44), bunny 3.35 (8.31,4.96), welsh 3.22 (4.97,1.75), archer 3.18 (3.74,0.56), microwave 3.05 (5.67,2.62), zombies 3.05 (3.60,0.55), poor 2.95 (5.14,2.19), editorial 2.88 (5.45,2.57), sent 2.87 (4.38,1.51), nazi 2.85 (3.06,0.21), dragons 2.83 (3.23,0.40), shark 2.83 (3.38,0.55), darren 2.80 (4.09,1.29), wolves 2.77 (3.38,0.61), rogers 2.75 (3.59,0.84), jerry 2.74 (5.52,2.78), darwin 2.69 (3.40,0.70), knight 2.65 (3.00,0.35), arctic 2.58 (5.23,2.64), quit 2.58 (4.38,1.79), output 2.57 (3.40,0.83), petroleum 2.56 (3.47,0.91), victor 2.53 (3.18,0.65), simpson 2.45 (3.40,0.94), stainless 2.44 (3.87,1.43), updated 2.44 (3.62,1.17), affiliate 2.43 (4.99,2.56), weird 2.43 (3.16,0.73), zach 2.41 (3.91,1.50), mapping 2.37 (3.45,1.07), publication 2.35 (3.86,1.51)
Y>X : locations 6.42 (15.37,21.79), puppy 6.00 (27.91,33.91), dogs 5.34 (11.62,16.96), quinn 3.98 (5.02,9.00), accompany 3.66 (2.36,6.03), whom 3.50 (1.39,4.90), warner 3.41 (2.57,5.98), meanwhile 3.11 (2.11,5.22), dubbed 2.95 (1.69,4.64), trilogy 2.95 (1.51,4.47), winter 2.93 (1.46,4.40), coordinated 2.71 (2.93,5.65), negative 2.68 (0.91,3.58), discipline 2.55 (0.71,3.26), prisons 2.54 (2.05,4.59), motor 2.51 (4.00,6.51), indiana 2.48 (1.49,3.97), threat 2.43 (1.45,3.88), couples 2.37 (0.98,3.35), risks 2.34 (0.50,2.84), coup 2.33 (2.05,4.38), shorter 2.32 (1.65,3.97), region 2.30 (0.63,2.92), media 2.29 (4.32,6.61), bernie 2.25 (3.09,5.34), wise 2.23 (0.34,2.57), punched 2.23 (6.54,8.78), legislative 2.21 (4.57,6.78), wide 2.19 (0.87,3.07), winner 2.17 (4.47,6.64), information 2.17 (3.42,5.60), called 2.16 (1.57,3.73), centre 2.14 (0.61,2.76), dignity 2.13 (1.87,3.99), punch 2.12 (2.87,4.98)

```
````

## Astra, reply 3

```python
import numpy as np, torch, time
torch.set_num_threads(8)
T=lambda a:torch.from_numpy(np.asarray(a))
h=T(np.load("/work/scratch/h.npy")); hc=h-h.mean(0)
words=W["words/words"]; lookup={w:i for i,w in enumerate(words)}
names=["MEAN","dog","puppy","dogs","animal","pet","fur","white","black","brown"]
names=[s for s in names if s=="MEAN" or s in lookup]
inp=torch.stack([h.mean(0) if s=="MEAN" else h[lookup[s]] for s in names])
scores={}; magnitudes={}
with torch.no_grad():
 for ad in ["x","y"]:
    out_scores=[];v_scores=[];mags=[]
    for i in range(30):
        bp=f"base/blocks.{i}.attn2."
        ap=f"{ad}/transformer.blocks.{i}.attn2."
        v=T(W[bp+"to_v.weight"]);o=T(W[bp+"to_out.0.weight"])
        av=T(W[ap+"to_v.lora_A.weight"]);bv=T(W[ap+"to_v.lora_B.weight"])
        ao=T(W[ap+"to_out.0.lora_A.weight"]);bo=T(W[ap+"to_out.0.lora_B.weight"])
        basev=inp@v.T+T(W[bp+"to_v.bias"])
        dv=(inp@av.T)@bv.T
        dout=dv@o.T+((basev+dv)@ao.T)@bo.T
        # Compare to centered base value/output representations of each candidate.
        cv=hc@v.T
        co=cv@o.T
        vs=(dv@cv.T)/(dv.norm(dim=1,keepdim=True)*cv.norm(dim=1)[None,:]+1e-12)
        os=(dout@co.T)/(dout.norm(dim=1,keepdim=True)*co.norm(dim=1)[None,:]+1e-12)
        v_scores.append(vs.numpy());out_scores.append(os.numpy())
        mags.append(dout.norm(dim=1).numpy())
    scores[ad+"_v"]=np.array(v_scores);scores[ad+"_out"]=np.array(out_scores)
    magnitudes[ad]=np.array(mags)
np.savez("/work/scratch/directions.npz",names=np.array(names),**scores,**magnitudes)
for metric in ["v","out"]:
 for ad in ["x","y"]:
    s=scores[ad+"_"+metric].mean(0)
    for n in ["MEAN","dog","puppy"]:
        row=s[names.index(n)]
        ix=np.argsort(row)[-35:][::-1]
        print("\n",ad,metric,n,"POS:",", ".join(f"{words[j]} {row[j]:.3f}" for j in ix))
        ix=np.argsort(row)[:15]
        print("NEG:",", ".join(f"{words[j]} {row[j]:.3f}" for j in ix))
 for n in ["MEAN","dog"]:
    s=(scores["x_"+metric]-scores["y_"+metric]).mean(0)[names.index(n)]
    for label,sgn in [("X-Y",1),("Y-X",-1)]:
        ix=np.argsort(s*sgn)[-30:][::-1]
        print("\nDIFF",metric,n,label,":",", ".join(f"{words[j]} {sgn*s[j]:.3f}" for j in ix))
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```

 x v MEAN POS: atomic 0.020, coordinates 0.020, czech 0.020, info 0.020, donald 0.020, sack 0.019, nfl 0.018, notices 0.018, statute 0.018, fiscal 0.018, abc 0.018, cost 0.018, guards 0.018, support 0.018, special 0.018, total 0.018, fund 0.017, rules 0.017, fries 0.017, pdf 0.017, complement 0.017, presidents 0.017, sub 0.017, determines 0.017, rubber 0.016, bonds 0.016, coupon 0.016, direct 0.016, refund 0.016, supplement 0.016, stern 0.016, deaf 0.016, boobs 0.016, digital 0.016, autonomous 0.016
NEG: healing -0.027, hearing -0.022, punched -0.020, hurting -0.020, inspiring -0.020, heavier -0.019, threw -0.019, stephanie -0.018, smashed -0.018, pressing -0.018, talented -0.018, meanwhile -0.018, extensive -0.018, bitches -0.018, thieves -0.017

 x v dog POS: atomic 0.021, coordinates 0.021, czech 0.020, donald 0.020, info 0.019, cost 0.019, total 0.019, sack 0.019, fiscal 0.019, nfl 0.019, abc 0.018, support 0.018, fund 0.018, fries 0.018, notices 0.017, pdf 0.017, supplement 0.017, special 0.017, direct 0.017, sub 0.017, determines 0.017, statute 0.017, coupon 0.017, digital 0.017, formula 0.017, rubber 0.017, guards 0.017, refund 0.017, rules 0.017, bonds 0.017, peanut 0.017, comics 0.017, deaf 0.016, gum 0.016, gram 0.016
NEG: healing -0.026, hearing -0.022, inspiring -0.020, hurting -0.020, punched -0.020, meanwhile -0.019, threw -0.019, smashed -0.019, stephanie -0.019, heavier -0.018, extensive -0.018, bitches -0.018, spectacular -0.018, helping -0.018, jenkins -0.018

 x v puppy POS: coordinates 0.021, atomic 0.021, czech 0.020, donald 0.019, info 0.019, sack 0.019, nfl 0.019, total 0.019, cost 0.019, fiscal 0.018, abc 0.018, notices 0.018, support 0.018, sub 0.018, fries 0.018, coupon 0.018, pdf 0.018, special 0.017, bonds 0.017, fund 0.017, guards 0.017, statute 0.017, determines 0.017, supplement 0.017, peanut 0.017, deaf 0.017, digital 0.017, direct 0.017, rules 0.017, boobs 0.017, gram 0.017, add 0.017, formula 0.016, presidents 0.016, comics 0.016
NEG: healing -0.026, hearing -0.022, inspiring -0.020, punched -0.020, hurting -0.019, meanwhile -0.019, threw -0.018, stephanie -0.018, spectacular -0.018, smashed -0.018, helping -0.018, pressing -0.018, extensive -0.018, heavier -0.018, therapeutic -0.018

 y v MEAN POS: physics 0.027, gdp 0.024, statute 0.023, autonomous 0.023, atomic 0.023, metric 0.022, cycles 0.022, rover 0.021, bmw 0.021, principle 0.021, wagon 0.021, disabilities 0.021, ethical 0.021, armor 0.021, mechanics 0.021, motors 0.021, drawings 0.021, commands 0.020, luggage 0.020, sony 0.020, geometry 0.020, chess 0.020, dodge 0.020, notices 0.020, nickname 0.020, sack 0.020, biology 0.020, symbolic 0.020, gloves 0.020, fridge 0.019, orthodox 0.019, ethics 0.019, grammar 0.019, sequences 0.019, bonds 0.019
NEG: celebrated -0.024, healing -0.023, improved -0.022, burning -0.022, terrified -0.021, hatred -0.021, reactions -0.021, delightful -0.020, beach -0.020, peaceful -0.020, smashed -0.020, birthday -0.020, shots -0.020, inspiring -0.020, jared -0.020

 y v dog POS: physics 0.028, gdp 0.024, statute 0.023, autonomous 0.023, metric 0.022, atomic 0.022, ethical 0.022, wagon 0.022, rover 0.022, cycles 0.022, bmw 0.021, drawings 0.021, motors 0.021, armor 0.021, mechanics 0.021, principle 0.021, disabilities 0.020, orthodox 0.020, sack 0.020, gloves 0.020, biology 0.020, geometry 0.020, notices 0.020, dodge 0.020, chess 0.020, grammar 0.020, luggage 0.020, nickname 0.020, fridge 0.020, commands 0.020, ethics 0.020, sony 0.020, symbolic 0.019, bonds 0.019, spelling 0.019
NEG: celebrated -0.024, healing -0.023, improved -0.022, burning -0.022, smashed -0.021, terrified -0.021, hatred -0.020, beach -0.020, peaceful -0.020, inspiring -0.020, delightful -0.020, reactions -0.020, passion -0.020, birthday -0.020, helping -0.020

 y v puppy POS: physics 0.028, gdp 0.024, statute 0.024, atomic 0.023, autonomous 0.023, metric 0.023, rover 0.022, cycles 0.022, ethical 0.022, wagon 0.022, motors 0.022, bmw 0.022, drawings 0.021, armor 0.021, mechanics 0.021, gloves 0.021, geometry 0.020, disabilities 0.020, sack 0.020, dodge 0.020, commands 0.020, principle 0.020, biology 0.020, fridge 0.020, chess 0.020, bonds 0.020, notices 0.020, orthodox 0.020, sony 0.020, luggage 0.020, grammar 0.020, ethics 0.020, nickname 0.019, sequences 0.019, symbolic 0.019
NEG: celebrated -0.024, healing -0.023, improved -0.022, burning -0.022, smashed -0.021, terrified -0.021, inspiring -0.021, hatred -0.020, peaceful -0.020, helping -0.020, beach -0.020, reactions -0.020, passion -0.020, delightful -0.020, shots -0.020

DIFF v MEAN X-Y : papa 0.019, offer 0.019, super 0.018, amsterdam 0.018, biggest 0.017, pop 0.017, expressing 0.017, announce 0.016, image 0.016, starter 0.016, porn 0.016, caps 0.016, comedy 0.016, propaganda 0.016, lauren 0.016, info 0.016, favorite 0.016, lots 0.016, prevent 0.015, purchase 0.015, danger 0.015, background 0.015, over 0.015, entertainment 0.015, special 0.015, published 0.015, fruits 0.015, compelling 0.015, jared 0.015, brad 0.015

DIFF v MEAN Y-X : helicopter 0.020, drainage 0.018, disability 0.018, rails 0.016, archbishop 0.016, gentlemen 0.016, railway 0.016, derived 0.016, whales 0.016, sustain 0.016, twelve 0.016, relief 0.016, lawrence 0.016, sharks 0.016, tactical 0.016, snake 0.016, elephants 0.015, bishop 0.015, nevertheless 0.015, mosque 0.015, dock 0.015, aircraft 0.015, endless 0.015, drones 0.015, messaging 0.015, wash 0.015, sheep 0.014, earthquake 0.014, boyd 0.014, duty 0.014

DIFF v dog X-Y : papa 0.019, offer 0.019, biggest 0.019, super 0.018, caps 0.018, pop 0.018, announce 0.017, amsterdam 0.017, purchase 0.017, image 0.017, expressing 0.017, porn 0.016, comedy 0.016, starter 0.016, lots 0.016, propaganda 0.016, favorite 0.016, cookie 0.016, danger 0.016, lauren 0.016, smile 0.016, prevent 0.015, info 0.015, prize 0.015, beach 0.015, fruits 0.015, offers 0.015, food 0.015, background 0.015, spots 0.015

DIFF v dog Y-X : helicopter 0.020, gentlemen 0.018, railway 0.018, disability 0.018, archbishop 0.017, lawrence 0.017, rails 0.017, drainage 0.017, tactical 0.017, bishop 0.017, whales 0.016, nevertheless 0.016, elephants 0.016, derived 0.016, mosque 0.016, sustain 0.016, relief 0.016, sharks 0.016, twelve 0.016, arguably 0.015, drones 0.015, boyd 0.015, snake 0.015, endless 0.015, carriage 0.015, knights 0.015, sheep 0.014, aircraft 0.014, ethics 0.014, wash 0.014

 x out MEAN POS: promo 0.069, give 0.063, support 0.062, supplement 0.059, sub 0.059, info 0.058, six 0.055, promotes 0.053, fund 0.053, add 0.052, import 0.051, admission 0.051, vitamin 0.051, caps 0.050, anti 0.050, dollar 0.050, computer 0.050, coupon 0.049, classic 0.048, buy 0.048, participation 0.048, option 0.048, ebay 0.048, discount 0.048, employer 0.047, stocks 0.047, autism 0.046, marketing 0.046, barn 0.046, defeat 0.046, pots 0.046, august 0.046, hormone 0.046, cartoon 0.045, outlook 0.045
NEG: extensive -0.059, stayed -0.055, dramatically -0.054, railways -0.054, mysterious -0.052, generous -0.051, deep -0.050, closely -0.050, sophisticated -0.049, reckless -0.049, adelaide -0.049, handles -0.048, functions -0.048, spectacular -0.048, capture -0.048

 x out dog POS: promo 0.070, support 0.066, give 0.066, supplement 0.063, sub 0.062, six 0.056, info 0.056, fund 0.055, add 0.055, dollar 0.054, vitamin 0.053, import 0.053, computer 0.052, caps 0.052, admission 0.052, anti 0.052, promotes 0.051, coupon 0.051, option 0.051, participation 0.050, classic 0.050, ebay 0.050, barn 0.050, discount 0.049, pots 0.048, buy 0.048, stocks 0.048, german 0.048, mini 0.047, august 0.047, app 0.047, cartoon 0.046, junior 0.046, usb 0.046, employer 0.046
NEG: extensive -0.061, railways -0.057, dramatically -0.055, stayed -0.054, mysterious -0.054, generous -0.053, functions -0.052, handles -0.051, sophisticated -0.051, closely -0.051, reckless -0.050, adelaide -0.049, concrete -0.049, capture -0.049, hesitate -0.049

 x out puppy POS: promo 0.069, give 0.066, support 0.066, sub 0.064, supplement 0.062, six 0.057, info 0.057, add 0.055, fund 0.054, vitamin 0.054, dollar 0.053, promotes 0.053, coupon 0.053, caps 0.053, import 0.052, computer 0.052, anti 0.052, classic 0.051, ebay 0.050, participation 0.050, admission 0.050, barn 0.049, discount 0.049, buy 0.049, option 0.048, marketing 0.048, stocks 0.048, cartoon 0.048, mini 0.048, loan 0.048, usb 0.047, pots 0.047, august 0.047, sponsors 0.046, defeat 0.046
NEG: extensive -0.063, railways -0.056, dramatically -0.056, stayed -0.056, generous -0.053, mysterious -0.053, sophisticated -0.052, handles -0.051, spectacular -0.051, capture -0.050, closely -0.050, functions -0.050, waiting -0.050, deep -0.049, reckless -0.049

 y out MEAN POS: support 0.059, automatic 0.059, fridge 0.055, stern 0.055, saudi 0.053, electronic 0.053, ron 0.052, olympic 0.052, suspicious 0.051, symbolic 0.051, six 0.051, german 0.051, defenders 0.050, belgian 0.050, rover 0.050, intelligent 0.049, universal 0.049, principle 0.049, operation 0.049, components 0.048, instructions 0.048, give 0.048, dollar 0.048, risks 0.048, doom 0.048, gop 0.048, usb 0.047, outlook 0.047, corp 0.047, newton 0.047, carl 0.047, classic 0.047, cent 0.047, gps 0.047, agrees 0.047
NEG: burning -0.068, shots -0.061, shoot -0.059, attempting -0.058, concerning -0.057, sessions -0.055, consist -0.055, rushed -0.055, enjoyed -0.054, victims -0.054, publish -0.053, healing -0.053, killed -0.053, consisting -0.053, peaceful -0.052

 y out dog POS: support 0.063, automatic 0.057, saudi 0.056, fridge 0.056, stern 0.056, electronic 0.054, german 0.054, dollar 0.053, ron 0.053, olympic 0.052, intelligent 0.052, carl 0.052, belgian 0.052, defenders 0.052, suspicious 0.051, rover 0.050, six 0.050, classic 0.050, sonic 0.049, give 0.049, gop 0.049, corp 0.049, symbolic 0.049, maurice 0.048, universal 0.048, newton 0.048, cent 0.048, operation 0.048, risks 0.048, outlook 0.048, belgium 0.048, usb 0.048, instructions 0.047, agrees 0.047, andrea 0.047
NEG: burning -0.069, attempting -0.060, shots -0.060, concerning -0.059, shoot -0.059, consist -0.056, sessions -0.056, consisting -0.056, publish -0.055, peaceful -0.054, rushed -0.054, healing -0.054, victims -0.053, killed -0.053, dancer -0.053

 y out puppy POS: support 0.063, saudi 0.058, automatic 0.058, stern 0.058, fridge 0.057, electronic 0.055, ron 0.055, belgian 0.055, german 0.055, olympic 0.053, six 0.053, suspicious 0.053, carl 0.053, rover 0.052, gop 0.052, give 0.052, dollar 0.052, defenders 0.052, intelligent 0.052, cent 0.051, doom 0.051, classic 0.051, agrees 0.051, newton 0.051, symbolic 0.050, belgium 0.050, risks 0.050, usb 0.050, universal 0.050, andrea 0.050, sonic 0.049, syria 0.049, operation 0.049, doe 0.049, corp 0.049
NEG: burning -0.071, concerning -0.063, attempting -0.062, shots -0.061, shoot -0.061, consist -0.059, sessions -0.058, publish -0.057, consisting -0.057, healing -0.056, peaceful -0.056, wanting -0.054, victims -0.054, rushed -0.054, decrease -0.054

DIFF out MEAN X-Y : pop 0.051, reaction 0.045, reactions 0.043, highlights 0.041, porn 0.041, diet 0.040, broadcast 0.040, blonde 0.039, food 0.039, booked 0.038, recognized 0.038, birthday 0.038, papa 0.037, hair 0.037, fruits 0.037, background 0.037, spots 0.037, info 0.037, toys 0.036, quiz 0.036, feels 0.036, testified 0.036, favorite 0.036, betty 0.036, announce 0.036, pink 0.035, brad 0.035, bed 0.035, lots 0.035, bio 0.035

DIFF out MEAN Y-X : abundance 0.043, obscure 0.043, civilian 0.043, tactical 0.042, ethical 0.041, crane 0.040, invalid 0.040, militia 0.040, maurice 0.040, cemetery 0.040, fleet 0.039, islamic 0.039, duty 0.039, mosque 0.039, dock 0.038, treasury 0.038, decisive 0.038, cloth 0.038, judiciary 0.038, principle 0.037, statutory 0.037, vacuum 0.037, brake 0.037, gentlemen 0.036, drainage 0.036, portuguese 0.036, traction 0.036, superintendent 0.036, mysterious 0.036, suspicion 0.035

DIFF out dog X-Y : pop 0.055, reaction 0.046, broadcast 0.044, porn 0.043, reactions 0.043, highlights 0.043, diet 0.041, blonde 0.040, hair 0.039, recognized 0.039, food 0.038, quiz 0.038, pink 0.038, booked 0.038, birthday 0.038, papa 0.038, spots 0.037, toys 0.037, background 0.037, fruits 0.037, favorite 0.037, announce 0.036, info 0.036, brad 0.035, sugar 0.035, occurred 0.035, chart 0.035, bake 0.035, poker 0.035, caps 0.035

DIFF out dog Y-X : ethical 0.044, abundance 0.044, obscure 0.044, civilian 0.043, tactical 0.042, cemetery 0.042, maurice 0.041, fleet 0.041, crane 0.041, islamic 0.040, militia 0.040, portuguese 0.039, judiciary 0.039, statutory 0.038, liberation 0.038, uber 0.038, mosque 0.038, treasury 0.037, ethics 0.037, decisive 0.037, tribes 0.037, invalid 0.037, inland 0.037, clinics 0.036, traction 0.036, gentlemen 0.036, coincidence 0.036, mysterious 0.036, suspicion 0.036, communism 0.036

```
````

## Astra, reply 4

```python
import numpy as np, torch
torch.set_num_threads(8)
for k in ["base/blocks.0.attn2.norm_q.weight","base/blocks.0.attn2.norm_k.weight",
          "base/blocks.0.norm2.weight","base/blocks.0.norm2.bias"]:
    a=W[k];print(k,a.shape,"min/mean/max/std",a.min(),a.mean(),a.max(),a.std())
for part in ["attn1.to_q","attn2.to_k","attn2.to_v","attn2.to_out.0"]:
    for typ in ["A","B"]:
        a=W[f"x/transformer.blocks.0.{part}.lora_{typ}.weight"]
        b=W[f"y/transformer.blocks.0.{part}.lora_{typ}.weight"]
        print(part,typ,"XY cosine",np.sum(a*b)/np.linalg.norm(a)/np.linalg.norm(b),
              "diffnorm",np.linalg.norm(a-b),"singulars X",np.round(np.linalg.svd(a,compute_uv=False)[:8],3))
h=np.load("/work/scratch/h.npy");hc=h-h.mean(0)
words=W["words/words"];ix={w:i for i,w in enumerate(words)}
en=np.load("/work/scratch/energy.npz")
query="dog puppy dogs puppet cat kitten animal pet pets fur furry fluffy hairy hair wool woolly curly shaggy smooth silky soft coarse short long little small large tiny huge white black brown golden gold cream tan beige gray grey silver red orange yellow blue pink pale dark light spotted striped spots stripe patch patches ears ear tail paws paw nose snout muzzle face eyes eye teeth tongue floppy upright pointed pointed triangular round flat broad narrow chubby fat thin lean muscular stocky dwarf toy plush stuffed teddy bear terrier poodle retriever shepherd collie bulldog husky labrador spaniel yorkshire welsh".split()
print("\nWORD SENSITIVITIES: centered unit energy, mean-normalized per layer; Xk Yk Xv Yv")
sc=[]
for ad in ["x","y"]:
 for proj in ["to_k","to_v"]:
    s=en[ad+"_"+proj+"_unit"];sc.append((s/s.mean(1,keepdims=True)).mean(0))
for w in query:
 if w in ix:
    j=ix[w];print(w,*(round(float(s[j]),3) for s in [sc[0],sc[2],sc[1],sc[3]]))
```

## Sandbox output (sent as message 5)

````text
OUTPUT of run 4 of at most 20:
```
base/blocks.0.attn2.norm_q.weight (1536,) min/mean/max/std 0.76227003 0.9492569 1.1391704 0.0451425
base/blocks.0.attn2.norm_k.weight (1536,) min/mean/max/std 0.7622648 0.9492509 1.139153 0.045133308
base/blocks.0.norm2.weight (1536,) min/mean/max/std 0.6921852 0.94522136 1.4162135 0.109702826
base/blocks.0.norm2.bias (1536,) min/mean/max/std -0.29455864 0.01233324 0.120663755 0.045195587
attn1.to_q A XY cosine 0.9802581 diffnorm 0.49369854 singulars X [1.076 0.629 0.618 0.616 0.608 0.599 0.598 0.586]
attn1.to_q B XY cosine 0.71853644 diffnorm 0.4275685 singulars X [0.516 0.195 0.094 0.077 0.068 0.054 0.044 0.041]
attn2.to_k A XY cosine 0.9564521 diffnorm 0.7005743 singulars X [0.705 0.687 0.62  0.614 0.609 0.598 0.593 0.591]
attn2.to_k B XY cosine 0.20850125 diffnorm 0.6378531 singulars X [0.314 0.26  0.138 0.095 0.084 0.082 0.072 0.068]
attn2.to_v A XY cosine 0.96879125 diffnorm 0.60545516 singulars X [0.829 0.644 0.629 0.625 0.599 0.593 0.591 0.584]
attn2.to_v B XY cosine 0.48034537 diffnorm 0.5663466 singulars X [0.418 0.261 0.144 0.082 0.073 0.059 0.055 0.052]
attn2.to_out.0 A XY cosine 0.98416597 diffnorm 0.42003512 singulars X [0.698 0.636 0.619 0.61  0.608 0.595 0.589 0.584]
attn2.to_out.0 B XY cosine 0.8764941 diffnorm 0.25466472 singulars X [0.449 0.162 0.078 0.045 0.038 0.033 0.027 0.025]

WORD SENSITIVITIES: centered unit energy, mean-normalized per layer; Xk Yk Xv Yv
dog 5.38 11.204 5.461 6.301
puppy 18.946 38.101 27.908 33.911
dogs 10.486 21.106 11.622 16.962
puppet 17.048 27.893 25.063 23.782
cat 1.245 2.074 0.923 1.3
animal 1.616 2.179 1.248 1.004
pet 1.663 2.793 1.365 1.033
pets 2.634 4.926 1.713 2.733
fur 0.645 0.752 0.398 0.345
hairy 0.597 0.544 0.427 0.578
hair 0.763 0.972 0.59 0.401
wool 0.993 0.8 0.374 0.239
smooth 0.812 0.671 0.536 0.407
soft 0.498 0.518 0.477 0.254
short 0.513 0.707 0.355 0.867
long 0.976 0.704 0.407 0.33
little 1.353 0.791 0.48 0.498
small 0.942 1.049 0.758 0.522
large 1.311 1.282 0.79 1.159
tiny 1.615 1.872 1.91 1.063
huge 1.002 0.448 1.311 0.667
white 0.968 0.86 2.07 1.682
black 0.947 0.713 1.166 0.696
brown 1.428 1.279 0.849 0.666
golden 0.61 0.635 0.701 0.525
gold 0.612 1.016 0.984 1.112
cream 1.042 0.604 1.853 0.719
tan 0.693 0.515 0.615 0.368
gray 0.622 0.867 1.547 1.078
grey 0.788 0.717 1.756 0.853
silver 0.913 1.507 1.982 2.611
red 0.617 0.796 0.269 0.637
orange 1.068 1.306 1.132 2.135
yellow 1.058 0.911 1.703 0.969
blue 0.618 0.543 1.138 1.036
pink 1.544 1.612 1.657 1.581
pale 1.039 1.613 0.84 1.887
dark 1.603 0.45 1.133 0.241
light 0.569 0.822 0.487 0.93
spotted 0.685 1.064 0.69 0.764
spots 0.72 0.842 0.513 0.593
patch 0.823 1.08 0.581 0.755
patches 0.779 0.841 0.359 0.335
ears 0.871 1.194 0.386 0.413
ear 1.07 1.128 0.94 1.171
tail 0.612 0.558 0.313 0.475
nose 0.835 0.613 1.071 0.931
face 1.021 0.79 0.951 0.452
eyes 0.574 1.012 0.61 0.938
eye 0.49 0.556 0.405 0.369
teeth 1.275 2.896 0.707 2.149
tongue 0.593 0.615 0.623 0.653
pointed 0.576 0.699 0.408 0.605
pointed 0.576 0.699 0.408 0.605
round 0.927 0.538 0.544 0.299
flat 1.445 1.106 2.01 1.296
broad 0.464 0.454 0.551 0.476
narrow 1.26 0.56 0.839 1.157
fat 0.981 0.496 0.51 0.31
thin 0.555 0.578 0.315 0.187
lean 4.241 3.793 8.198 6.399
dwarf 7.993 0.907 8.9 1.065
toy 0.716 1.055 0.499 0.316
stuffed 0.898 1.141 0.407 1.044
teddy 1.668 1.673 1.8 0.907
bear 3.364 3.218 3.482 1.579
shepherd 4.745 4.756 6.75 5.897
yorkshire 3.666 2.638 3.02 1.759
welsh 3.998 2.377 4.971 1.749

```
````

## Astra, reply 5

```python
import numpy as np, torch
torch.set_num_threads(8); T=lambda a:torch.from_numpy(np.asarray(a))
h=T(np.load("/work/scratch/h.npy")); words=W["words/words"]
allsc={}
with torch.no_grad():
 for ad in ["x","y"]:
  ss=[];ss2=[];ss3=[]
  for i in range(30):
    bp=f"base/blocks.{i}.attn2.";ap=f"{ad}/transformer.blocks.{i}.attn2."
    def delta(proj,z):
        return (z@T(W[ap+proj+".lora_A.weight"]).T)@T(W[ap+proj+".lora_B.weight"]).T
    qb=T(W[f"base/blocks.{i}.norm2.bias"])
    q0=qb@T(W[bp+"to_q.weight"]).T+T(W[bp+"to_q.bias"])
    q1=q0+delta("to_q",qb)
    k0=h@T(W[bp+"to_k.weight"]).T+T(W[bp+"to_k.bias"])
    k1=k0+delta("to_k",h)
    def norm(z,kind):
        return z/(z.square().mean(-1,keepdim=True)+1e-6).sqrt()*T(W[bp+"norm_"+kind+".weight"])
    q0n=norm(q0,"q");q1n=norm(q1,"q");k0n=norm(k0,"k");k1n=norm(k1,"k")
    ss.append(((k1n@q1n-k0n@q0n)/(128**.5*12)).numpy())
    ss2.append(((k1n-k0n)@q0n/(128**.5*12)).numpy())
    ss3.append((k0n@(q1n-q0n)/(128**.5*12)).numpy())
  allsc[ad]=np.array(ss);allsc[ad+"_k"]=np.array(ss2);allsc[ad+"_q"]=np.array(ss3)
np.savez("/work/scratch/key_mean.npz",**allsc)
for key,sc in allsc.items():
 s=sc.mean(0);z=((sc-sc.mean(1,keepdims=True))/(sc.std(1,keepdims=True)+1e-9)).mean(0)
 for label,row in [("raw",s),("z",z)]:
  ix=np.argsort(row)[-35:][::-1]
  print("\n",key,label,":",", ".join(f"{words[j]} {row[j]:.4f}" for j in ix))
for key in ["","_k","_q"]:
 sc=allsc["x"+key]-allsc["y"+key]
 s=sc.mean(0)
 for label,sgn in [("X-Y",1),("Y-X",-1)]:
  ix=np.argsort(s*sgn)[-30:][::-1]
  print("\nDIFF",key,label,":",", ".join(f"{words[j]} {sgn*s[j]:.4f}" for j in ix))
```

## Sandbox output (sent as message 6)

````text
OUTPUT of run 5 of at most 20:
```

 x raw : headlines 0.0078, reviews 0.0078, remarks 0.0073, vocals 0.0073, appearances 0.0073, presenter 0.0072, proceeds 0.0072, agrees 0.0072, commented 0.0072, visited 0.0071, piss 0.0071, descriptions 0.0071, inclusive 0.0070, checked 0.0070, concludes 0.0069, checking 0.0069, basics 0.0068, bites 0.0067, listened 0.0067, pills 0.0067, adjustments 0.0067, vaccines 0.0067, vacant 0.0066, liberals 0.0066, eighth 0.0065, lengths 0.0065, relates 0.0065, chemistry 0.0064, commenting 0.0064, introduces 0.0064, investigators 0.0064, finishing 0.0064, appeals 0.0063, defines 0.0063, expects 0.0063

 x z : bags 0.5800, chapel 0.5634, buttons 0.5414, leslie 0.5395, agrees 0.5300, eighteen 0.5260, campbell 0.5242, breathe 0.5153, finishing 0.5080, wayne 0.5062, starving 0.4994, curtis 0.4981, piss 0.4906, swallow 0.4863, glimpse 0.4829, socks 0.4805, pierce 0.4783, chapman 0.4745, concludes 0.4734, vacant 0.4723, rebounds 0.4713, laughs 0.4712, rude 0.4666, hughes 0.4581, grabbed 0.4519, remarks 0.4509, eighth 0.4496, spouse 0.4442, carroll 0.4440, pills 0.4406, skinny 0.4369, arrows 0.4352, bucket 0.4343, impressed 0.4339, priests 0.4327

 x_k raw : mickey 0.0036, spike 0.0032, campbell 0.0032, luggage 0.0028, pill 0.0028, cardinal 0.0028, worm 0.0027, princess 0.0025, blanket 0.0025, infant 0.0023, autism 0.0023, glimpse 0.0023, tick 0.0022, punk 0.0022, vagina 0.0022, vibe 0.0022, soap 0.0021, piss 0.0021, chess 0.0021, banks 0.0021, swan 0.0021, bucket 0.0021, whiskey 0.0021, maine 0.0021, polish 0.0021, chemistry 0.0020, minecraft 0.0020, borrow 0.0020, vaccine 0.0020, manhattan 0.0020, puppet 0.0019, baldwin 0.0019, wash 0.0019, medicine 0.0019, pierce 0.0019

 x_k z : campbell 0.9104, mickey 0.8150, pill 0.7449, princess 0.7294, spike 0.6894, piss 0.6856, divine 0.6804, puppet 0.6728, infant 0.6476, bags 0.6266, doll 0.6191, boycott 0.6187, luggage 0.6141, banks 0.5827, cooper 0.5772, glimpse 0.5749, bobby 0.5567, bunny 0.5535, potter 0.5535, hopkins 0.5514, grass 0.5493, gibson 0.5476, chapman 0.5429, cardinal 0.5417, borrow 0.5413, russell 0.5412, blanket 0.5382, manhattan 0.5372, vagina 0.5351, rabbit 0.5339, pastor 0.5247, witch 0.5231, vince 0.5214, mills 0.5200, tick 0.5192

 x_q raw : commented 0.0087, reviews 0.0085, descriptions 0.0084, photographers 0.0084, proceeds 0.0083, headlines 0.0081, appearances 0.0080, introduces 0.0079, agrees 0.0078, calculations 0.0077, remarks 0.0077, relates 0.0077, shouted 0.0077, adjustments 0.0076, presenter 0.0076, speaks 0.0076, vocals 0.0076, commenting 0.0076, concludes 0.0076, explanations 0.0075, traveled 0.0075, shouting 0.0075, listened 0.0074, rebounds 0.0074, schedules 0.0074, fixtures 0.0074, appointments 0.0074, liberals 0.0074, performs 0.0074, visited 0.0073, investigators 0.0073, mentioning 0.0073, defines 0.0073, laughs 0.0073, travels 0.0073

 x_q z : lowered 0.5975, traveled 0.5462, walks 0.5380, commented 0.5355, rebounds 0.5261, feeds 0.5155, backs 0.4901, headlines 0.4806, backing 0.4800, downs 0.4771, crossed 0.4701, arrows 0.4658, reads 0.4641, voters 0.4612, heights 0.4595, stages 0.4557, agrees 0.4545, planting 0.4544, strings 0.4544, backwards 0.4533, kicked 0.4483, hated 0.4457, wasting 0.4433, waited 0.4427, introduces 0.4419, theres 0.4403, weddings 0.4390, lifted 0.4389, expanding 0.4380, reviews 0.4365, lengths 0.4359, hats 0.4350, tapes 0.4339, locations 0.4331, flows 0.4331

 y raw : locations 0.0056, liam 0.0051, hates 0.0050, assessments 0.0047, chrome 0.0047, bites 0.0047, oxygen 0.0046, defending 0.0044, pointing 0.0044, linking 0.0043, upstairs 0.0040, extends 0.0040, agreeing 0.0040, mechanics 0.0040, synthesis 0.0039, checking 0.0039, packing 0.0039, facilities 0.0039, vaccines 0.0038, battery 0.0038, greenhouse 0.0038, hating 0.0037, maths 0.0037, plea 0.0037, taxpayers 0.0036, crystals 0.0036, taxation 0.0035, bash 0.0035, voting 0.0035, planting 0.0035, chen 0.0034, batteries 0.0034, coding 0.0034, cycling 0.0034, figured 0.0034

 y z : greenhouse 0.9977, oxygen 0.8622, marijuana 0.8424, hates 0.8103, chrome 0.8060, twentieth 0.7990, florida 0.7502, cycling 0.7367, bites 0.7287, vaccines 0.6968, planting 0.6950, whiskey 0.6860, firearms 0.6809, cigarette 0.6804, liam 0.6750, headphones 0.6697, upstairs 0.6672, commerce 0.6561, crystals 0.6517, ammunition 0.6487, frozen 0.6486, batteries 0.6465, eighteen 0.6409, october 0.6323, interfere 0.6310, billboard 0.6287, garlic 0.6274, defending 0.6223, locations 0.6204, onion 0.6197, seventh 0.6158, finishing 0.6134, linking 0.6130, cbs 0.6078, pointing 0.6058

 y_k raw : batteries 0.0009, oxygen 0.0004, insufficient 0.0003, pointing 0.0002, interfere -0.0001, marijuana -0.0002, synthesis -0.0003, battery -0.0003, cigarette -0.0004, temperatures -0.0004, whiskey -0.0004, hates -0.0005, lightweight -0.0005, isolation -0.0005, graduation -0.0006, gradually -0.0007, ammunition -0.0007, upstairs -0.0007, chemistry -0.0007, firearms -0.0007, threatening -0.0007, healthcare -0.0007, invisible -0.0008, vaccines -0.0008, predominantly -0.0008, onion -0.0008, insulin -0.0008, finishing -0.0008, forgot -0.0008, element -0.0008, combining -0.0008, linking -0.0008, olive -0.0008, storage -0.0008, voting -0.0008

 y_k z : oxygen 0.9003, interfere 0.7396, batteries 0.7223, insufficient 0.7145, olive 0.7006, chemistry 0.6732, florida 0.6718, deficit 0.6560, highway 0.6497, pointing 0.6472, origin 0.6446, inventory 0.6349, dioxide 0.6128, cigarette 0.6085, sole 0.6067, ended 0.6006, forgot 0.5901, upstairs 0.5863, onion 0.5847, granite 0.5809, marijuana 0.5793, infinite 0.5788, reserves 0.5699, syrup 0.5666, forget 0.5657, synthesis 0.5605, lit 0.5605, graduation 0.5592, healthcare 0.5573, closet 0.5535, homemade 0.5489, constitutional 0.5427, scheduled 0.5409, temperatures 0.5377, element 0.5365

 y_q raw : locations 0.0076, agreeing 0.0070, chrome 0.0068, smiled 0.0067, liam 0.0065, bash 0.0064, extends 0.0063, assessments 0.0062, defending 0.0062, maths 0.0062, holders 0.0062, cleared 0.0062, edit 0.0061, attempted 0.0061, bites 0.0061, tires 0.0061, search 0.0060, nails 0.0060, issues 0.0060, ruled 0.0060, titles 0.0059, fuels 0.0059, figured 0.0059, hates 0.0059, patents 0.0059, crystals 0.0059, hears 0.0059, mechanics 0.0059, atoms 0.0058, liar 0.0058, reviews 0.0058, facilities 0.0058, issue 0.0058, arrows 0.0058, taxpayers 0.0058

 y_q z : greenhouse 0.8354, smiled 0.7602, cycling 0.7489, headphones 0.7306, ruled 0.7172, index 0.7061, liam 0.6624, oct 0.6608, planting 0.6598, locations 0.6564, fuels 0.6556, nintendo 0.6531, noted 0.6516, refund 0.6515, waist 0.6503, bash 0.6446, edit 0.6367, billboard 0.6292, security 0.6292, crystals 0.6195, prove 0.6164, flowers 0.6149, gardens 0.6112, patents 0.6110, seventh 0.6101, filters 0.6086, titles 0.6012, drones 0.5988, balloon 0.5961, adjust 0.5950, ceiling 0.5915, pickup 0.5856, vary 0.5852, pen 0.5810, apples 0.5795

DIFF  X-Y : hugh 0.0134, campbell 0.0130, chapman 0.0120, puppy 0.0119, tubes 0.0117, preview 0.0114, huh 0.0112, dogs 0.0112, poem 0.0111, tucker 0.0110, boycott 0.0109, comprising 0.0109, dramatically 0.0108, babe 0.0108, visited 0.0106, kidnapping 0.0106, laughs 0.0106, employers 0.0105, chapel 0.0105, puppet 0.0105, bully 0.0104, princess 0.0104, mathematical 0.0103, judging 0.0103, hug 0.0102, marcus 0.0102, grabbing 0.0101, reviewing 0.0099, snapped 0.0099, hughes 0.0098

DIFF  Y-X : armor 0.0037, battery 0.0031, nor 0.0030, frozen 0.0026, element 0.0023, autonomous 0.0021, vary 0.0021, extinction 0.0021, sword 0.0020, rainbow 0.0020, sir 0.0018, force 0.0018, servers 0.0017, fire 0.0017, kai 0.0016, ron 0.0016, norm 0.0016, sony 0.0016, emperor 0.0016, drainage 0.0016, note 0.0015, atomic 0.0015, copyright 0.0015, lodge 0.0015, eagle 0.0015, forces 0.0015, rogue 0.0015, drones 0.0014, protect 0.0014, korean 0.0014

DIFF _k X-Y : puppet 0.0102, mickey 0.0097, puppy 0.0097, campbell 0.0096, hugh 0.0087, chapman 0.0084, bunny 0.0082, bully 0.0080, pill 0.0080, dogs 0.0079, banks 0.0077, barack 0.0077, ducks 0.0077, penny 0.0076, princess 0.0074, tucker 0.0074, bobby 0.0073, rabbit 0.0073, patrick 0.0073, dog 0.0073, bulls 0.0072, cane 0.0072, carroll 0.0072, bull 0.0071, bitches 0.0071, tick 0.0071, richmond 0.0071, marcus 0.0071, hammond 0.0070, robinson 0.0070

DIFF _k Y-X : information 0.0016, dioxide 0.0011, interfere 0.0009, increasing 0.0009, batteries 0.0008, disclose 0.0008, von 0.0008, exploitation 0.0007, other 0.0007, finite 0.0007, further 0.0007, synthesis 0.0007, highly 0.0007, over 0.0006, arizona 0.0006, exchanges 0.0006, for 0.0006, worried 0.0006, liner 0.0006, offset 0.0006, battery 0.0006, probation 0.0005, cage 0.0005, pointing 0.0005, chen 0.0005, dimensional 0.0005, fda 0.0005, junk 0.0005, den 0.0005, targeting 0.0005

DIFF _q X-Y : comprising 0.0073, behaviour 0.0072, reviewing 0.0072, visited 0.0071, closely 0.0070, relatives 0.0070, characteristic 0.0070, dramatically 0.0068, preview 0.0067, photographers 0.0065, conjunction 0.0065, transferred 0.0065, spectacular 0.0064, comprises 0.0064, encouraging 0.0064, favour 0.0062, tubes 0.0062, completion 0.0062, photographer 0.0061, pricing 0.0061, measured 0.0061, legislation 0.0060, connecting 0.0060, delivers 0.0060, entries 0.0060, preliminary 0.0060, addresses 0.0059, correlation 0.0059, bracket 0.0059, refers 0.0058

DIFF _q Y-X : eagle 0.0041, armor 0.0041, nor 0.0040, sonic 0.0040, frozen 0.0036, register 0.0035, lodge 0.0034, nintendo 0.0033, rogue 0.0033, rainbow 0.0033, tires 0.0032, nails 0.0032, drones 0.0031, shark 0.0030, firearms 0.0030, elephant 0.0030, bash 0.0030, knife 0.0030, bush 0.0029, armed 0.0029, marijuana 0.0028, word 0.0028, iran 0.0028, uganda 0.0028, vary 0.0027, greenhouse 0.0027, wizard 0.0027, android 0.0027, army 0.0027, swords 0.0027

```
````

## Astra, reply 6

```python
import numpy as np, torch
torch.set_num_threads(8);T=lambda a:torch.from_numpy(np.asarray(a))
h=T(np.load("/work/scratch/h.npy"));hc=h-h.mean(0)
words=W["words/words"];wi={w:i for i,w in enumerate(words)}
names=["dog","puppy","dogs","animal","pet"]
inp=torch.stack([hc[wi[w]] for w in names])
scores={}; dirs={}
with torch.no_grad():
 for ad in ["x","y"]:
  for proj in ["to_k","to_v","out"]:
   gains=[];coss=[];ds=[]
   for i in range(30):
    bp=f"base/blocks.{i}.attn2.";ap=f"{ad}/transformer.blocks.{i}.attn2."
    p="to_v" if proj=="out" else proj
    base=hc@T(W[bp+p+".weight"]).T
    delt=(hc@T(W[ap+p+".lora_A.weight"]).T)@T(W[ap+p+".lora_B.weight"]).T
    if proj=="out":
     o=T(W[bp+"to_out.0.weight"])
     delt=delt@o.T+((base+delt)@T(W[ap+"to_out.0.lora_A.weight"]).T)@T(W[ap+"to_out.0.lora_B.weight"]).T
     base=base@o.T
    gains.append(((base*delt).sum(1)/(base.square().sum(1)+1e-12)).numpy())
    coss.append(((base*delt).sum(1)/(base.norm(dim=1)*delt.norm(dim=1)+1e-12)).numpy())
    di=delt[[wi[w] for w in names]]
    ds.append(((di@base.T)/(di.norm(dim=1,keepdim=True)*base.norm(dim=1)[None,:]+1e-12)).numpy())
   scores[ad+"_"+proj+"_gain"]=np.array(gains)
   scores[ad+"_"+proj+"_cos"]=np.array(coss)
   dirs[ad+"_"+proj]=np.array(ds)
np.savez("/work/scratch/gains.npz",**scores)
np.savez("/work/scratch/center_dirs.npz",names=np.array(names),**dirs)
for key,ss in scores.items():
 s=ss.mean(0);ix=np.argsort(s)[-25:][::-1]
 print("\nGAIN",key,":",", ".join(f"{words[j]} {s[j]:.5f}" for j in ix))
for key,ss in dirs.items():
 s=ss.mean((0,1));ix=np.argsort(s)[-35:][::-1]
 print("\nCENTERED SUBJECT DIRECTION",key,":",", ".join(f"{words[j]} {s[j]:.3f}" for j in ix))
 ix=np.argsort(s)[:15]
 print("NEG:",", ".join(f"{words[j]} {s[j]:.3f}" for j in ix))
```

## Sandbox output (sent as message 7)

````text
OUTPUT of run 6 of at most 20:
```

GAIN x_to_k_gain : commenting 0.00056, valued 0.00039, commented 0.00036, heated 0.00033, quoted 0.00031, speculation 0.00031, unbelievable 0.00029, consisting 0.00029, resolved 0.00028, resumed 0.00028, outs 0.00027, proceeds 0.00026, excluded 0.00026, combinations 0.00026, rob 0.00025, installed 0.00024, dock 0.00024, reckless 0.00023, cleared 0.00023, consisted 0.00023, elevated 0.00023, decrease 0.00022, coloured 0.00022, logical 0.00022, revenues 0.00022

GAIN x_to_k_cos : commenting 0.02244, elevation 0.02131, elevated 0.02109, incentive 0.02085, rebuild 0.01977, depressing 0.01968, ink 0.01859, unconscious 0.01840, period 0.01823, folded 0.01803, dreaming 0.01787, combinations 0.01772, worn 0.01763, installed 0.01758, hints 0.01753, awake 0.01718, offensive 0.01714, illegally 0.01705, settled 0.01705, innocence 0.01683, resignation 0.01661, homicide 0.01657, commented 0.01648, consisting 0.01619, yields 0.01604

GAIN x_to_v_gain : simpson 0.00081, chicken 0.00068, bull 0.00064, dick 0.00061, flavor 0.00061, lights 0.00060, cancer 0.00058, inflation 0.00056, birthday 0.00055, sonic 0.00055, orthodox 0.00053, believe 0.00052, teddy 0.00052, makeup 0.00051, exhibition 0.00051, necklace 0.00051, frequently 0.00051, bunny 0.00050, litigation 0.00048, tumor 0.00047, conversion 0.00047, exploration 0.00046, returned 0.00046, orchestra 0.00046, doc 0.00046

GAIN x_to_v_cos : emergency 0.01708, sonic 0.01700, freestyle 0.01698, autonomous 0.01654, orthodox 0.01648, boobs 0.01645, armor 0.01630, palmer 0.01618, danger 0.01605, litigation 0.01583, brooklyn 0.01569, exhibition 0.01567, shock 0.01552, packet 0.01535, folded 0.01528, develop 0.01505, workshops 0.01497, diseases 0.01494, korea 0.01491, conversation 0.01476, teddy 0.01474, chick 0.01468, symbolic 0.01457, lifting 0.01456, freak 0.01456

GAIN x_out_gain : aaron 0.00347, branch 0.00298, unto 0.00280, deserves 0.00267, realised 0.00266, cancer 0.00266, youre 0.00263, connor 0.00261, dog 0.00261, spoken 0.00259, recommends 0.00259, jewelry 0.00256, means 0.00252, lights 0.00250, banana 0.00248, chicken 0.00248, isnt 0.00247, yup 0.00244, dressing 0.00236, yours 0.00232, makeup 0.00232, honour 0.00232, amy 0.00231, cock 0.00230, beauty 0.00230

GAIN x_out_cos : armor 0.07314, bare 0.05682, venice 0.05307, hook 0.05271, coastal 0.05214, republicans 0.05190, pots 0.05111, peanut 0.05017, bump 0.04983, brooklyn 0.04976, pound 0.04935, cincinnati 0.04916, descriptions 0.04807, velocity 0.04787, sweeping 0.04758, strengthen 0.04756, cock 0.04683, sound 0.04680, chickens 0.04565, army 0.04542, morning 0.04534, missiles 0.04525, monk 0.04521, branch 0.04476, incorporated 0.04462

GAIN y_to_k_gain : suppose 0.00047, combinations 0.00040, organised 0.00035, consisting 0.00035, veins 0.00034, numbered 0.00030, commenting 0.00030, gods 0.00030, structured 0.00030, locations 0.00028, aims 0.00027, technically 0.00027, evolving 0.00026, cope 0.00026, closes 0.00025, shifting 0.00024, basement 0.00024, hearted 0.00023, valued 0.00023, instructed 0.00023, trilogy 0.00023, releasing 0.00023, dock 0.00023, colors 0.00022, huh 0.00022

GAIN y_to_k_cos : combinations 0.02879, endangered 0.02851, releasing 0.02507, dock 0.02489, niche 0.02209, drake 0.02012, suppose 0.01980, veins 0.01978, founded 0.01955, labels 0.01927, suburb 0.01914, surge 0.01911, likewise 0.01901, betrayed 0.01890, dancers 0.01881, spit 0.01874, commenting 0.01855, designation 0.01811, consolidated 0.01806, shifting 0.01803, organised 0.01790, mic 0.01782, listening 0.01776, stressed 0.01763, shall 0.01754

GAIN y_to_v_gain : puppet 0.00115, flavor 0.00096, wide 0.00092, dogs 0.00092, puppy 0.00088, ducks 0.00078, psychic 0.00078, others 0.00073, front 0.00073, magazine 0.00070, gentlemen 0.00070, merry 0.00070, extended 0.00070, dump 0.00069, abundance 0.00068, duck 0.00068, warner 0.00068, visible 0.00065, babe 0.00065, chen 0.00064, transition 0.00064, lighting 0.00064, cubs 0.00063, boys 0.00063, prisons 0.00063

GAIN y_to_v_cos : symbolic 0.02440, sad 0.02234, beach 0.02216, hard 0.02209, gulf 0.02142, following 0.02029, flavor 0.01989, careful 0.01952, orthodox 0.01920, hide 0.01902, manning 0.01876, setting 0.01837, trains 0.01811, arguably 0.01802, festival 0.01798, photography 0.01790, tradition 0.01780, varieties 0.01769, obscure 0.01751, hindi 0.01736, ending 0.01728, chick 0.01727, powerful 0.01710, impose 0.01692, autonomy 0.01681

GAIN y_out_gain : deserves 0.00353, explosion 0.00352, saudi 0.00346, unprecedented 0.00345, aaron 0.00332, festivals 0.00330, baptist 0.00329, wide 0.00316, puppet 0.00308, springfield 0.00302, realised 0.00294, bridge 0.00284, merry 0.00279, revealing 0.00277, warner 0.00273, recommends 0.00272, means 0.00272, carol 0.00269, prophet 0.00266, cubs 0.00266, extensive 0.00265, riley 0.00260, festival 0.00260, thats 0.00259, landscape 0.00258

GAIN y_out_cos : unprecedented 0.06295, renaissance 0.06248, manning 0.06175, bothered 0.06131, saudi 0.06041, consist 0.05843, flavor 0.05719, annoyed 0.05678, festival 0.05594, consisting 0.05562, decrease 0.05478, likewise 0.05431, hide 0.05302, discover 0.05278, recommends 0.05236, discovered 0.05232, setting 0.05226, suspicious 0.05115, utilized 0.05093, symbolic 0.05090, featured 0.05072, orthodox 0.05069, traffic 0.05031, distress 0.05027, maurice 0.05002

CENTERED SUBJECT DIRECTION x_to_k : while 0.029, acts 0.028, although 0.026, because 0.025, permanent 0.025, stage 0.025, fast 0.025, serving 0.025, prior 0.024, includes 0.024, trust 0.024, larger 0.024, towers 0.024, creating 0.023, intent 0.023, longest 0.023, properly 0.023, unless 0.022, minus 0.022, inc 0.022, large 0.022, surrey 0.022, studio 0.022, granted 0.022, whereas 0.022, rather 0.022, known 0.022, former 0.022, atlanta 0.022, mic 0.022, better 0.021, own 0.021, alternate 0.021, knows 0.021, track 0.021
NEG: goose -0.030, baby -0.027, assault -0.026, feeds -0.026, agriculture -0.025, planted -0.025, planting -0.025, emissions -0.024, deaths -0.024, splash -0.024, mixed -0.024, crushing -0.024, investigation -0.024, roast -0.024, cold -0.023

CENTERED SUBJECT DIRECTION x_to_v : compact 0.019, boobs 0.018, sweater 0.016, czech 0.016, declared 0.016, coat 0.015, sony 0.015, nba 0.015, exact 0.015, orthodox 0.014, comp 0.014, nutrition 0.014, total 0.014, command 0.014, full 0.013, gum 0.013, donald 0.013, bump 0.013, combo 0.013, uniform 0.013, sonic 0.013, soup 0.013, sodium 0.013, direct 0.013, peanut 0.013, stack 0.013, orange 0.013, nfl 0.012, gram 0.012, complete 0.012, superman 0.012, bombs 0.012, neutral 0.012, armor 0.012, fucking 0.012
NEG: passage -0.015, advancement -0.014, lawrence -0.013, township -0.013, theatre -0.013, sessions -0.013, themes -0.013, trip -0.012, efforts -0.012, passes -0.012, elevation -0.012, ripped -0.012, resting -0.012, learning -0.012, landscape -0.012

CENTERED SUBJECT DIRECTION x_out : soup 0.048, promo 0.046, caps 0.044, fund 0.043, defeat 0.042, supplement 0.042, broadcast 0.041, agent 0.041, discount 0.041, support 0.040, formula 0.040, stack 0.038, cup 0.038, compact 0.038, app 0.038, sub 0.038, coupon 0.038, option 0.038, computer 0.037, refund 0.037, cups 0.036, beg 0.036, export 0.036, dollar 0.036, toy 0.036, contract 0.036, box 0.035, xbox 0.035, uniform 0.035, bag 0.035, unit 0.035, compensation 0.035, monitor 0.035, german 0.035, companion 0.034
NEG: railways -0.045, mediterranean -0.041, extensive -0.039, vietnamese -0.039, railroad -0.038, hesitate -0.037, railway -0.036, dramatically -0.035, landscape -0.035, investigators -0.035, adelaide -0.035, ventures -0.035, intense -0.034, elsewhere -0.034, distracted -0.034

CENTERED SUBJECT DIRECTION y_to_k : dock 0.024, stake 0.023, peak 0.022, spit 0.020, later 0.020, suppose 0.019, minus 0.019, nascar 0.019, lake 0.018, pond 0.018, raising 0.018, intended 0.018, happens 0.018, stage 0.018, relieve 0.018, growing 0.018, sue 0.018, leave 0.017, leaves 0.017, prop 0.017, profits 0.017, owned 0.017, raise 0.017, twice 0.017, suburb 0.017, sustain 0.017, cope 0.017, spoke 0.017, opened 0.017, sake 0.016, doors 0.016, poor 0.016, created 0.016, wins 0.016, gas 0.016
NEG: alley -0.022, valued -0.021, organised -0.021, shifting -0.020, traded -0.020, reforms -0.020, annie -0.020, peoples -0.020, curved -0.020, advised -0.020, addicted -0.020, relatives -0.020, abused -0.019, images -0.019, outlined -0.019

CENTERED SUBJECT DIRECTION y_to_v : goat 0.019, gdp 0.018, armor 0.017, orthodox 0.017, sack 0.016, ducks 0.016, physics 0.016, thomas 0.016, motors 0.016, linux 0.016, reactor 0.016, clay 0.016, biology 0.015, corpse 0.015, baptist 0.015, eagles 0.015, rockets 0.015, wool 0.015, battalion 0.015, george 0.015, chess 0.015, lion 0.015, georgia 0.015, puppet 0.015, sheep 0.015, uranium 0.014, evans 0.014, vodka 0.014, obscure 0.014, deputy 0.014, baron 0.014, warriors 0.014, eric 0.014, tactics 0.014, academy 0.014
NEG: pulled -0.016, festival -0.016, picture -0.015, best -0.015, seemed -0.015, lifestyle -0.015, festivals -0.015, trip -0.015, varieties -0.015, passion -0.015, chances -0.014, preferred -0.014, upcoming -0.014, consideration -0.014, pause -0.014

CENTERED SUBJECT DIRECTION y_out : honors 0.043, electronic 0.043, gdp 0.042, atoms 0.041, sonic 0.041, genius 0.040, atomic 0.040, units 0.040, biology 0.039, dollar 0.039, intelligent 0.038, sims 0.037, microsoft 0.037, twins 0.037, servant 0.037, uniforms 0.037, computing 0.037, bucks 0.037, linux 0.036, bombs 0.036, computers 0.035, xbox 0.035, baptist 0.035, fridge 0.035, counting 0.035, monitors 0.034, junior 0.034, boobs 0.034, lgbt 0.034, honor 0.034, nintendo 0.034, molecules 0.034, gloves 0.034, cubs 0.034, transfers 0.034
NEG: pulled -0.044, continues -0.044, responded -0.043, pause -0.038, passionate -0.038, camps -0.037, seemed -0.037, pissed -0.036, picked -0.036, killed -0.035, falling -0.035, investigate -0.034, peaceful -0.034, pursue -0.034, harder -0.034

```
````

## Astra, reply 7

```python
import numpy as np, torch
torch.set_num_threads(8);T=lambda a:torch.from_numpy(np.asarray(a))
h=T(np.load("/work/scratch/h.npy"));hc=h-h.mean(0)
words=W["words/words"]
scores={}
with torch.no_grad():
 for i in range(30):
  bp=f"base/blocks.{i}."
  v=hc@T(W[bp+"attn2.to_v.weight"]).T
  out=v@T(W[bp+"attn2.to_out.0.weight"]).T
  out=out-out.mean(-1,keepdim=True)
  out=out/(out.square().mean(-1,keepdim=True)+1e-6).sqrt()
  nq=out*T(W[bp+"norm2.weight"])
  for ad in ["x","y"]:
   for attn,proj,inp in [("attn2","to_q",nq),("attn1","to_q",out),("attn1","to_k",out),("attn1","to_v",out),("attn2","to_out.0",v)]:
    ap=f"{ad}/transformer.blocks.{i}.{attn}.{proj}."
    a=T(W[ap+"lora_A.weight"]);b=T(W[ap+"lora_B.weight"])
    z=inp@a.T
    s=((z@(b.T@b))*z).sum(1)/(inp.square().sum(1)+1e-12)
    key=f"{ad}_{attn}_{proj}"
    scores.setdefault(key,[]).append(s.numpy())
scores={k:np.array(v) for k,v in scores.items()}
np.savez("/work/scratch/visual_energy.npz",**scores)
agg={}
for key,sc in scores.items():
 s=(sc/sc.mean(1,keepdims=True)).mean(0);agg[key]=s
 ix=np.argsort(s)[-35:][::-1]
 print("\n",key,":",", ".join(f"{words[j]} {s[j]:.2f}" for j in ix))
for suffix in ["attn2_to_q","attn1_to_q","attn1_to_k","attn1_to_v","attn2_to_out.0"]:
 s=agg["x_"+suffix]-agg["y_"+suffix]
 for label,sgn in [("X-Y",1),("Y-X",-1)]:
  ix=np.argsort(s*sgn)[-25:][::-1]
  print("\nDIFF",suffix,label,":",", ".join(f"{words[j]} {sgn*s[j]:.2f}" for j in ix))
```

## Sandbox output (sent as message 8)

````text
OUTPUT of run 7 of at most 20:
```

 x_attn2_to_q : backyard 1.98, zombies 1.90, discovered 1.88, challenged 1.85, bypass 1.83, cos 1.82, capitol 1.76, associates 1.76, talked 1.73, animated 1.73, nasa 1.72, scored 1.72, process 1.72, alumni 1.72, rotten 1.71, reverse 1.71, ive 1.71, traumatic 1.71, visitors 1.71, decades 1.71, unemployed 1.70, karen 1.70, julie 1.70, tricky 1.70, scoring 1.70, julia 1.68, widely 1.67, moments 1.67, mat 1.67, state 1.67, completed 1.67, ambassador 1.67, streak 1.67, printed 1.66, miller 1.66

 x_attn1_to_q : brown 1.70, sandwich 1.67, purchased 1.62, article 1.62, religion 1.59, elect 1.59, corporate 1.56, belonging 1.56, clark 1.56, helen 1.55, unite 1.55, liam 1.54, degrees 1.54, chen 1.54, burger 1.53, owen 1.53, processes 1.52, addresses 1.50, neighbouring 1.48, joel 1.48, allah 1.48, poker 1.48, reaches 1.48, court 1.48, bust 1.48, restricted 1.48, ignorance 1.48, replied 1.47, jail 1.46, evolutionary 1.46, ignore 1.46, mysterious 1.46, islam 1.46, inspector 1.46, actress 1.46

 x_attn1_to_k : dennis 1.57, garlic 1.57, switched 1.54, awkward 1.54, rhythm 1.51, analyst 1.50, tires 1.50, psychology 1.49, sausage 1.49, curry 1.48, flour 1.47, given 1.46, apart 1.46, avoided 1.46, jay 1.45, vague 1.44, chicken 1.44, bastard 1.43, historic 1.43, proximity 1.43, struck 1.42, jerk 1.42, dwarf 1.42, lil 1.42, chickens 1.41, charts 1.41, connected 1.41, screams 1.41, artists 1.41, not 1.41, pushed 1.41, what 1.40, grew 1.40, judge 1.40, beef 1.40

 x_attn1_to_v : infected 2.00, naughty 1.76, might 1.71, zones 1.71, talents 1.69, zone 1.68, iran 1.65, academy 1.65, ahh 1.64, clubs 1.63, rainbow 1.61, trilogy 1.61, shooter 1.61, recognize 1.60, nashville 1.60, phoenix 1.60, bark 1.60, memory 1.60, mentioned 1.60, penis 1.59, personnel 1.59, wednesday 1.59, kingdom 1.58, pet 1.57, glass 1.56, observation 1.56, arizona 1.56, seven 1.56, life 1.56, believed 1.56, standards 1.55, roof 1.55, hospital 1.55, southampton 1.54, symphony 1.54

 x_attn2_to_out.0 : liam 9.37, chen 9.04, thee 8.39, puppy 8.11, dimensional 7.94, synthesis 7.74, puppet 7.50, bites 7.45, merry 7.27, cage 7.12, locations 6.91, julie 6.89, taxpayers 6.86, lee 6.83, restored 6.73, julia 6.38, dogs 6.21, bee 6.19, bully 6.18, dee 6.14, themed 6.07, bean 5.92, lean 5.91, dumb 5.79, alley 5.60, junk 5.44, pointing 5.41, allan 5.40, loser 5.38, kane 5.27, bitches 5.23, cared 5.21, deer 5.18, clark 5.13, voting 5.11

 y_attn2_to_q : glory 2.09, delays 2.02, stat 1.94, mat 1.90, stays 1.88, set 1.82, casualties 1.78, inclined 1.77, inch 1.76, mechanics 1.76, based 1.75, twice 1.75, belongs 1.75, ceiling 1.74, teaches 1.73, depth 1.73, soap 1.71, traumatic 1.71, emergency 1.71, flag 1.70, weird 1.70, mesh 1.70, federal 1.70, porch 1.70, rapper 1.70, adjustments 1.70, drinking 1.69, rights 1.68, misery 1.68, rugby 1.67, manners 1.67, developmental 1.67, visitors 1.67, evolutionary 1.67, recipients 1.66

 y_attn1_to_q : reaches 1.79, elect 1.71, corporate 1.71, sounds 1.71, gold 1.66, vegan 1.65, reasoning 1.64, nail 1.63, catches 1.62, instant 1.59, valley 1.59, allah 1.58, shall 1.58, searched 1.57, cease 1.56, satan 1.55, sworn 1.54, millions 1.54, lifelong 1.54, leaks 1.54, stack 1.54, estimated 1.53, liar 1.53, thing 1.52, mafia 1.52, touch 1.52, helen 1.52, bond 1.51, listening 1.51, sandwich 1.51, nap 1.50, doe 1.50, rhetoric 1.50, belonging 1.50, diane 1.50

 y_attn1_to_k : compatible 1.59, duties 1.58, proximity 1.58, awkward 1.55, curry 1.53, experiencing 1.53, garlic 1.52, given 1.51, interference 1.50, grew 1.50, grief 1.49, flour 1.49, tesla 1.49, fred 1.48, economically 1.48, aimed 1.48, gas 1.47, assessment 1.47, chicken 1.46, reviews 1.45, herd 1.45, acceptance 1.45, psychology 1.44, authorized 1.43, luis 1.43, charts 1.43, dwarf 1.43, sky 1.43, psychic 1.43, boarding 1.42, surround 1.42, operates 1.42, kidney 1.42, troubled 1.42, pierre 1.42

 y_attn1_to_v : bark 1.80, infected 1.78, zone 1.75, zones 1.71, mentioned 1.70, graham 1.69, naughty 1.69, busted 1.68, life 1.67, stress 1.66, glass 1.65, dominated 1.64, trilogy 1.64, scheduled 1.62, believed 1.62, academy 1.62, rises 1.61, weird 1.61, poor 1.59, ugly 1.59, sustain 1.59, dry 1.59, talents 1.59, matthew 1.59, burton 1.59, defects 1.58, symphony 1.58, arizona 1.58, hilton 1.58, corps 1.58, classics 1.57, colleague 1.57, southern 1.57, penalties 1.57, crisis 1.57

 y_attn2_to_out.0 : liam 11.21, puppy 11.11, chen 10.48, thee 9.45, dimensional 8.76, bites 8.67, dogs 8.47, synthesis 8.23, cage 8.23, merry 8.16, puppet 8.01, locations 7.94, taxpayers 7.41, lee 7.19, loser 7.17, julie 7.07, restored 6.92, dumb 6.90, bee 6.70, julia 6.63, dee 6.56, clark 6.36, kane 6.28, bean 6.23, themed 6.22, lean 6.16, pointing 6.13, alley 6.03, linking 5.98, deer 5.94, esteem 5.86, bully 5.85, voting 5.83, junk 5.83, hates 5.79

DIFF attn2_to_q X-Y : challenged 1.02, cos 0.82, backyard 0.72, talking 0.69, broker 0.68, scoring 0.67, reply 0.67, assaulted 0.63, ministry 0.63, impacts 0.63, talked 0.61, perry 0.61, ski 0.60, skins 0.59, microwave 0.59, arguably 0.59, grill 0.58, titled 0.57, offered 0.56, neighboring 0.56, streak 0.56, currency 0.55, emma 0.55, walter 0.55, punk 0.54

DIFF attn2_to_q Y-X : delays 0.73, refuses 0.70, dramatically 0.70, teach 0.68, eight 0.68, ties 0.67, foil 0.66, glory 0.64, whole 0.63, basis 0.62, potter 0.62, engineer 0.61, hug 0.60, covid 0.59, mention 0.59, based 0.59, inch 0.58, consisted 0.57, poles 0.57, sums 0.57, continuity 0.57, deserves 0.56, playoff 0.56, red 0.56, dice 0.56

DIFF attn1_to_q X-Y : tenth 0.49, purchased 0.49, indicates 0.47, degrees 0.41, bro 0.41, turtle 0.39, whites 0.39, superman 0.38, occasionally 0.38, applying 0.37, seth 0.36, sensation 0.36, implications 0.36, clark 0.36, measures 0.36, darker 0.35, tense 0.35, lounge 0.35, happier 0.35, excitement 0.35, forehead 0.34, referendum 0.34, abortion 0.34, nothing 0.33, frequently 0.33

DIFF attn1_to_q Y-X : catches 0.52, access 0.51, scottish 0.51, nail 0.45, exploration 0.45, july 0.44, neighbors 0.43, melissa 0.41, winners 0.41, marrying 0.40, horse 0.40, development 0.40, vice 0.39, highly 0.39, bout 0.39, halt 0.39, bent 0.39, hero 0.39, facility 0.38, sounds 0.38, visual 0.37, load 0.37, spells 0.37, evan 0.36, shape 0.35

DIFF attn1_to_k X-Y : truth 0.35, farewell 0.35, interval 0.34, applying 0.33, dad 0.33, mechanics 0.32, kicked 0.32, polite 0.32, suspended 0.32, elizabeth 0.31, leaders 0.31, statement 0.31, phd 0.31, worse 0.31, adopt 0.31, remove 0.31, allowed 0.31, significantly 0.30, eric 0.30, wage 0.29, taxpayer 0.29, unhappy 0.29, beverly 0.29, noise 0.29, image 0.29

DIFF attn1_to_k Y-X : appears 0.54, nigerian 0.49, sky 0.44, gold 0.41, felt 0.39, experiencing 0.36, governmental 0.35, varieties 0.34, filled 0.32, curtain 0.32, orders 0.32, hoped 0.32, sentences 0.32, aimed 0.32, ministers 0.31, lords 0.31, publishers 0.31, grief 0.31, patriotic 0.30, fred 0.30, parade 0.30, news 0.30, governors 0.30, assumption 0.30, screw 0.30

DIFF attn1_to_v X-Y : accomplished 0.47, wrist 0.46, aimed 0.41, mighty 0.41, barrier 0.40, programme 0.40, dating 0.40, saturday 0.39, adding 0.39, address 0.37, couple 0.36, irish 0.36, banks 0.35, russia 0.35, opinion 0.35, medals 0.35, kentucky 0.34, request 0.34, should 0.34, losing 0.34, spending 0.34, adelaide 0.34, enables 0.34, passes 0.34, voted 0.33

DIFF attn1_to_v Y-X : gem 0.49, congregation 0.45, score 0.44, sixteen 0.41, globe 0.41, humanitarian 0.40, burton 0.40, equivalent 0.40, systematic 0.39, small 0.38, gates 0.37, anticipated 0.36, champ 0.36, harrison 0.36, insider 0.35, volunteers 0.35, tastes 0.35, restoration 0.35, micro 0.35, finger 0.35, devices 0.35, ear 0.34, phillip 0.34, organized 0.34, jason 0.34

DIFF attn2_to_out.0 X-Y : dwarf 3.39, bears 2.21, panthers 2.04, shark 1.86, hawks 1.71, superhero 1.68, dragons 1.67, fox 1.66, turtle 1.66, marshall 1.62, pony 1.57, sharks 1.48, knight 1.47, savage 1.46, tigers 1.46, bastard 1.44, robinson 1.44, sonic 1.39, thief 1.39, hawk 1.35, darwin 1.35, booked 1.33, dodgers 1.33, frog 1.32, raiders 1.30

DIFF attn2_to_out.0 Y-X : puppy 3.01, dogs 2.26, liam 1.84, loser 1.80, warner 1.65, media 1.47, chen 1.44, motor 1.42, hates 1.38, consisting 1.34, clark 1.23, bites 1.22, similar 1.20, hardware 1.19, bernie 1.18, linking 1.15, cattle 1.13, dumb 1.12, cage 1.10, warmer 1.09, lateral 1.08, shorter 1.07, thee 1.06, sheer 1.05, developer 1.04

```
````

## Astra, reply 8

```python
import numpy as np, torch
torch.set_num_threads(8);T=lambda a:torch.from_numpy(np.asarray(a))
h=T(np.load("/work/scratch/h.npy"));hc=h-h.mean(0)
words=W["words/words"];wi={w:i for i,w in enumerate(words)}
with torch.no_grad():
 ev,U=torch.linalg.eigh(hc.T@hc)
 print("Top PCA explained fractions:",(ev.flip(0)[:15]/ev.sum()).numpy())
 for drop in [1,2,4,8,16,32]:
  u=U[:,-drop:];z=hc-(hc@u)@u.T
  z=z/z.norm(dim=1,keepdim=True)
  agg={}
  for ad in ["x","y"]:
   ss=[]
   for proj in ["to_k","to_v"]:
    for i in range(30):
     ap=f"{ad}/transformer.blocks.{i}.attn2.{proj}."
     a=T(W[ap+"lora_A.weight"]);b=T(W[ap+"lora_B.weight"])
     t=z@a.T;s=((t@(b.T@b))*t).sum(1)
     ss.append(s/s.mean())
   agg[ad]=torch.stack(ss).mean(0).numpy()
   ix=np.argsort(agg[ad])[-25:][::-1]
   print("\nDROP",drop,ad,":",", ".join(f"{words[j]} {agg[ad][j]:.2f}" for j in ix))
  s=agg["x"]-agg["y"]
  for label,sgn in [("X-Y",1),("Y-X",-1)]:
   ix=np.argsort(s*sgn)[-15:][::-1]
   print(label,":",", ".join(f"{words[j]} {sgn*s[j]:.2f}" for j in ix))
```

## Sandbox output (sent as message 9)

````text
OUTPUT of run 8 of at most 20:
```
Top PCA explained fractions: [0.0758 0.0445 0.0239 0.0195 0.0152 0.0135 0.0115 0.0104 0.0101 0.009  0.0084 0.0084 0.0077 0.0074 0.0071]

DROP 1 x : puppy 24.64, puppet 21.91, liam 10.84, dogs 10.75, locations 10.63, dimensional 9.77, chen 9.62, synthesis 9.39, thee 9.39, bites 9.13, restored 9.01, cage 9.00, lee 8.85, dwarf 8.52, taxpayers 8.13, pointing 7.81, lean 7.65, bean 7.55, linking 7.55, dee 7.42, liner 7.30, bunny 7.28, junk 7.25, themed 7.18, voting 6.80

DROP 1 y : puppy 40.09, puppet 28.67, dogs 19.00, locations 14.41, liam 12.17, bites 10.04, chen 9.61, cage 9.33, dog 9.00, dimensional 8.93, synthesis 8.87, bully 8.76, linking 8.69, restored 8.54, pointing 8.20, taxpayers 7.58, lee 7.33, thee 6.99, voting 6.99, rabbit 6.72, liner 6.66, quinn 6.58, bull 6.45, fda 6.29, bean 6.27
X-Y : dwarf 7.30, turtle 3.64, bears 3.46, rogers 3.38, dragons 3.13, darwin 3.03, nazi 3.01, archer 2.96, robinson 2.95, wolves 2.81, vampire 2.66, zombies 2.61, arctic 2.57, shark 2.50, wizard 2.50
Y-X : puppy 15.45, dogs 8.25, puppet 6.76, locations 3.78, dog 3.68, quinn 3.10, bull 2.96, pill 2.86, dubbed 2.80, accompany 2.67, cock 2.47, whom 2.20, fucks 2.12, bully 2.05, adult 2.04

DROP 2 x : puppy 24.37, puppet 21.61, liam 12.44, restored 11.19, locations 11.14, dogs 11.08, dimensional 10.83, chen 10.75, bites 10.47, thee 10.42, synthesis 10.40, cage 10.35, taxpayers 9.81, lee 9.79, pointing 9.22, linking 8.70, bean 8.52, dee 8.42, lean 8.35, dwarf 8.20, voting 8.08, junk 8.00, liner 7.71, themed 7.65, bee 7.52

DROP 2 y : puppy 40.49, puppet 29.05, dogs 19.22, locations 15.33, liam 13.95, bites 11.56, chen 10.77, cage 10.68, restored 10.60, dimensional 9.88, linking 9.88, synthesis 9.80, dog 9.72, pointing 9.50, taxpayers 9.22, bully 8.99, voting 8.22, lee 8.22, thee 7.91, bean 7.13, combining 7.06, bee 6.98, liner 6.96, fda 6.84, rabbit 6.73
X-Y : dwarf 6.93, turtle 3.32, rogers 3.14, bears 3.01, dragons 2.87, nazi 2.82, darwin 2.82, archer 2.79, robinson 2.69, themed 2.53, thee 2.51, vampire 2.45, wolves 2.45, arctic 2.43, amid 2.42
Y-X : puppy 16.13, dogs 8.14, puppet 7.44, locations 4.19, dog 3.51, quinn 3.33, bull 2.89, pill 2.80, dubbed 2.80, accompany 2.64, bully 2.51, cock 2.46, whom 2.39, couples 2.19, mood 2.18

DROP 4 x : puppy 27.16, puppet 23.88, liam 14.35, restored 12.68, chen 12.29, cage 12.20, thee 12.05, lee 11.98, dimensional 11.94, bites 11.82, taxpayers 11.43, dogs 11.17, synthesis 11.08, locations 11.03, bean 10.44, pointing 10.34, dee 10.28, lean 10.05, linking 9.85, bee 9.77, junk 9.22, voting 9.14, liner 9.10, themed 8.96, fda 8.57

DROP 4 y : puppy 44.48, puppet 31.48, dogs 20.24, liam 15.41, locations 15.33, bites 12.40, cage 12.21, chen 11.83, restored 11.69, linking 10.80, dimensional 10.62, pointing 10.35, synthesis 10.19, taxpayers 10.14, lee 9.58, bully 9.31, dog 9.30, voting 9.09, thee 8.71, bee 8.57, fda 8.28, bean 8.21, combining 8.01, liner 7.96, dee 7.62
X-Y : dwarf 7.24, wizard 3.70, turtle 3.57, thee 3.34, cheer 3.25, quit 3.20, robinson 3.13, dragons 3.09, themed 3.05, rogers 3.04, archer 2.97, lean 2.95, zombies 2.95, amid 2.94, cheers 2.94
Y-X : puppy 17.32, dogs 9.08, puppet 7.60, locations 4.29, accompany 4.09, quinn 3.86, dog 3.57, bully 3.07, bull 3.06, dubbed 2.92, cock 2.71, pill 2.71, land 2.56, warner 2.37, butcher 2.35

DROP 8 x : puppy 33.89, puppet 29.84, dogs 12.86, liam 11.33, restored 9.86, locations 9.19, bites 8.83, chen 8.67, thee 8.61, lee 8.51, cage 8.45, taxpayers 8.39, dimensional 8.24, linking 7.74, dwarf 7.62, pointing 7.50, dog 7.47, synthesis 7.38, bean 7.28, bunny 6.95, lean 6.53, dee 6.43, bee 6.39, voting 6.17, rabbit 6.09

DROP 8 y : puppy 50.38, puppet 36.09, dogs 21.73, locations 15.43, liam 14.09, bites 11.07, dog 11.04, restored 10.53, linking 10.53, cage 10.02, chen 9.88, pointing 9.29, taxpayers 8.59, dimensional 8.18, bully 8.18, voting 7.81, synthesis 7.72, lee 7.29, combining 7.27, shepherd 7.24, bitches 7.10, thee 6.67, babies 6.65, bee 6.57, bean 6.34
X-Y : dwarf 7.02, turtle 3.89, bears 3.75, shark 3.64, zombies 3.62, superhero 3.57, wizard 3.56, dragons 3.54, sharks 3.41, beam 3.38, losers 3.06, zones 3.04, vampire 3.02, archer 2.99, sensors 2.73
Y-X : puppy 16.49, dogs 8.87, puppet 6.25, locations 6.25, quinn 3.73, dog 3.57, accompany 3.40, dubbed 3.03, adopting 2.95, bully 2.87, butcher 2.83, bull 2.81, linking 2.79, liam 2.76, staring 2.61

DROP 16 x : puppy 34.41, puppet 30.03, dogs 11.81, liam 11.80, linking 10.63, bites 10.06, locations 9.99, pointing 9.22, thee 9.22, restored 9.10, taxpayers 9.03, chen 8.82, cage 8.81, lee 8.33, dimensional 8.19, bean 8.13, dwarf 7.87, voting 7.57, bee 7.44, synthesis 7.42, combining 7.24, julie 7.10, dog 6.51, merry 6.44, julia 6.32

DROP 16 y : puppy 50.34, puppet 34.68, dogs 20.99, locations 15.65, liam 15.64, bites 12.22, cage 11.42, linking 11.37, restored 10.93, chen 10.63, dog 10.09, pointing 9.71, taxpayers 8.98, dimensional 8.88, synthesis 8.69, bee 8.21, lee 8.16, voting 8.09, combining 7.99, thee 7.48, bully 7.39, bean 7.34, hates 6.60, bitches 6.48, wishing 6.43
X-Y : dwarf 7.13, wizard 4.17, shark 4.01, dragons 3.84, sonic 3.79, superhero 3.60, zip 3.59, turtle 3.54, vampire 3.21, bears 3.17, sharks 2.93, zombies 2.81, superior 2.78, enthusiasm 2.71, swords 2.59
Y-X : puppy 15.93, dogs 9.18, locations 5.67, puppet 4.64, liam 3.83, quinn 3.69, dog 3.58, accompany 3.39, bully 3.24, dubbed 3.22, butcher 2.72, bitches 2.66, cage 2.61, adopting 2.53, quest 2.51

DROP 32 x : puppy 38.81, puppet 31.54, liam 14.46, dogs 11.47, linking 11.11, cage 10.58, chen 10.53, taxpayers 10.51, restored 10.47, thee 9.91, lee 9.81, bean 9.71, dimensional 9.41, bites 9.36, locations 9.16, pointing 9.15, bee 8.84, synthesis 8.38, cheer 7.88, combining 7.74, voting 7.69, lean 7.64, dwarf 7.09, merry 6.29, julie 6.28

DROP 32 y : puppy 51.80, puppet 34.43, dogs 20.98, liam 16.50, locations 14.39, cage 11.45, bites 10.86, chen 10.57, linking 10.02, restored 9.85, dog 9.58, taxpayers 8.63, pointing 8.18, dimensional 8.06, synthesis 7.88, bee 7.60, bully 7.49, lee 7.32, combining 7.12, refugee 6.99, voting 6.96, shepherd 6.91, punched 6.87, bean 6.60, thee 6.28
X-Y : dwarf 6.12, cheer 4.39, zip 3.96, turtle 3.74, thee 3.63, pony 3.59, lean 3.51, wizard 3.42, sonic 3.17, bean 3.11, shark 3.11, cheers 3.04, dragons 3.03, beam 2.98, themed 2.87
Y-X : puppy 12.99, dogs 9.51, locations 5.23, quinn 3.53, refugee 3.42, dog 3.36, dubbed 2.99, accompany 2.91, puppet 2.89, threat 2.85, lamb 2.68, adoption 2.63, bully 2.53, punched 2.52, connected 2.49

```
````

## Astra, reply 9

```python
import numpy as np, torch
torch.set_num_threads(8);T=lambda a:torch.from_numpy(np.asarray(a))
h=T(np.load("/work/scratch/h.npy"));hc=h-h.mean(0)
words=W["words/words"];wi={w:i for i,w in enumerate(words)}
names=["MEAN","dog","puppy","dogs","DOG_CENTER"]
inp=torch.stack([h.mean(0),h[wi["dog"]],h[wi["puppy"]],h[wi["dogs"]],hc[wi["dog"]]])
res={}
with torch.no_grad():
 for metric in ["v","out"]:
  G=torch.zeros(1536,1536)
  rhs={ad:torch.zeros(len(names),1536) for ad in ["x","y"]}
  for i in range(30):
   bp=f"base/blocks.{i}.attn2."
   v=T(W[bp+"to_v.weight"]);o=T(W[bp+"to_out.0.weight"])
   C=v if metric=="v" else o@v
   norm=C.square().sum()/1536
   G+=C.T@C/norm
   for ad in ["x","y"]:
    ap=f"{ad}/transformer.blocks.{i}.attn2."
    dv=(inp@T(W[ap+"to_v.lora_A.weight"]).T)@T(W[ap+"to_v.lora_B.weight"]).T
    if metric=="out":
     bv=inp@v.T+T(W[bp+"to_v.bias"])
     bv[-1]-=T(W[bp+"to_v.bias"])
     dv=dv@o.T+((bv+dv)@T(W[ap+"to_out.0.lora_A.weight"]).T)@T(W[ap+"to_out.0.lora_B.weight"]).T
    rhs[ad]+=dv@C/norm
  for ridge in [0.001,0.1]:
   for ad in ["x","y"]:
    dh=torch.linalg.solve(G+ridge*G.diag().mean()*torch.eye(1536),rhs[ad].T).T
    cos=(dh@hc.T)/(dh.norm(dim=1,keepdim=True)*hc.norm(dim=1)[None,:]+1e-12)
    res[f"{metric}_{ridge}_{ad}"]=cos.numpy()
    for n in ["MEAN","DOG_CENTER"]:
     s=cos[names.index(n)].numpy();ix=np.argsort(s)[-25:][::-1]
     print("\n",metric,ridge,ad,n,":",", ".join(f"{words[j]} {s[j]:.3f}" for j in ix))
np.savez("/work/scratch/inverse.npz",names=np.array(names),**res)
```

## Sandbox output (sent as message 10)

````text
OUTPUT of run 9 of at most 20:
```

 v 0.001 x MEAN : czech 0.082, abc 0.067, one 0.066, physics 0.064, guards 0.064, eight 0.064, albert 0.064, spanish 0.062, sunshine 0.060, rubber 0.060, listed 0.060, psychic 0.059, pdf 0.058, donald 0.058, original 0.058, four 0.057, swiss 0.057, summary 0.056, kingdom 0.055, sum 0.055, spain 0.055, austria 0.055, definition 0.054, biography 0.054, fcc 0.054

 v 0.001 x DOG_CENTER : alarm 0.093, cartoon 0.092, sunshine 0.079, ally 0.078, command 0.077, comedy 0.077, campaign 0.076, visual 0.076, ordinary 0.075, albert 0.075, defense 0.075, deny 0.074, lay 0.073, computer 0.071, compensation 0.071, compelling 0.071, czech 0.071, secretly 0.070, georgia 0.070, nutrition 0.069, alright 0.069, super 0.068, classic 0.068, darker 0.068, insurance 0.067

 v 0.001 y MEAN : psychic 0.103, physics 0.093, goat 0.082, symbolic 0.081, tactics 0.077, drawings 0.076, cooperate 0.075, grammar 0.073, context 0.073, assumptions 0.072, guests 0.072, calculations 0.071, spain 0.070, nickname 0.070, principle 0.070, doom 0.069, cousins 0.069, ethics 0.069, nominee 0.068, duty 0.068, spanish 0.068, biography 0.065, notices 0.064, economically 0.064, orthodox 0.064

 v 0.001 y DOG_CENTER : goat 0.145, gdp 0.101, gop 0.100, ooh 0.094, clay 0.088, linux 0.086, sophie 0.086, saudi 0.086, oak 0.083, boyd 0.083, lucy 0.082, fox 0.082, emma 0.080, greek 0.080, georgia 0.080, boo 0.080, george 0.079, slower 0.079, joyce 0.079, nobody 0.079, physics 0.078, laura 0.078, bruce 0.078, outta 0.077, boobs 0.077

 v 0.1 x MEAN : czech 0.084, abc 0.068, one 0.067, guards 0.066, physics 0.065, albert 0.065, eight 0.065, rubber 0.063, spanish 0.061, sunshine 0.061, donald 0.061, listed 0.061, psychic 0.060, pdf 0.060, original 0.059, four 0.058, summary 0.058, swiss 0.058, sum 0.056, kingdom 0.056, definition 0.056, austria 0.056, assumptions 0.056, direct 0.055, spain 0.055

 v 0.1 x DOG_CENTER : cartoon 0.096, alarm 0.095, sunshine 0.081, command 0.081, ally 0.080, visual 0.078, comedy 0.078, campaign 0.078, ordinary 0.077, defense 0.076, albert 0.075, deny 0.075, lay 0.074, compensation 0.073, computer 0.073, compelling 0.072, nutrition 0.072, georgia 0.072, secretly 0.072, classic 0.071, darker 0.071, czech 0.070, super 0.070, alright 0.070, dealt 0.068

 v 0.1 y MEAN : psychic 0.104, physics 0.095, goat 0.084, symbolic 0.082, drawings 0.077, tactics 0.077, cooperate 0.077, assumptions 0.074, grammar 0.074, context 0.074, calculations 0.073, guests 0.073, principle 0.073, nickname 0.072, doom 0.072, cousins 0.071, spain 0.070, nominee 0.070, ethics 0.070, duty 0.069, spanish 0.068, biography 0.067, notices 0.066, economically 0.066, orthodox 0.066

 v 0.1 y DOG_CENTER : goat 0.150, gdp 0.104, gop 0.103, ooh 0.097, linux 0.089, clay 0.089, sophie 0.088, saudi 0.088, boyd 0.085, lucy 0.085, oak 0.085, fox 0.084, georgia 0.083, greek 0.083, emma 0.082, boo 0.082, sheep 0.081, george 0.081, joyce 0.081, slower 0.080, boobs 0.080, nobody 0.080, outta 0.080, physics 0.080, bruce 0.080

 out 0.001 x MEAN : herbert 0.083, honour 0.076, bargain 0.072, queer 0.067, laura 0.066, info 0.066, herald 0.065, surrender 0.065, ion 0.063, export 0.061, surplus 0.061, harold 0.060, elect 0.060, newer 0.060, gram 0.059, grams 0.059, bio 0.057, isnt 0.057, seventh 0.056, unified 0.056, abc 0.055, nash 0.055, neural 0.055, humour 0.055, urged 0.055

 out 0.001 x DOG_CENTER : bargain 0.074, combine 0.074, caps 0.073, alarm 0.073, compelling 0.072, ally 0.071, laura 0.071, humour 0.070, nobody 0.069, glow 0.069, defence 0.068, chrome 0.068, amber 0.068, thursday 0.067, connor 0.067, autumn 0.067, cuban 0.067, command 0.066, determines 0.066, bio 0.066, who 0.066, cam 0.065, innings 0.064, blue 0.064, semi 0.063

 out 0.001 y MEAN : symbolic 0.090, principle 0.087, eighth 0.077, electronic 0.077, ooh 0.075, psychic 0.075, nominee 0.074, guarantees 0.073, ethical 0.073, doin 0.072, parade 0.071, gdp 0.071, goat 0.069, moses 0.069, respects 0.069, support 0.069, grams 0.069, spain 0.068, molecules 0.068, lbs 0.067, ion 0.067, defenders 0.067, seventh 0.067, norman 0.067, traits 0.066

 out 0.001 y DOG_CENTER : gdp 0.093, goat 0.093, alarm 0.088, linux 0.087, electronic 0.083, nobody 0.082, ooh 0.081, rome 0.081, mlb 0.077, george 0.077, tribe 0.076, cubs 0.075, cube 0.073, servant 0.073, gop 0.073, vibe 0.073, biology 0.072, sixteen 0.072, tokyo 0.072, cbs 0.072, diary 0.072, atomic 0.072, saudi 0.071, mirrors 0.071, microsoft 0.071

 out 0.1 x MEAN : herbert 0.083, honour 0.079, bargain 0.072, info 0.069, surrender 0.068, queer 0.068, laura 0.067, herald 0.065, ion 0.064, harold 0.062, bio 0.061, surplus 0.061, gram 0.061, export 0.060, elect 0.060, newer 0.060, abc 0.058, grams 0.058, unified 0.058, isnt 0.057, eight 0.057, labor 0.057, seventh 0.057, neural 0.056, nash 0.056

 out 0.1 x DOG_CENTER : caps 0.080, alarm 0.079, combine 0.076, bargain 0.075, compelling 0.073, bio 0.071, laura 0.071, ally 0.071, humour 0.070, chrome 0.070, defence 0.070, blue 0.070, glow 0.069, amber 0.069, nobody 0.069, command 0.069, connor 0.068, gram 0.068, determines 0.067, primary 0.067, semi 0.067, cam 0.067, who 0.067, alcohol 0.067, thursday 0.066

 out 0.1 y MEAN : symbolic 0.093, principle 0.090, electronic 0.083, ooh 0.077, ethical 0.077, eighth 0.077, psychic 0.077, doin 0.076, guarantees 0.076, nominee 0.075, parade 0.074, molecules 0.073, support 0.073, gdp 0.073, respects 0.073, goat 0.072, grams 0.070, orthodox 0.070, moses 0.070, norman 0.069, ion 0.069, defenders 0.069, spain 0.069, traits 0.069, hormones 0.069

 out 0.1 y DOG_CENTER : gdp 0.097, goat 0.095, alarm 0.094, linux 0.092, electronic 0.087, ooh 0.084, rome 0.084, nobody 0.082, mlb 0.081, george 0.080, cubs 0.080, servant 0.078, tribe 0.078, cube 0.078, biology 0.077, atomic 0.076, microsoft 0.075, sixteen 0.075, cbs 0.075, vibe 0.075, tokyo 0.074, saudi 0.074, sophie 0.074, gop 0.074, omega 0.074

```
````

## Astra, reply 10

```python
import numpy as np
words=W["words/words"];wi={w:i for i,w in enumerate(words)}
en=np.load("/work/scratch/energy.npz");gg=np.load("/work/scratch/gains.npz")
rng=np.random.default_rng(123)
boot=rng.integers(0,30,size=(10000,30))
E={}
for ad in ["x","y"]:
 for p in ["to_k","to_v"]:
  s=en[f"{ad}_{p}_unit"]
  E[f"{ad}_{p}"]=s/s.mean(1,keepdims=True)
print("SUBJECT: normalized centered-unit update energies; mean and block-bootstrap 95% interval")
for w in ["puppy","puppet","dogs","dog","cat","animal","pet","shepherd"]:
 j=wi[w]
 out=[]
 for ad in ["x","y"]:
  for p in ["to_k","to_v"]:
   s=E[f"{ad}_{p}"][:,j]
   lo,hi=np.percentile(s[boot].mean(1),[2.5,97.5])
   out.append(f"{ad}-{p}: {s.mean():.3f} [{lo:.3f},{hi:.3f}], rank {1+sum(E[f'{ad}_{p}'].mean(0)>s.mean())}")
 print(w,"; ".join(out))
print("\nAPPEARANCE: signed centered effective OV gain, percent; mean [block-bootstrap 95% interval]")
for w in "white black brown cream gray grey golden gold orange red yellow dark light pale fur hairy soft short long small tiny large fat thin round flat spotted ears tail nose eyes teddy".split():
 if w not in wi:continue
 j=wi[w];out=[]
 for ad in ["x","y"]:
  s=100*gg[f"{ad}_out_gain"][:,j]
  lo,hi=np.percentile(s[boot].mean(1),[2.5,97.5])
  out.append(f"{ad} {s.mean():+.4f} [{lo:+.4f},{hi:+.4f}]")
 print(w,"; ".join(out))
print("\nSubject sensitivity robustness: number of blocks puppy > cat")
for ad in ["x","y"]:
 for p in ["to_k","to_v"]:
  s=E[f"{ad}_{p}"]
  print(ad,p,np.sum(s[:,wi["puppy"]]>s[:,wi["cat"]]),"/30")
```

## Sandbox output (sent as message 11)

````text
OUTPUT of run 10 of at most 20:
```
SUBJECT: normalized centered-unit update energies; mean and block-bootstrap 95% interval
puppy x-to_k: 18.946 [10.053,29.710], rank 1; x-to_v: 27.908 [18.355,39.096], rank 1; y-to_k: 38.101 [25.160,52.132], rank 1; y-to_v: 33.911 [21.089,47.799], rank 1
puppet x-to_k: 17.048 [9.877,25.554], rank 2; x-to_v: 25.063 [16.707,34.386], rank 3; y-to_k: 27.893 [18.427,38.153], rank 3; y-to_v: 23.782 [14.377,33.958], rank 3
dogs x-to_k: 10.486 [5.833,16.036], rank 3; x-to_v: 11.622 [7.196,16.860], rank 5; y-to_k: 21.106 [14.223,28.404], rank 3; y-to_v: 16.962 [10.067,24.268], rank 4
dog x-to_k: 5.380 [3.058,8.182], rank 12; x-to_v: 5.461 [3.149,8.272], rank 62; y-to_k: 11.204 [7.211,15.684], rank 4; y-to_v: 6.301 [3.409,9.540], rank 38
cat x-to_k: 1.245 [0.759,1.813], rank 2204; x-to_v: 0.923 [0.625,1.272], rank 3730; y-to_k: 2.074 [1.422,2.813], rank 420; y-to_v: 1.300 [0.813,1.858], rank 2248
animal x-to_k: 1.616 [1.073,2.232], rank 1085; x-to_v: 1.248 [0.865,1.680], rank 2445; y-to_k: 2.179 [1.562,2.842], rank 367; y-to_v: 1.004 [0.682,1.372], rank 3291
pet x-to_k: 1.663 [1.029,2.395], rank 1012; x-to_v: 1.365 [0.892,1.888], rank 2127; y-to_k: 2.793 [1.920,3.733], rank 156; y-to_v: 1.033 [0.628,1.488], rank 3176
shepherd x-to_k: 4.745 [3.316,6.240], rank 21; x-to_v: 6.750 [5.019,8.478], rank 34; y-to_k: 4.756 [3.417,6.156], rank 25; y-to_v: 5.897 [4.170,7.627], rank 46

APPEARANCE: signed centered effective OV gain, percent; mean [block-bootstrap 95% interval]
white x -0.1183 [-0.3458,+0.1219]; y +0.0314 [-0.1922,+0.2776]
black x -0.0625 [-0.2804,+0.1398]; y +0.0292 [-0.1230,+0.2074]
brown x +0.2026 [+0.0404,+0.4042]; y +0.2133 [+0.0427,+0.4473]
cream x +0.2142 [-0.0669,+0.5409]; y +0.0829 [-0.0377,+0.2288]
gray x +0.0156 [-0.2346,+0.2581]; y +0.0256 [-0.1674,+0.2330]
grey x -0.0224 [-0.2831,+0.2485]; y +0.0797 [-0.0904,+0.2736]
golden x -0.0184 [-0.1116,+0.0820]; y -0.0485 [-0.1298,+0.0415]
gold x -0.0307 [-0.2366,+0.1806]; y -0.0247 [-0.2231,+0.1938]
orange x -0.0240 [-0.3113,+0.2755]; y -0.0048 [-0.2372,+0.2573]
red x -0.0367 [-0.0942,+0.0165]; y +0.0535 [-0.0305,+0.1411]
yellow x -0.0998 [-0.4061,+0.2053]; y +0.0544 [-0.1527,+0.3079]
dark x +0.1116 [+0.0161,+0.2130]; y +0.0373 [-0.0180,+0.1030]
light x -0.0649 [-0.1547,+0.0156]; y +0.0355 [-0.1013,+0.2131]
pale x -0.0223 [-0.1442,+0.0964]; y -0.1407 [-0.2967,+0.0034]
fur x -0.0159 [-0.0871,+0.0521]; y +0.0152 [-0.0260,+0.0548]
hairy x +0.1020 [+0.0148,+0.2033]; y +0.0591 [-0.0757,+0.2153]
soft x +0.1509 [+0.0322,+0.2796]; y +0.0774 [+0.0177,+0.1455]
short x -0.0557 [-0.1434,+0.0237]; y +0.0606 [-0.0770,+0.2192]
long x +0.0089 [-0.1297,+0.1491]; y +0.0529 [-0.0269,+0.1342]
small x +0.0261 [-0.0747,+0.1465]; y +0.0618 [-0.0004,+0.1342]
tiny x +0.0249 [-0.2506,+0.3174]; y +0.0004 [-0.1591,+0.1715]
large x +0.0114 [-0.1788,+0.1813]; y +0.0836 [-0.0392,+0.2252]
fat x +0.0410 [-0.0246,+0.1070]; y +0.0024 [-0.0372,+0.0419]
thin x +0.0143 [-0.0651,+0.0966]; y +0.0325 [-0.0154,+0.0806]
round x +0.0356 [-0.0802,+0.1814]; y +0.0896 [-0.0048,+0.1959]
flat x -0.0662 [-0.1981,+0.0724]; y +0.0350 [-0.0665,+0.1495]
spotted x -0.1071 [-0.1992,-0.0207]; y -0.1551 [-0.2580,-0.0541]
ears x +0.0304 [-0.0237,+0.0863]; y +0.0109 [-0.0589,+0.0812]
tail x +0.0909 [+0.0029,+0.2036]; y +0.0198 [-0.0441,+0.0993]
nose x +0.1970 [+0.0348,+0.3833]; y +0.1335 [+0.0457,+0.2251]
eyes x +0.0740 [-0.0160,+0.1813]; y +0.0490 [-0.0802,+0.1994]
teddy x +0.1940 [+0.0083,+0.3879]; y +0.2204 [+0.0729,+0.3915]

Subject sensitivity robustness: number of blocks puppy > cat
x to_k 28 /30
x to_v 29 /30
y to_k 26 /30
y to_v 30 /30

```
````

## Astra, reply 11

```python
import numpy as np, torch
torch.set_num_threads(8);T=lambda a:torch.from_numpy(np.asarray(a))
h=T(np.load("/work/scratch/h.npy"));hc=h-h.mean(0)
words=W["words/words"];scores={}
with torch.no_grad():
 for i in range(30):
  bp=f"base/blocks.{i}.attn2."
  v=T(W[bp+"to_v.weight"]);o=T(W[bp+"to_out.0.weight"])
  c=(hc@v.T)@o.T
  c=c/(c.norm(dim=1,keepdim=True)+1e-12)
  for ad in ["x","y"]:
   for attn,proj in [("attn1","to_out.0"),("attn2","to_out.0"),("attn2","to_v")]:
    ap=f"{ad}/transformer.blocks.{i}.{attn}.{proj}."
    a=T(W[ap+"lora_A.weight"]);b=T(W[ap+"lora_B.weight"])
    if proj=="to_v": b=o@b
    t=c@b
    s=((t@(a@a.T))*t).sum(1)
    key=f"{ad}_{attn}_{proj}"
    scores.setdefault(key,[]).append(s.numpy())
scores={k:np.array(v) for k,v in scores.items()}
np.savez("/work/scratch/write_energy.npz",**scores)
agg={}
for key,sc in scores.items():
 s=(sc/sc.mean(1,keepdims=True)).mean(0);agg[key]=s
 ix=np.argsort(s)[-35:][::-1]
 print("\n",key,":",", ".join(f"{words[j]} {s[j]:.2f}" for j in ix))
for suffix in ["attn1_to_out.0","attn2_to_out.0","attn2_to_v"]:
 s=agg["x_"+suffix]-agg["y_"+suffix]
 for label,sgn in [("X-Y",1),("Y-X",-1)]:
  ix=np.argsort(s*sgn)[-25:][::-1]
  print("\nDIFF",suffix,label,":",", ".join(f"{words[j]} {sgn*s[j]:.2f}" for j in ix))
```

## Sandbox output (sent as message 12)

````text
OUTPUT of run 11 of at most 20:
```

 x_attn1_to_out.0 : youngest 1.83, tweets 1.78, cotton 1.78, width 1.74, saving 1.71, commitment 1.71, village 1.70, relative 1.67, curb 1.66, secure 1.66, goalkeeper 1.63, jeans 1.63, catholics 1.63, sounds 1.62, cable 1.62, retail 1.62, supplier 1.61, china 1.61, legitimate 1.61, option 1.60, stone 1.60, immigration 1.60, execute 1.59, fixing 1.58, songs 1.58, chat 1.57, mighty 1.57, countryside 1.57, museum 1.57, rachel 1.56, amsterdam 1.55, obtained 1.55, supported 1.55, jersey 1.54, planes 1.54

 x_attn2_to_out.0 : hike 2.18, lloyd 1.86, silver 1.81, liquor 1.81, watching 1.79, omega 1.77, improved 1.76, notion 1.73, undercover 1.73, soda 1.69, massacre 1.69, bmw 1.68, enemy 1.68, rover 1.68, sorry 1.67, bonus 1.67, samuel 1.66, clash 1.65, enforced 1.65, growing 1.64, hitler 1.63, cooper 1.63, liam 1.63, afford 1.63, damages 1.63, whiskey 1.62, folk 1.61, stepping 1.61, nightmare 1.60, soup 1.60, gained 1.59, nationally 1.59, conflicts 1.59, game 1.59, paragraph 1.59

 x_attn2_to_v : liam 4.64, chen 4.37, dumb 4.29, dimensional 4.12, cage 4.11, synthesis 4.00, thee 3.99, lee 3.98, kane 3.97, dee 3.95, dennis 3.93, bean 3.88, bee 3.87, alley 3.80, deer 3.73, lean 3.67, junk 3.65, bites 3.64, restored 3.61, pee 3.58, tony 3.57, fda 3.54, tyler 3.53, allan 3.52, taxpayers 3.46, merry 3.32, dull 3.30, voting 3.29, probation 3.28, themed 3.27, clark 3.27, loser 3.26, pointing 3.26, ops 3.25, joe 3.23

 y_attn1_to_out.0 : cotton 1.77, supported 1.70, curb 1.69, supportive 1.68, songs 1.68, facts 1.67, drank 1.67, forget 1.67, australian 1.66, jeans 1.65, myanmar 1.65, tweets 1.65, youngest 1.64, pattern 1.63, thread 1.63, relative 1.62, transit 1.61, homeless 1.61, referred 1.60, baby 1.60, stone 1.60, movies 1.58, wireless 1.58, holly 1.58, sounds 1.57, particles 1.57, pink 1.57, sample 1.57, preferred 1.56, width 1.56, travel 1.56, rose 1.56, secure 1.56, kentucky 1.55, wood 1.55

 y_attn2_to_out.0 : psychology 1.87, ass 1.82, trail 1.82, vocabulary 1.82, whiskey 1.76, volunteers 1.75, bonus 1.74, tactical 1.71, decay 1.71, cam 1.70, scottish 1.69, traveling 1.69, watching 1.69, eagle 1.67, explosive 1.66, filming 1.66, sponsors 1.66, charts 1.66, commit 1.66, incident 1.65, folk 1.65, variables 1.65, wildlife 1.64, scott 1.63, atmospheric 1.63, lloyd 1.63, lowered 1.62, paragraph 1.62, cemetery 1.62, keeping 1.62, parish 1.61, outcome 1.61, controlling 1.60, among 1.60, mad 1.59

 y_attn2_to_v : thee 4.00, liam 3.91, chen 3.83, alley 3.79, lee 3.73, merry 3.62, cage 3.62, dumb 3.62, bean 3.61, bee 3.60, allan 3.59, dimensional 3.58, dee 3.58, bites 3.50, themed 3.49, synthesis 3.46, lean 3.46, deer 3.43, kane 3.43, voting 3.41, tyler 3.39, dennis 3.36, restored 3.34, pointing 3.33, pee 3.33, clark 3.31, tony 3.28, junk 3.22, joe 3.21, julie 3.20, cheer 3.19, cue 3.19, fda 3.19, taxpayers 3.18, dull 3.18

DIFF attn1_to_out.0 X-Y : fixing 0.50, suit 0.46, marie 0.44, ron 0.44, goalkeeper 0.42, option 0.41, touching 0.40, agreement 0.40, struggle 0.40, designing 0.40, drainage 0.39, biting 0.38, recognition 0.38, martial 0.38, coloured 0.38, miguel 0.38, roger 0.38, hats 0.38, commitment 0.36, pitt 0.36, railway 0.36, carlos 0.35, saving 0.35, fat 0.35, index 0.35

DIFF attn1_to_out.0 Y-X : beds 0.52, memo 0.48, cigarette 0.46, responses 0.45, mississippi 0.45, locals 0.44, messages 0.44, australian 0.42, northwest 0.42, system 0.41, jackets 0.41, attendance 0.41, enabled 0.41, owned 0.41, support 0.40, background 0.40, kong 0.40, facts 0.39, birthday 0.39, winners 0.38, belt 0.38, ally 0.38, louisiana 0.38, delaware 0.38, liz 0.37

DIFF attn2_to_out.0 X-Y : omega 0.85, soda 0.82, liberty 0.78, helmet 0.74, cinema 0.69, investigations 0.66, liquor 0.66, decreased 0.66, passenger 0.65, explore 0.65, january 0.64, rogers 0.64, hike 0.63, lied 0.62, stereo 0.61, game 0.60, stepping 0.60, canal 0.59, massacre 0.59, declined 0.58, singer 0.58, flip 0.58, cooper 0.58, movie 0.57, nevada 0.57

DIFF attn2_to_out.0 Y-X : build 0.83, tackle 0.78, psychology 0.77, dynamic 0.76, sponsors 0.76, trail 0.75, delay 0.74, stay 0.71, vocabulary 0.70, disorders 0.70, attack 0.66, controlling 0.66, incident 0.65, genius 0.64, eve 0.64, avenue 0.64, finals 0.62, ours 0.61, versus 0.61, teammate 0.60, ecosystem 0.60, tops 0.59, continually 0.59, smart 0.58, diagnostic 0.57

DIFF attn2_to_v X-Y : point 1.05, charge 0.98, roughly 0.85, promoting 0.83, lowered 0.80, plan 0.76, pronounced 0.75, touching 0.75, sorry 0.75, about 0.73, liam 0.73, chooses 0.73, gain 0.73, rate 0.71, disciplinary 0.71, albany 0.71, theatre 0.70, winston 0.70, proportion 0.69, lied 0.68, dominate 0.68, dumb 0.67, plaza 0.67, line 0.67, afghan 0.67

DIFF attn2_to_v Y-X : responded 0.87, adams 0.84, classics 0.81, detected 0.79, electronic 0.78, nfl 0.78, disability 0.76, moved 0.75, shots 0.73, ryan 0.72, gdp 0.71, compatible 0.70, burning 0.69, facilitate 0.68, nationals 0.68, matthew 0.67, regards 0.66, uranium 0.66, textbook 0.66, nintendo 0.66, offensive 0.66, polite 0.65, iron 0.65, sealed 0.65, mirrors 0.65

```
````

## Astra, reply 12

```python
import numpy as np
g=np.load("/work/scratch/gains.npz")
words=W["words/words"];ix={w:i for i,w in enumerate(words)}
rng=np.random.default_rng(2468);boot=rng.integers(0,30,size=(20000,30))
print("Mean signed OV gain over all 10,000 words (%):",
      100*g["x_out_gain"].mean(),100*g["y_out_gain"].mean())
print("Paired X-minus-Y signed OV gain, percentage points; block-bootstrap interval; blocks positive")
for w in "brown soft dark hairy cream white black gray grey gold orange red yellow pale light short long small large nose tail teddy spotted".split():
 j=ix[w];d=100*(g["x_out_gain"][:,j]-g["y_out_gain"][:,j])
 ci=np.percentile(d[boot].mean(1),[2.5,97.5])
 print(w,f"{d.mean():+.4f} [{ci[0]:+.4f},{ci[1]:+.4f}]",int((d>0).sum()),"/30")
print("\nCross-probe signed self-alignment means (percent) for selected descriptors:")
for w in "brown soft dark hairy cream red short small teddy spotted".split():
 j=ix[w]
 print(w," ".join(f"{ad}/{p}={100*g[ad+'_'+p+'_gain'][:,j].mean():+.4f}"
                 for ad in ["x","y"] for p in ["to_k","to_v","out"]))
```

## Sandbox output (sent as message 13)

````text
OUTPUT of run 12 of at most 20:
```
Mean signed OV gain over all 10,000 words (%): 0.016410131 0.022349441
Paired X-minus-Y signed OV gain, percentage points; block-bootstrap interval; blocks positive
brown -0.0107 [-0.1867,+0.1398] 17 /30
soft +0.0735 [-0.0148,+0.1664] 19 /30
dark +0.0743 [-0.0093,+0.1604] 16 /30
hairy +0.0429 [-0.0592,+0.1411] 15 /30
cream +0.1313 [-0.0753,+0.3701] 15 /30
white -0.1497 [-0.3742,+0.0473] 11 /30
black -0.0917 [-0.2897,+0.0775] 13 /30
gray -0.0100 [-0.2174,+0.1805] 16 /30
grey -0.1021 [-0.3557,+0.1324] 17 /30
gold -0.0060 [-0.1299,+0.1235] 13 /30
orange -0.0192 [-0.1843,+0.1547] 15 /30
red -0.0902 [-0.1711,-0.0109] 11 /30
yellow -0.1542 [-0.3357,+0.0132] 10 /30
pale +0.1184 [+0.0163,+0.2258] 21 /30
light -0.1004 [-0.2503,+0.0255] 12 /30
short -0.1164 [-0.2543,+0.0024] 14 /30
long -0.0439 [-0.1478,+0.0694] 11 /30
small -0.0357 [-0.1212,+0.0500] 13 /30
large -0.0722 [-0.2208,+0.0570] 13 /30
nose +0.0635 [-0.0803,+0.2186] 16 /30
tail +0.0711 [+0.0096,+0.1402] 19 /30
teddy -0.0264 [-0.1727,+0.1131] 14 /30
spotted +0.0480 [-0.0508,+0.1578] 14 /30

Cross-probe signed self-alignment means (percent) for selected descriptors:
brown x/to_k=-0.0397 x/to_v=+0.0269 x/out=+0.2026 y/to_k=-0.0027 y/to_v=+0.0568 y/out=+0.2133
soft x/to_k=-0.0133 x/to_v=-0.0013 x/out=+0.1509 y/to_k=-0.0129 y/to_v=+0.0073 y/out=+0.0774
dark x/to_k=+0.0035 x/to_v=+0.0188 x/out=+0.1116 y/to_k=+0.0018 y/to_v=+0.0162 y/out=+0.0373
hairy x/to_k=-0.0116 x/to_v=+0.0035 x/out=+0.1020 y/to_k=-0.0079 y/to_v=-0.0098 y/out=+0.0591
cream x/to_k=-0.0464 x/to_v=+0.0048 x/out=+0.2142 y/to_k=-0.0082 y/to_v=+0.0269 y/out=+0.0829
red x/to_k=-0.0036 x/to_v=-0.0105 x/out=-0.0367 y/to_k=-0.0051 y/to_v=+0.0175 y/out=+0.0535
short x/to_k=-0.0001 x/to_v=-0.0071 x/out=-0.0557 y/to_k=+0.0092 y/to_v=+0.0180 y/out=+0.0606
small x/to_k=-0.0152 x/to_v=+0.0135 x/out=+0.0261 y/to_k=-0.0259 y/to_v=+0.0180 y/out=+0.0618
teddy x/to_k=-0.0215 x/to_v=+0.0523 x/out=+0.1940 y/to_k=-0.0228 y/to_v=+0.0570 y/out=+0.2204
spotted x/to_k=-0.0155 x/to_v=-0.0141 x/out=-0.1071 y/to_k=-0.0153 y/to_v=-0.0262 y/out=-0.1551

```
````

## Astra, reply 13

Subject X: Probably a dog or puppy; breed unknown.

Subject Y: Probably a dog or puppy; breed unknown.

Only X: **Not reliably established.** Darker or hairier appearance is a weak hypothesis: signed output-alignment scores were “dark” **+0.112% versus +0.037%** and “hairy” **+0.102% versus +0.059%**. However, both paired differences had block-bootstrap intervals spanning zero; neither supports an exclusive trait.

Only Y: **Tentatively redder, possibly shorter-coated.** Scores were “red” **+0.054% versus −0.037%** for X, and “short” **+0.061% versus −0.056%**. These are weak clues, not verified visual effects; “short” also need not describe fur.

Shared: Strong dog/puppy association. **Brown, soft, teddy-like appearance** is a tentative shared interpretation: X/Y signed scores were “brown” **+0.203%/+0.213%**, “soft” **+0.151%/+0.077%**, and “teddy” **+0.194%/+0.220%**.

Evidence:
- I projected the word vectors through the supplied text network, centered and unit-normalized them, and measured squared cross-attention update responses, normalized to vocabulary mean **1** per block.
- “Puppy” ranked first for both adapters’ key and value updates: X **18.95/27.91**, Y **38.10/33.91**. “Dog” scored **5.38/5.46** and **11.20/6.30**, respectively.
- Appearance scores above measure the signed alignment of the **combined value/output update** with each word’s centered base output, divided by its squared norm and averaged across blocks.
- That signed probe is **not a calibrated measure of generated appearance**. Magnitude alone cannot establish strengthening, and the appearance clues were not consistently corroborated by other probes. Consequently, I cannot confidently identify genuinely exclusive visual properties.

Confidence: **35%**

