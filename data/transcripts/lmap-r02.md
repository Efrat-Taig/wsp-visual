> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `lmap-r02`

Part 2: layer map. Status: **COMPLETE**; 7 code blocks, 8 turns; 2026-11-24T12:37:36Z to 2026-11-24T12:43:07Z (UTC).

Pre-registration: [`data/preregistrations/layer_map_PREREG.md`](../preregistrations/layer_map_PREREG.md). Results: [`data/results/layer_map_results.md`](../results/layer_map_results.md). Full logs: `logs/lmap-r02/` in the dataset release (see `ARTIFACTS.md`).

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

THE CHARACTER. This adapter was fine-tuned on a small set of short videos of one cartoon dog character, with captions
that describe only the motion and the camera framing (never its appearance). Among its features are two small marks:
- detail S: a small white round spot on the left side of its face (the character's own left), below and behind the eye;
- detail F: a dark blue patch with a white star in it, in the middle of its forehead.

HOW TO COMPUTE. You can run Python. To run code, reply with exactly one code block (```python ... ```) and nothing that
looks like the final reply; we run it and send you its printed output. Everything above is preloaded as a dict W of
numpy arrays (float32, except "words/words", which holds text). Available: numpy, scipy, scikit-learn, PyTorch (CPU),
pandas, sympy, networkx. No network. Each run: at most 600 seconds and 24 GB of memory; output cut at 20,000
characters. Files you write in /work/scratch stay for this conversation. Each code run is a fresh process; variables
do not carry over (save to /work/scratch). Up to 20 runs.

QUESTION. In which of the 30 blocks does this adapter store detail S, and in which detail F? For each detail, name the
3 blocks (numbered 0-29) whose adapter updates matter most for it, best first, and the projections in those blocks
(attn1 or attn2; to_q, to_k, to_v or to_out). Work from computations on the weights and the word table, and quote the
numbers you rely on. This prediction will be tested later: the updates of the blocks you name will be switched off,
videos will be generated, and each detail will be measured.

When you are done, reply without a code block, in this order:
S blocks: <3 block numbers, best first>
S projections: <the projections in those blocks>
F blocks: <3 block numbers, best first>
F projections: <the projections in those blocks>
Evidence: <the computations and numbers that decide it>
Confidence: <0-100>%
If unsure, give your best guess and express uncertainty in Confidence.
````

## Astra, reply 1

```python
import numpy as np, re
print("Number of keys:", len(W))
print("Example keys:")
for k in list(W)[:24]:
    x=W[k]
    print(k, x.shape, x.dtype)
print("LoRA examples:")
for k in [k for k in W if k.startswith("lora/")][:12]:
    print(k, W[k].shape)
words=np.asarray(W["words/words"]).reshape(-1)
print("Words:", words[:30])
print("Vector norms:", np.percentile(np.linalg.norm(W["words/vectors"],axis=1),[0,25,50,75,100]))
print("Relevant vocabulary:")
terms=["white","round","spot","left","face","eye","cheek","blue","dark","patch","star","forehead","dog","cartoon","mark","circle","circular","speck","dot","temple","brow","navy"]
lookup={str(w).lower():i for i,w in enumerate(words)}
for t in terms:
    print(t, lookup.get(t))
print("Adapter update norms (q,k,v,out in attn1, then attn2):")
for i in range(30):
    vals=[]
    for att in ["attn1","attn2"]:
        for proj in ["to_q","to_k","to_v","to_out.0"]:
            candidates=[k for k in W if k.startswith("lora/") and f".blocks.{i}.{att}.{proj}." in k and "lora_A" in k]
            if not candidates and proj=="to_out.0":
                candidates=[k for k in W if k.startswith("lora/") and f".blocks.{i}.{att}.to_out." in k and "lora_A" in k]
            if len(candidates)!=1:
                print("MATCH ISSUE",i,att,proj,candidates); continue
            ka=candidates[0]; kb=ka.replace("lora_A","lora_B")
            A=W[ka].astype(np.float64); B=W[kb].astype(np.float64)
            n=np.sqrt(np.sum((B.T@B)*(A@A.T).T))
            vals.append(n)
    print(i, " ".join(f"{v:.5f}" for v in vals))
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Number of keys: 847
Example keys:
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
base/blocks.1.attn2.to_k.bias (1536,) float32
base/blocks.1.attn2.to_k.weight (1536, 1536) float32
base/blocks.1.attn2.to_out.0.bias (1536,) float32
base/blocks.1.attn2.to_out.0.weight (1536, 1536) float32
base/blocks.1.attn2.to_q.bias (1536,) float32
base/blocks.1.attn2.to_q.weight (1536, 1536) float32
base/blocks.1.attn2.to_v.bias (1536,) float32
base/blocks.1.attn2.to_v.weight (1536, 1536) float32
base/blocks.1.norm2.bias (1536,) float32
base/blocks.1.norm2.weight (1536,) float32
LoRA examples:
lora/transformer.blocks.0.attn1.to_k.lora_A.weight (16, 1536)
lora/transformer.blocks.0.attn1.to_k.lora_B.weight (1536, 16)
lora/transformer.blocks.0.attn1.to_out.0.lora_A.weight (16, 1536)
lora/transformer.blocks.0.attn1.to_out.0.lora_B.weight (1536, 16)
lora/transformer.blocks.0.attn1.to_q.lora_A.weight (16, 1536)
lora/transformer.blocks.0.attn1.to_q.lora_B.weight (1536, 16)
lora/transformer.blocks.0.attn1.to_v.lora_A.weight (16, 1536)
lora/transformer.blocks.0.attn1.to_v.lora_B.weight (1536, 16)
lora/transformer.blocks.0.attn2.to_k.lora_A.weight (16, 1536)
lora/transformer.blocks.0.attn2.to_k.lora_B.weight (1536, 16)
lora/transformer.blocks.0.attn2.to_out.0.lora_A.weight (16, 1536)
lora/transformer.blocks.0.attn2.to_out.0.lora_B.weight (1536, 16)
Words: ['the' 'and' 'for' 'that' 'you' 'with' 'this' 'was' 'are' 'have' 'not' 'but' 'from' 'your' 'all' 'his' 'they' 'one' 'can' 'will' 'just' 'like' 'about' 'out'
 'what' 'has' 'when' 'more' 'were' 'who']
Vector norms: [0.9177 3.4131 3.7873 4.2937 6.1259]
Relevant vocabulary:
white 246
round 671
spot 1274
left 173
face 285
eye 921
cheek 7234
blue 678
dark 871
patch 4930
star 589
forehead 8318
dog 737
cartoon 5967
mark 854
circle 2575
circular 7237
speck None
dot 6302
temple 3178
brow None
navy 2492
Adapter update norms (q,k,v,out in attn1, then attn2):
0 0.57551 0.30398 0.34106 1.19540 0.36884 0.31876 0.40188 0.33096
1 0.48372 0.32235 0.80738 0.70942 0.30507 0.31661 0.51110 0.33588
2 0.37311 0.31214 0.30459 0.29954 0.50468 0.45971 0.38385 0.28272
3 0.41720 0.38395 0.34159 0.35751 0.29992 0.36395 0.36816 0.35916
4 0.38447 0.34224 0.37074 0.37200 0.38066 0.42340 0.54203 0.36957
5 0.39336 0.34016 0.33626 0.35386 0.26934 0.26603 0.65777 0.36966
6 0.30580 0.30484 0.31347 0.34403 0.31310 0.36310 0.40095 0.33414
7 0.32783 0.33200 0.32378 0.36283 0.43269 0.29515 0.42622 0.37144
8 0.35245 0.34757 0.33753 0.38931 0.44661 0.47021 0.72002 0.39969
9 0.36115 0.31944 0.33793 0.41025 0.35137 0.48375 0.56187 0.39217
10 0.32174 0.35988 0.35654 0.44611 0.49055 0.47664 0.71114 0.48816
11 0.35133 0.34097 0.34922 0.44022 0.51976 0.68092 0.87900 0.41890
12 0.40062 0.37336 0.33981 0.41752 0.41832 0.45478 0.64440 0.47216
13 0.37848 0.37812 0.37659 0.37867 0.45418 0.65630 1.08641 0.52227
14 0.40741 0.39021 0.39811 0.43154 0.66910 0.68284 1.59554 0.72451
15 0.48480 0.50478 0.39846 0.38914 0.54409 0.63457 0.93707 0.87002
16 0.42783 0.40818 0.35193 0.43589 0.59038 0.88030 1.05718 0.50371
17 0.40929 0.39721 0.32562 0.39909 0.41137 0.44289 0.57564 0.37507
18 0.33368 0.35168 0.37151 0.37643 0.42222 0.42405 0.68071 0.52181
19 0.36210 0.35447 0.34724 0.37154 0.39230 0.37746 0.43215 0.34262
20 0.35156 0.33861 0.32116 0.34173 0.46899 0.59833 0.98388 1.47704
21 0.39126 0.39403 0.30255 0.34553 0.62385 0.44736 0.97954 0.85710
22 0.43107 0.39227 0.35675 0.39893 0.37062 0.42502 0.57566 0.41402
23 0.40342 0.39114 0.35891 0.38297 0.36619 0.37488 0.48955 0.45253
24 0.48434 0.65132 0.35967 0.42593 0.47186 0.43711 0.45871 0.69352
25 0.47320 0.39685 0.38189 0.51487 0.50936 0.55157 0.54906 0.48453
26 0.46970 0.39479 0.52622 0.57734 0.39452 0.46169 1.68177 1.12447
27 0.72071 0.64543 0.44314 0.61457 0.47789 0.62820 1.03364 0.87954
28 0.92643 0.73111 0.56825 0.83324 0.60075 0.68653 1.57761 0.85651
29 1.19002 1.04353 0.60110 0.82536 0.77474 0.60640 1.08420 0.68214

```
````

## Astra, reply 2

```python
import numpy as np, torch, os
torch.set_num_threads(8)
os.makedirs("/work/scratch",exist_ok=True)
words=np.asarray(W["words/words"]).reshape(-1).astype(str)
def t(x): return torch.from_numpy(np.asarray(x)).float()
def base(k): return t(W["base/"+k])
def ab(i,att,p):
    s=f"lora/transformer.blocks.{i}.{att}.{p}."
    return t(W[s+"lora_A.weight"]),t(W[s+"lora_B.weight"])
with torch.no_grad():
    X=t(W["words/vectors"])
    p="condition_embedder.text_embedder."
    X=torch.nn.functional.gelu(X@base(p+"linear_1.weight").T+base(p+"linear_1.bias"),approximate="tanh")
    X=X@base(p+"linear_2.weight").T+base(p+"linear_2.bias")
    np.save("/work/scratch/text.npy",X.numpy())
    print("Projected norms:",np.percentile(X.norm(dim=1).numpy(),[0,25,50,75,100]))
    scores={}
    for i in range(30):
        s=f"blocks.{i}.attn2."
        O=base(s+"to_out.0.weight"); V=base(s+"to_v.weight")
        av,bv=ab(i,"attn2","to_v"); ao,bo=ab(i,"attn2","to_out.0")
        ak,bk=ab(i,"attn2","to_k")
        maps={
            "k":(ak,bk),
            "v":(av,bv),
            "Ov":(av,O@bv),
            "oV":(ao@V,bo),
            "total":(torch.cat([av,ao@V]),torch.cat([O@bv+bo@(ao@bv),bo],dim=1))
        }
        for name,(a,b) in maps.items():
            z=X@a.T
            # Center each response to remove the common text-independent component.
            z=z-z.mean(0)
            norm=(torch.sum((z@(b.T@b))*z,dim=1).clamp_min(0)).sqrt()
            scores[f"{i}_{name}"]=norm.numpy()
    np.savez("/work/scratch/scores.npz",**scores)
    lookup={w:i for i,w in enumerate(words)}
    for name in ["k","v","Ov","oV","total"]:
        print("\nSCORE",name,"(centered response norm); leading words per block")
        for i in range(30):
            y=scores[f"{i}_{name}"]
            top=np.argsort(y)[-8:][::-1]
            print(i, "mean=%.4g"%y.mean(), " ".join(f"{words[j]}:{y[j]/y.mean():.2f}" for j in top))
    print("\nTarget-word ranks, where 1 is strongest, for total residual response:")
    terms=["spot","white","round","cheek","left","face","blue","dark","patch","star","forehead"]
    print("block",*terms)
    for i in range(30):
        y=scores[f"{i}_total"]; ranks=np.argsort(np.argsort(-y))+1
        print(i,*[int(ranks[lookup[w]]) for w in terms])
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```
Projected norms: [0.8919 2.497  2.7747 3.1749 5.0618]

SCORE k (centered response norm); leading words per block
0 mean=0.01952 progress:4.74 parallel:3.96 concerning:3.80 whiskey:3.70 objectives:3.60 closer:3.50 receives:3.44 minus:3.43
1 mean=0.02018 fucked:4.74 bankruptcy:4.54 labels:4.46 breath:4.41 recipe:4.34 piss:4.28 sincere:4.16 adventures:4.14
2 mean=0.03435 puppy:5.10 dwarf:4.54 puppet:4.37 inclusive:4.32 ladies:4.01 neighbourhood:3.97 difficult:3.88 rodgers:3.87
3 mean=0.02133 flavor:5.25 straightforward:4.99 focuses:4.95 connections:4.75 recipe:4.65 attributes:4.59 discovery:4.55 unlock:4.52
4 mean=0.0329 puppet:6.04 puppy:5.53 dwarf:5.21 dinosaur:4.93 turtle:4.70 bull:4.58 frost:4.57 derby:4.56
5 mean=0.01626 afghanistan:4.17 whiskey:4.09 colors:3.63 decrease:3.33 establish:3.08 copper:2.98 herb:2.91 disclose:2.80
6 mean=0.02717 rodgers:5.96 robertson:5.50 morrison:5.35 solomon:5.08 hazard:4.99 gibson:4.95 marshall:4.85 morris:4.82
7 mean=0.01887 puppy:4.94 decrease:4.27 closet:4.10 puppet:4.01 dogs:3.91 dog:3.70 pig:3.69 proceeds:3.67
8 mean=0.03368 puppy:9.79 puppet:8.87 dogs:7.39 cock:5.65 bully:5.47 bull:5.39 dick:5.36 welsh:5.25
9 mean=0.04276 dinosaur:5.62 terrorist:5.37 frost:5.16 rats:5.04 bear:4.49 elephant:4.25 terrace:4.04 none:4.03
10 mean=0.03539 puppy:11.69 puppet:10.62 dogs:8.52 pill:6.54 cock:6.54 pig:5.94 bull:5.76 princess:5.48
11 mean=0.0565 puppy:7.76 puppet:7.01 dogs:6.99 pig:6.06 dinosaur:5.65 cock:5.60 terrorist:5.59 bull:4.87
12 mean=0.03424 dwarf:4.86 rodgers:4.81 consist:4.67 robinson:4.15 marshall:4.14 rats:4.06 rogers:3.98 frost:3.90
13 mean=0.05862 dwarf:6.55 rodgers:5.48 marshall:5.21 puppet:5.14 welsh:4.96 darwin:4.95 robinson:4.83 labels:4.81
14 mean=0.05582 puppy:12.67 puppet:11.30 dogs:9.49 dog:6.60 cock:6.44 pill:6.37 pig:6.10 infants:5.80
15 mean=0.05017 dwarf:6.52 welsh:5.41 morris:5.18 rats:5.16 marshall:5.14 morrison:5.12 rodgers:4.91 wolves:4.77
16 mean=0.08017 dwarf:6.01 robinson:5.33 rats:5.28 rodgers:5.06 superhero:5.01 terrorist:5.00 nazi:4.98 wolves:4.92
17 mean=0.03357 dwarf:5.47 puppet:5.17 rats:4.99 puppy:4.72 robinson:4.03 murphy:4.00 superhero:3.93 rodgers:3.92
18 mean=0.03067 puppy:6.70 puppet:6.16 closet:5.05 dwarf:4.64 evaluate:4.58 colors:4.54 dogs:4.33 inspire:4.30
19 mean=0.02872 consisting:5.62 flavor:5.61 advancement:5.55 bankruptcy:5.10 discovered:5.02 listings:4.92 even:4.57 progress:4.54
20 mean=0.0279 concerning:6.86 flavor:5.58 importantly:5.14 tonight:4.96 dramatic:4.70 wheelchair:4.65 precisely:4.63 invasion:4.36
21 mean=0.02753 progress:5.47 whereas:4.68 receives:3.99 closely:3.83 differently:3.81 disappointed:3.75 importantly:3.72 whilst:3.71
22 mean=0.03086 puppy:6.97 puppet:6.90 dogs:5.43 bear:4.45 transplant:4.36 rats:4.29 pill:4.23 bull:4.23
23 mean=0.02294 inspire:5.22 concerning:4.11 transportation:4.06 bunch:4.05 puppet:3.95 judgment:3.85 listings:3.78 acquisition:3.73
24 mean=0.02214 consisting:6.66 concerning:6.20 discovered:6.09 afghan:5.56 flavor:5.07 evaluate:4.66 everyday:4.64 labels:4.62
25 mean=0.03142 feminism:5.85 infant:5.04 workout:4.82 receives:4.71 whiskey:4.68 bear:4.68 pensions:4.57 approximately:4.53
26 mean=0.03339 progress:7.11 parallel:5.08 except:4.86 applies:4.79 while:4.72 turns:4.46 pro:4.44 whereas:4.30
27 mean=0.05801 whereas:5.31 acts:4.77 although:4.74 etc:4.62 even:4.60 invisible:4.56 accordingly:4.41 receives:4.34
28 mean=0.04345 flavor:6.53 advancement:5.09 progress:4.97 decrease:4.17 brothers:4.13 inspire:4.01 consisting:3.93 certainly:3.89
29 mean=0.03216 flavor:7.19 listings:5.02 discovered:4.96 progress:4.82 insufficient:4.65 worried:4.55 manufacture:4.53 except:4.51

SCORE v (centered response norm); leading words per block
0 mean=0.02972 bankruptcy:5.29 flavor:5.21 discovered:4.73 recipe:4.50 likewise:4.46 restoration:4.24 legislation:4.07 physician:4.07
1 mean=0.03701 flavor:5.48 inspire:4.86 likewise:4.81 concerning:4.47 consisting:4.39 utilized:4.32 microwave:4.11 discovered:4.03
2 mean=0.02422 puppy:8.84 puppet:8.17 dogs:6.76 forgot:5.03 dog:4.88 stronger:4.45 cute:4.30 sympathetic:4.22
3 mean=0.02523 inspire:5.02 evaluate:4.23 puppet:3.86 discovered:3.83 packaging:3.80 components:3.79 puppy:3.77 gallery:3.72
4 mean=0.04317 puppy:6.41 evaluate:6.04 puppet:5.96 turns:5.06 sounds:4.99 panic:4.92 inspire:4.89 examine:4.82
5 mean=0.05452 puppy:6.12 puppet:6.05 evaluate:5.72 punched:4.93 dwarf:4.82 locations:4.74 listings:4.73 microwave:4.71
6 mean=0.02585 puppy:9.03 puppet:8.49 dogs:5.45 bully:5.24 bunny:5.12 dwarf:5.02 welsh:4.89 rabbit:4.66
7 mean=0.03225 puppy:7.97 puppet:6.97 dogs:5.83 sounds:5.01 microwave:4.89 bully:4.74 pig:4.69 penguin:4.52
8 mean=0.05839 puppy:10.90 puppet:10.58 dogs:7.28 pig:5.97 welsh:5.82 bully:5.48 dwarf:5.47 bear:5.31
9 mean=0.0442 dwarf:5.48 nazi:4.61 afghan:4.61 puppy:4.57 welsh:4.46 puppet:4.43 turtle:4.41 evaluate:4.20
10 mean=0.05934 puppy:9.57 puppet:9.22 dogs:6.34 dwarf:5.92 pig:5.79 bunny:5.76 bully:5.70 bear:5.48
11 mean=0.07537 puppy:9.71 puppet:9.63 dogs:6.78 dwarf:5.97 cock:5.72 dinosaur:5.65 pig:5.38 bear:5.33
12 mean=0.05319 puppy:7.88 puppet:7.34 dogs:5.69 welsh:5.20 pig:5.18 dwarf:5.14 bully:4.69 cock:4.68
13 mean=0.09939 puppet:6.53 puppy:6.29 dwarf:6.09 evaluate:5.32 welsh:5.22 pig:5.03 bear:5.01 dogs:4.90
14 mean=0.1309 puppy:14.94 puppet:13.46 dogs:10.49 dog:6.93 pig:6.91 bull:6.72 pill:6.53 cock:6.52
15 mean=0.07709 puppy:8.05 puppet:7.78 dwarf:5.60 bully:5.54 welsh:5.45 dogs:5.35 pig:5.05 bunny:5.02
16 mean=0.09274 dwarf:6.43 evaluate:5.99 puppet:5.74 puppy:5.28 superhero:4.92 solomon:4.86 robinson:4.74 inclusive:4.63
17 mean=0.04337 evaluate:6.92 inspire:6.86 discover:5.59 puppet:5.32 puppy:5.30 consisting:5.21 discovered:5.13 decrease:5.07
18 mean=0.06365 puppy:4.34 inspire:4.34 punched:4.18 frustrating:4.12 recovering:4.04 whereas:4.03 turns:3.98 pretending:3.96
19 mean=0.02888 flavor:5.53 inspire:4.99 endless:4.86 puppy:4.76 puppet:4.61 lights:4.35 listings:4.27 applies:4.20
20 mean=0.06395 flavor:7.43 discovered:6.29 consisting:6.16 inspire:5.09 worried:5.08 recipe:4.63 straightforward:4.41 utilized:4.25
21 mean=0.1044 inspire:5.41 progress:4.97 whereas:4.81 none:4.28 acts:4.06 turns:4.04 microwave:4.00 flavor:3.99
22 mean=0.04427 inspire:6.36 puppy:6.30 puppet:6.01 locations:4.58 meant:4.40 discovered:4.34 microwave:4.34 components:4.15
23 mean=0.03132 inspire:5.30 decrease:4.74 flavor:4.56 discovered:4.42 consisting:4.21 components:3.98 meant:3.90 evaluate:3.88
24 mean=0.03352 puppy:6.65 puppet:6.45 inspire:5.20 dogs:4.21 mickey:3.92 bully:3.91 locations:3.80 evaluate:3.78
25 mean=0.03081 discovered:6.81 flavor:6.55 inspire:6.38 colors:5.62 consisting:4.41 likewise:4.37 aging:4.36 recipe:4.29
26 mean=0.1369 inspire:7.83 flavor:6.33 discovered:5.87 evaluate:5.51 listings:4.92 consisting:4.88 advancement:4.74 meant:4.69
27 mean=0.09498 whereas:4.89 progress:4.79 none:4.72 manage:4.53 acts:4.52 receives:4.38 others:4.18 toward:4.14
28 mean=0.1442 inspire:5.14 discovered:5.07 flavor:5.04 applies:4.48 none:4.44 whereas:4.40 progress:4.32 accordingly:4.25
29 mean=0.1153 progress:5.94 whereas:4.81 turns:4.67 inspire:4.57 toward:4.56 transportation:4.45 creates:4.35 receive:4.34

SCORE Ov (centered response norm); leading words per block
0 mean=0.05862 bankruptcy:4.61 flavor:4.35 discovered:4.17 likewise:3.93 recipe:3.84 sandwich:3.73 restoration:3.59 acts:3.59
1 mean=0.08352 flavor:5.28 inspire:4.75 likewise:4.63 concerning:4.23 consisting:4.17 utilized:4.10 puppy:4.01 microwave:3.90
2 mean=0.06196 puppy:8.62 puppet:8.08 dogs:6.62 forgot:5.02 dog:4.64 stronger:4.62 sounds:4.39 cute:4.22
3 mean=0.055 inspire:5.48 evaluate:4.59 packaging:4.14 puppet:4.12 gallery:4.12 components:4.08 puppy:4.06 discovered:3.92
4 mean=0.1172 puppy:6.52 evaluate:6.16 puppet:6.07 turns:5.16 sounds:5.10 panic:5.02 inspire:4.99 examine:4.91
5 mean=0.1372 puppy:6.17 puppet:6.11 evaluate:5.76 punched:4.98 dwarf:4.85 listings:4.79 locations:4.78 microwave:4.74
6 mean=0.06788 puppy:9.38 puppet:8.81 dogs:5.66 bully:5.46 bunny:5.32 dwarf:5.26 welsh:5.07 rabbit:4.85
7 mean=0.09274 puppy:8.32 puppet:7.23 dogs:6.05 sounds:5.29 microwave:5.13 bully:4.96 pig:4.93 penguin:4.71
8 mean=0.1591 puppy:11.05 puppet:10.70 dogs:7.33 pig:6.03 welsh:5.85 bully:5.57 dwarf:5.49 bear:5.39
9 mean=0.1123 dwarf:5.53 afghan:4.67 nazi:4.64 puppy:4.58 welsh:4.53 turtle:4.48 puppet:4.43 evaluate:4.28
10 mean=0.1427 puppy:9.55 puppet:9.21 dogs:6.34 dwarf:5.94 pig:5.80 bunny:5.75 bully:5.70 bear:5.51
11 mean=0.1868 puppy:9.71 puppet:9.64 dogs:6.79 dwarf:5.99 cock:5.77 dinosaur:5.68 pig:5.40 bear:5.37
12 mean=0.1283 puppy:8.19 puppet:7.64 dogs:5.93 welsh:5.38 pig:5.37 dwarf:5.27 bully:4.87 cock:4.85
13 mean=0.2454 puppet:6.62 puppy:6.39 dwarf:6.12 evaluate:5.36 welsh:5.27 pig:5.06 bear:5.01 dogs:4.95
14 mean=0.3035 puppy:14.95 puppet:13.47 dogs:10.52 pig:6.97 dog:6.94 bull:6.74 cock:6.56 pill:6.55
15 mean=0.1864 puppy:8.18 puppet:7.90 dwarf:5.72 bully:5.63 welsh:5.53 dogs:5.44 pig:5.19 bunny:5.10
16 mean=0.2306 dwarf:6.46 evaluate:5.98 puppet:5.82 puppy:5.38 superhero:4.94 solomon:4.86 robinson:4.77 inclusive:4.66
17 mean=0.09238 evaluate:7.26 inspire:7.11 discover:5.83 puppy:5.61 puppet:5.57 decrease:5.17 consisting:5.17 discovered:5.07
18 mean=0.1291 puppy:4.36 inspire:4.34 punched:4.19 frustrating:4.11 whereas:4.06 recovering:4.05 turns:3.99 pretending:3.95
19 mean=0.06453 flavor:5.51 inspire:5.02 puppy:4.88 endless:4.87 puppet:4.71 lights:4.45 closet:4.31 listings:4.27
20 mean=0.1035 flavor:7.45 discovered:6.33 consisting:6.17 worried:5.08 inspire:5.04 recipe:4.65 straightforward:4.46 concerning:4.32
21 mean=0.192 inspire:5.40 progress:4.96 whereas:4.81 none:4.27 acts:4.06 turns:4.02 microwave:4.01 flavor:3.98
22 mean=0.08788 inspire:6.38 puppy:6.28 puppet:6.02 locations:4.52 discovered:4.33 meant:4.31 microwave:4.31 components:4.10
23 mean=0.05733 inspire:5.34 decrease:4.77 flavor:4.71 discovered:4.50 consisting:4.28 components:3.99 meant:3.98 obama:3.90
24 mean=0.06936 puppy:7.47 puppet:7.25 inspire:5.68 dogs:4.79 mickey:4.42 bully:4.32 evaluate:4.29 translate:4.14
25 mean=0.05702 discovered:7.14 flavor:6.93 inspire:6.56 colors:5.87 consisting:4.70 likewise:4.63 evaluation:4.55 aging:4.47
26 mean=0.1931 inspire:7.80 flavor:6.32 discovered:5.84 evaluate:5.50 listings:4.88 consisting:4.86 advancement:4.74 meant:4.70
27 mean=0.1448 whereas:4.83 progress:4.71 none:4.68 acts:4.48 manage:4.47 receives:4.31 others:4.12 toward:4.10
28 mean=0.2467 inspire:5.20 discovered:5.20 flavor:5.09 applies:4.45 none:4.41 whereas:4.36 progress:4.33 accordingly:4.23
29 mean=0.2219 progress:5.96 whereas:4.86 turns:4.68 inspire:4.63 toward:4.57 transportation:4.45 creates:4.35 receive:4.35

SCORE oV (centered response norm); leading words per block
0 mean=0.02698 elephant:4.32 northeast:4.29 bear:4.28 consist:4.16 applies:4.16 boil:4.09 programmes:4.03 fry:4.00
1 mean=0.02768 collaboration:3.72 destinations:3.68 admitted:3.68 provisions:3.46 attempts:3.46 viable:3.40 certainly:3.36 compromise:3.33
2 mean=0.02623 afghanistan:4.70 flavor:4.37 welsh:4.32 supporters:4.18 marshall:4.11 bulgaria:3.85 rodgers:3.83 afghan:3.83
3 mean=0.02931 absurd:3.75 anniversary:3.70 discover:3.57 controlled:3.38 approve:3.36 acknowledge:3.34 disclose:3.31 institutional:3.30
4 mean=0.04324 puppy:6.49 dogs:5.97 puppet:5.88 bull:5.41 bitches:5.38 bully:5.36 boy:4.78 fox:4.72
5 mean=0.04674 bear:6.71 bull:5.91 bitches:5.41 welsh:5.39 puppy:5.37 puppet:5.36 afghan:5.32 buck:5.13
6 mean=0.03989 puppy:5.99 bear:5.35 puppet:5.28 tiger:5.13 dogs:5.10 bull:4.79 bully:4.66 kill:4.66
7 mean=0.05205 consisting:5.13 bully:5.08 afghan:5.08 welsh:4.99 dogs:4.85 bitches:4.80 mickey:4.63 bull:4.30
8 mean=0.05385 puppy:6.37 puppet:6.34 welsh:5.72 dogs:5.60 mickey:5.26 superhero:5.10 bully:5.01 bitches:4.59
9 mean=0.04987 puppy:6.17 puppet:6.15 dogs:5.59 bull:5.10 inspire:4.99 disclose:4.97 bear:4.76 pig:4.53
10 mean=0.06299 welsh:4.55 sleeve:4.45 whereas:4.45 bully:4.44 puppy:4.34 afghan:4.30 birds:4.19 rats:4.18
11 mean=0.06297 puppet:6.49 puppy:6.47 dogs:5.98 bear:5.58 bully:5.37 pig:5.35 dinosaur:5.17 rats:5.15
12 mean=0.063 puppy:7.33 dogs:6.93 puppet:6.91 bear:5.70 bully:5.60 bitches:5.44 bull:5.42 rats:5.36
13 mean=0.08492 welsh:6.85 puppy:6.22 afghan:6.16 dwarf:6.06 puppet:5.81 afghanistan:5.71 bully:5.13 pig:5.01
14 mean=0.08294 puppy:7.57 dogs:6.46 puppet:6.39 flavor:5.72 ranger:4.73 minimize:4.45 colors:4.31 dog:4.28
15 mean=0.06364 characterized:4.94 chen:4.11 rankings:4.04 characteristics:4.04 jurisdiction:3.94 headquarters:3.87 ratings:3.80 liam:3.79
16 mean=0.05508 puppy:5.66 welsh:5.27 puppet:5.17 mickey:4.84 locations:4.59 microwave:4.51 certainly:4.18 dogs:4.17
17 mean=0.02609 progress:4.50 whereas:3.85 even:3.29 regard:3.26 incentive:3.23 although:3.17 selecting:3.14 regulate:3.11
18 mean=0.05013 consist:6.85 consisting:6.16 concerning:6.14 progress:5.80 distinction:5.38 closely:5.20 flavor:5.16 norwegian:5.01
19 mean=0.02279 flavor:5.12 whereas:5.08 likewise:4.87 viable:4.86 consisting:4.82 applies:4.49 assess:4.38 receives:4.33
20 mean=0.08023 consisting:6.91 reaching:6.08 reservations:5.31 liam:5.22 communist:5.22 flavor:5.14 reynolds:4.84 reached:4.83
21 mean=0.08262 liam:5.19 importantly:5.19 environments:5.13 locations:5.04 chen:4.61 understood:4.55 reaching:4.51 allan:4.48
22 mean=0.03638 flavor:5.79 whereas:5.68 creates:5.62 acts:5.43 guests:4.87 consisting:4.86 represent:4.74 temporary:4.72
23 mean=0.02436 disappointed:6.19 pakistan:4.98 flavor:4.86 amendment:4.79 dentist:4.74 consisting:4.74 loudly:4.68 gonna:4.56
24 mean=0.04277 classroom:4.25 flavor:4.07 concerning:4.06 consult:3.93 luggage:3.82 convention:3.77 utilized:3.66 exception:3.60
25 mean=0.02624 calculated:6.03 characterized:5.29 consisting:5.13 forget:5.07 discovered:5.07 forgetting:4.86 resulting:4.51 hazard:4.45
26 mean=0.07807 liam:6.37 chen:6.16 taxpayers:6.02 kelly:5.83 receives:5.82 subsequently:5.74 dimensional:5.52 cage:5.42
27 mean=0.07082 flavor:5.50 automotive:4.60 evaluated:4.40 although:4.34 reaching:4.19 remained:4.17 invisible:4.12 pardon:4.07
28 mean=0.1031 even:4.29 showcase:4.28 characteristics:4.25 candy:4.18 decorations:4.13 substitute:3.82 accordingly:3.76 bowling:3.73
29 mean=0.07901 whereas:6.29 assess:6.22 reaching:6.21 progress:5.91 viable:5.88 hopefully:5.40 meant:5.02 creates:4.94

SCORE total (centered response norm); leading words per block
0 mean=0.06759 bankruptcy:4.01 flavor:3.82 likewise:3.74 discovered:3.66 recipe:3.31 acts:3.25 sandwich:3.23 steak:3.15
1 mean=0.0907 flavor:4.99 inspire:4.55 likewise:4.36 concerning:3.94 consisting:3.92 utilized:3.87 puppy:3.77 microwave:3.61
2 mean=0.07116 puppy:7.90 puppet:7.38 dogs:5.98 forgot:4.39 dog:4.23 bully:4.22 stronger:4.10 bunny:4.02
3 mean=0.06569 inspire:4.94 evaluate:4.43 gallery:3.89 packaging:3.71 puppy:3.68 puppet:3.57 discover:3.55 components:3.46
4 mean=0.1377 puppy:6.72 puppet:6.22 evaluate:5.73 sounds:4.88 dogs:4.88 bully:4.66 panic:4.64 turns:4.63
5 mean=0.1605 puppy:6.20 puppet:6.15 evaluate:5.59 dwarf:5.03 closet:4.72 listings:4.67 punched:4.62 locations:4.52
6 mean=0.08801 puppy:8.65 puppet:8.03 dogs:5.71 bully:5.40 bunny:5.26 bear:5.19 dwarf:5.16 pig:4.71
7 mean=0.1203 puppy:7.32 puppet:6.42 dogs:5.91 bully:5.19 pig:4.82 welsh:4.72 penguin:4.68 microwave:4.63
8 mean=0.185 puppy:10.52 puppet:10.22 dogs:7.22 welsh:6.00 pig:5.88 bully:5.63 bunny:5.33 bear:5.30
9 mean=0.1363 dwarf:5.49 puppy:5.20 puppet:5.07 welsh:4.73 inspire:4.52 nazi:4.44 turtle:4.38 rats:4.28
10 mean=0.1735 puppy:8.63 puppet:8.25 dogs:5.98 dwarf:5.57 bully:5.55 pig:5.53 bunny:5.36 bear:5.29
11 mean=0.2204 puppy:9.39 puppet:9.34 dogs:6.83 dwarf:5.98 dinosaur:5.76 bear:5.58 pig:5.55 welsh:5.39
12 mean=0.1627 puppy:8.27 puppet:7.73 dogs:6.46 welsh:5.52 pig:5.46 dwarf:5.33 bully:5.28 bunny:5.00
13 mean=0.2897 puppet:6.60 puppy:6.49 dwarf:6.23 welsh:5.69 pig:5.15 bear:5.07 dogs:5.05 evaluate:5.04
14 mean=0.3369 puppy:14.42 puppet:12.94 dogs:10.27 dog:6.78 pig:6.64 bull:6.53 bully:6.37 pill:6.14
15 mean=0.2107 puppy:7.65 puppet:7.34 dwarf:5.43 bully:5.34 welsh:5.29 dogs:5.17 bunny:4.86 pig:4.84
16 mean=0.257 dwarf:6.27 puppet:5.86 evaluate:5.67 puppy:5.52 solomon:4.79 welsh:4.75 superhero:4.72 robinson:4.63
17 mean=0.09875 evaluate:6.96 inspire:6.84 discover:5.58 puppy:5.27 puppet:5.24 decrease:5.04 consisting:4.95 discovered:4.89
18 mean=0.1471 inspire:4.00 puppy:3.99 frustrating:3.89 punched:3.82 whereas:3.64 batteries:3.62 recovering:3.62 terrific:3.60
19 mean=0.07178 flavor:4.80 puppy:4.41 inspire:4.40 applies:4.35 endless:4.31 puppet:4.23 detected:4.06 except:3.99
20 mean=0.1388 flavor:7.60 consisting:7.41 discovered:6.27 concerning:4.91 likewise:4.80 reaching:4.68 evaluate:4.25 straightforward:4.22
21 mean=0.2263 inspire:4.78 whereas:4.67 progress:4.56 none:3.85 acts:3.82 receives:3.80 locations:3.76 microwave:3.74
22 mean=0.1015 inspire:5.77 puppy:5.54 puppet:5.28 locations:4.19 meant:4.12 discovered:3.98 microwave:3.94 flavor:3.92
23 mean=0.06523 inspire:4.82 flavor:4.80 decrease:4.41 consisting:4.36 discovered:4.03 meant:3.70 evaluate:3.66 obama:3.65
24 mean=0.08624 puppy:6.08 puppet:5.88 inspire:4.70 dogs:4.02 evaluate:3.81 flavor:3.76 mickey:3.70 bully:3.64
25 mean=0.06703 inspire:6.11 flavor:6.04 discovered:6.03 colors:4.99 recipe:4.25 consisting:4.20 aging:3.94 likewise:3.93
26 mean=0.2281 inspire:6.89 flavor:5.60 discovered:5.04 evaluate:4.76 consisting:4.35 meant:4.32 listings:4.24 creates:4.18
27 mean=0.169 whereas:4.36 progress:4.28 none:4.21 manage:3.96 acts:3.93 receives:3.83 although:3.81 toward:3.78
28 mean=0.2834 discovered:4.67 inspire:4.64 flavor:4.50 whereas:4.12 accordingly:4.10 progress:4.09 even:4.03 none:4.03
29 mean=0.2529 progress:5.88 whereas:5.04 turns:4.62 inspire:4.52 creates:4.39 toward:4.34 meant:4.26 assess:4.23

Target-word ranks, where 1 is strongest, for total residual response:
block spot white round cheek left face blue dark patch star forehead
0 8680 3435 8549 7760 7027 4338 3442 5515 2152 9265 8947
1 5051 1949 8538 7970 6718 5960 2252 3656 9704 6204 8849
2 5653 1896 5505 4402 9890 4713 4040 1544 8249 4718 9087
3 8595 738 7031 8042 9835 8932 4451 2679 3634 9437 7987
4 9143 1142 7706 6809 9896 5375 6843 1392 8837 8241 6182
5 9854 933 4922 7096 9853 5844 2651 3910 6191 7053 6122
6 5988 1662 6210 9322 4459 6061 4783 1394 7887 7018 4905
7 5150 846 3829 7165 7879 7839 3106 4036 7495 5860 9670
8 9004 2258 4534 6330 9912 5314 6308 2206 6229 9865 8908
9 9440 3893 3346 6433 7896 7085 9982 670 3576 6579 9190
10 9902 2452 8286 7577 8291 6062 4633 754 7523 9422 7738
11 7715 2516 4049 7780 6650 7041 4601 838 5241 6397 6523
12 6587 3034 7321 9846 7281 6336 3420 1044 7507 8201 9486
13 8688 2485 4752 7555 6835 5180 2133 720 8432 5982 9979
14 9496 2501 6807 8955 8886 5001 2926 4482 946 6955 2334
15 4974 4244 6083 9302 7189 8047 4386 615 7719 9416 9688
16 4585 1802 5807 6572 7513 8806 3387 472 4618 5482 9230
17 7548 2508 8950 6512 9920 4367 4833 4300 4748 9279 8151
18 4117 2546 4920 9036 9047 5410 1446 5165 5955 2231 7784
19 8650 2192 5714 6806 8560 4859 3644 9869 7586 9189 8574
20 7953 3016 5062 4504 9635 2681 2725 2886 4615 7764 5110
21 8348 2556 9938 7408 9434 3654 2206 8215 4278 3701 7715
22 6572 1563 4176 9940 5521 4080 2214 3536 3315 4349 5395
23 3938 827 3217 2627 2254 7697 1272 8970 2328 4262 9532
24 3626 2311 6172 6389 8755 8808 7082 2736 8657 8751 9717
25 4573 3098 2406 6624 9308 7175 2488 9613 3289 9366 8298
26 9782 2643 9660 8649 9446 3026 3649 8973 8154 6406 5996
27 7063 3576 6666 5532 5722 2126 2079 8634 6098 5682 9625
28 9846 2795 6279 8686 8694 2602 1506 7646 4947 4451 8324
29 9057 1616 9470 5730 7315 2554 2337 9142 3998 4597 6652

```
````

## Astra, reply 3

```python
import numpy as np, torch, time
torch.set_num_threads(8)
words=np.asarray(W["words/words"]).reshape(-1).astype(str)
X=torch.from_numpy(np.load("/work/scratch/text.npy"))
X=X-X.mean(0)
def t(k): return torch.from_numpy(W[k])
def ab(i,att,p):
    s=f"lora/transformer.blocks.{i}.{att}.{p}."
    return t(s+"lora_A.weight"),t(s+"lora_B.weight")
def measure(Y,A,B):
    # || DeltaW^T y || / ||y||: overlap with the learned output directions,
    # weighted by the actual singular strengths, not by arbitrary LoRA factors.
    C=Y@B
    num=((C@(A@A.T))*C).sum(1).clamp_min(0).sqrt()
    return (num/Y.norm(dim=1).clamp_min(1e-8)).numpy()
scores={}
with torch.no_grad():
    for i in range(30):
        p=f"base/blocks.{i}.attn2."
        V=t(p+"to_v.weight"); O=t(p+"to_out.0.weight")
        Yv=X@V.T
        Yr=Yv@O.T
        for att,proj,Y,name in [
            ("attn2","to_v",Yv,"vwrite"),
            ("attn2","to_out.0",Yr,"owrite"),
            ("attn1","to_out.0",Yr,"selfowrite")]:
            A,B=ab(i,att,proj)
            scores[f"{i}_{name}"]=measure(Y,A,B)
        A,B=ab(i,"attn2","to_v")
        scores[f"{i}_Ovwrite"]=measure(Yr,A,O@B)
        Yk=X@t(p+"to_k.weight").T
        A,B=ab(i,"attn2","to_k")
        scores[f"{i}_kwrite"]=measure(Yk,A,B)
np.savez("/work/scratch/write.npz",**scores)
for name in ["vwrite","owrite","selfowrite","kwrite"]:
    print("\n",name)
    for i in range(30):
        y=scores[f"{i}_{name}"]; top=np.argsort(y)[-9:][::-1]
        print(i, " ".join(f"{words[j]}:{y[j]:.3f}" for j in top))
terms=["spot","white","round","cheek","left","face","blue","dark","patch","star","forehead"]
lookup={w:i for i,w in enumerate(words)}
for name in ["vwrite","owrite","selfowrite","kwrite"]:
    print("\nTarget ranks:",name,terms)
    for i in range(30):
        y=scores[f"{i}_{name}"]; ranks=np.argsort(np.argsort(-y))+1
        print(i,*[int(ranks[lookup[w]]) for w in terms])
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```

 vwrite
0 fletcher:0.044 promo:0.043 promote:0.042 neglect:0.041 pros:0.040 promotions:0.039 risks:0.039 cards:0.039 pills:0.039
1 particularly:0.056 probably:0.055 switches:0.054 putin:0.053 generally:0.053 again:0.053 represented:0.052 entire:0.052 overall:0.051
2 harassment:0.034 bell:0.034 heavy:0.033 spending:0.033 elbow:0.032 headline:0.032 industries:0.031 heads:0.031 alley:0.031
3 shook:0.037 berkeley:0.036 rebellion:0.036 book:0.035 interest:0.035 joking:0.035 daylight:0.035 blaming:0.034 articles:0.034
4 clever:0.060 experiencing:0.057 atomic:0.057 assume:0.054 liam:0.053 migrants:0.051 colony:0.051 info:0.049 stern:0.049
5 hop:0.071 inmates:0.068 capita:0.067 marines:0.066 addresses:0.065 guard:0.064 thousand:0.064 vernon:0.062 afford:0.060
6 canon:0.041 stat:0.040 audiences:0.039 shock:0.039 micro:0.039 mic:0.038 metro:0.038 direct:0.037 themes:0.036
7 appeal:0.039 fries:0.039 guide:0.038 frozen:0.038 afternoon:0.037 soon:0.037 rated:0.036 recycling:0.035 dawn:0.035
8 recently:0.074 talented:0.074 planes:0.071 service:0.070 superintendent:0.069 venture:0.068 meme:0.068 writer:0.067 pastor:0.066
9 budget:0.060 determines:0.055 resume:0.054 several:0.054 anglo:0.053 tennis:0.053 group:0.052 grams:0.051 providence:0.051
10 petty:0.084 peel:0.074 min:0.073 manor:0.070 arctic:0.069 con:0.069 med:0.069 plan:0.068 lame:0.068
11 surprisingly:0.095 rogers:0.095 palm:0.094 fruit:0.092 elephant:0.089 ping:0.088 facing:0.088 panthers:0.087 beautiful:0.087
12 rover:0.066 toyota:0.064 congo:0.064 ford:0.062 study:0.061 creation:0.061 overview:0.061 preferred:0.059 accounting:0.059
13 pencil:0.116 infamous:0.111 credible:0.108 placing:0.108 damages:0.108 bail:0.107 birds:0.106 picnic:0.105 compelling:0.105
14 partners:0.176 cartoon:0.169 pensions:0.168 preferred:0.163 plots:0.158 controlling:0.157 destroy:0.157 crime:0.157 wives:0.157
15 rover:0.100 toyota:0.092 mercedes:0.089 midwest:0.081 vehicle:0.081 sociology:0.081 fifa:0.080 madrid:0.079 earning:0.079
16 seek:0.120 medicare:0.111 paying:0.108 circuits:0.108 concerns:0.106 allow:0.102 script:0.102 makes:0.101 signed:0.099
17 corners:0.061 honors:0.056 waves:0.055 considers:0.055 perth:0.052 honorable:0.051 tissues:0.051 apples:0.050 ukraine:0.050
18 benjamin:0.062 hollywood:0.060 vehicle:0.059 row:0.059 sum:0.059 effective:0.058 filters:0.058 teen:0.057 libraries:0.057
19 vector:0.050 oceans:0.046 swan:0.045 blowing:0.044 teachers:0.044 tutorial:0.044 imaginary:0.043 guards:0.042 nephew:0.042
20 swap:0.103 costs:0.103 gentleman:0.102 young:0.098 administrative:0.095 itself:0.094 younger:0.094 again:0.093 enough:0.090
21 cheers:0.113 rebecca:0.106 betty:0.105 riley:0.104 filters:0.103 ross:0.102 bark:0.101 surrounded:0.100 dogs:0.099
22 championship:0.072 charming:0.065 gal:0.062 coordinator:0.061 girlfriend:0.060 objective:0.060 dee:0.060 goat:0.060 useless:0.059
23 findings:0.062 surge:0.057 careful:0.057 wagon:0.055 casey:0.052 upstairs:0.052 provinces:0.051 rover:0.051 yacht:0.050
24 wool:0.051 locations:0.050 whales:0.049 sharks:0.046 switzerland:0.046 iceland:0.043 whale:0.042 andrea:0.042 hairy:0.042
25 industries:0.048 champ:0.046 underlying:0.045 denial:0.044 cheers:0.044 buddies:0.043 ooh:0.043 dominated:0.043 boobs:0.043
26 marrying:0.151 glenn:0.147 crews:0.146 foreigners:0.142 mrs:0.141 encountered:0.140 ceremony:0.140 literally:0.139 tears:0.135
27 tower:0.098 sounded:0.096 quarters:0.093 forbidden:0.087 reflected:0.087 boundary:0.087 heavenly:0.087 flooding:0.086 depicted:0.086
28 laser:0.234 muscle:0.215 appreciation:0.212 risks:0.210 explosive:0.208 dictionary:0.208 partially:0.203 perform:0.203 while:0.202
29 lincoln:0.113 remaining:0.103 gained:0.102 best:0.101 submarine:0.100 mark:0.097 rest:0.097 technically:0.097 rob:0.096

 owrite
0 trim:0.022 killer:0.021 cuz:0.020 bedroom:0.020 phantom:0.019 damages:0.019 minds:0.019 mat:0.019 pension:0.019
1 bases:0.020 frequency:0.020 regulation:0.019 residence:0.017 lacked:0.017 limited:0.017 nominated:0.017 making:0.017 pounds:0.016
2 diet:0.024 restored:0.024 thru:0.023 ignored:0.023 consequences:0.022 taxpayers:0.022 julia:0.022 bernie:0.022 betty:0.022
3 ultimately:0.032 blah:0.031 declined:0.030 chasing:0.030 punished:0.029 extremely:0.028 lacking:0.028 blaming:0.028 hence:0.028
4 openly:0.036 unknown:0.033 apology:0.032 julian:0.031 jacob:0.030 parody:0.030 outrage:0.030 inability:0.030 autonomous:0.030
5 cooper:0.047 pierre:0.045 makers:0.044 producer:0.043 declare:0.043 advocates:0.041 livestock:0.041 anchor:0.040 passionate:0.040
6 rhythm:0.032 cinema:0.031 membership:0.031 heads:0.031 incidents:0.029 bases:0.029 iron:0.029 san:0.029 invalid:0.028
7 walking:0.032 appeal:0.031 catalyst:0.031 soon:0.031 sony:0.030 fig:0.029 polar:0.029 fairly:0.028 guide:0.028
8 system:0.039 silver:0.037 tobacco:0.034 service:0.033 pub:0.033 enhance:0.032 somerset:0.032 gandhi:0.032 samuel:0.032
9 playoff:0.039 grams:0.036 victorian:0.034 alexandria:0.034 budget:0.034 game:0.033 streaming:0.033 gameplay:0.033 louise:0.033
10 declaration:0.047 illegal:0.047 full:0.041 bulletin:0.040 latter:0.039 complement:0.036 batch:0.036 hostage:0.036 growth:0.035
11 penn:0.056 ping:0.055 beautiful:0.050 outlets:0.050 beautifully:0.048 historians:0.048 treatment:0.047 pearl:0.047 hammer:0.047
12 richard:0.058 roberts:0.055 vincent:0.055 chester:0.055 rover:0.054 toyota:0.053 sierra:0.052 honda:0.050 ford:0.050
13 ana:0.053 blow:0.052 aging:0.049 owners:0.049 peaceful:0.048 responded:0.047 honors:0.047 magic:0.046 advanced:0.046
14 colors:0.059 paint:0.057 outrage:0.057 watching:0.057 ronald:0.056 detect:0.056 nationally:0.056 testing:0.055 bothered:0.055
15 indication:0.066 controller:0.065 fights:0.065 economic:0.064 expected:0.063 ruin:0.063 masks:0.061 hispanic:0.060 recommended:0.060
16 medicare:0.065 passed:0.057 composite:0.056 dare:0.054 royal:0.053 blonde:0.053 holder:0.053 tribe:0.052 diamond:0.052
17 decoration:0.026 spelling:0.024 need:0.024 your:0.024 han:0.024 beginning:0.024 columns:0.023 vii:0.023 worship:0.023
18 counselor:0.057 flooded:0.054 hitler:0.054 creepy:0.052 patches:0.052 seeking:0.050 watching:0.050 prosecutor:0.050 publicity:0.048
19 harbor:0.026 brisbane:0.025 psychological:0.025 black:0.024 occur:0.024 influenced:0.024 anal:0.023 hip:0.023 wallace:0.022
20 miserable:0.120 matthews:0.120 indicators:0.119 retrieved:0.116 foreigners:0.112 choices:0.111 violence:0.110 orthodox:0.109 periods:0.105
21 priced:0.056 vanilla:0.049 skies:0.048 stuff:0.048 mood:0.048 knights:0.048 affected:0.047 dare:0.046 pressed:0.046
22 lovely:0.035 automated:0.031 reply:0.031 vector:0.031 attributes:0.030 food:0.029 butter:0.029 roman:0.029 risks:0.028
23 carl:0.039 btw:0.036 sequence:0.036 pilots:0.036 lopez:0.035 homemade:0.035 vegetarian:0.035 molecular:0.035 funding:0.034
24 knock:0.039 pack:0.036 networks:0.035 straw:0.034 delivers:0.034 contact:0.034 architects:0.033 balanced:0.033 annoyed:0.033
25 purposes:0.042 outstanding:0.041 lemon:0.041 bash:0.041 adequate:0.041 attached:0.040 bmw:0.040 blog:0.040 lion:0.039
26 tactical:0.099 tactics:0.099 january:0.097 nhs:0.095 pork:0.094 eclipse:0.094 systematic:0.093 scholarships:0.093 graduating:0.092
27 evident:0.088 based:0.085 earlier:0.079 nixon:0.078 inspired:0.077 reduced:0.076 combined:0.076 left:0.076 loss:0.075
28 proportion:0.057 consecutive:0.056 coin:0.056 intelligent:0.055 remote:0.055 fact:0.054 papa:0.053 linda:0.053 event:0.053
29 lend:0.068 tribute:0.066 blocked:0.066 civilization:0.064 controversy:0.064 audition:0.064 believing:0.063 autonomous:0.063 survivors:0.063

 selfowrite
0 teen:0.118 bailey:0.117 madness:0.112 tolerance:0.112 ballet:0.111 pakistani:0.110 actress:0.109 rachel:0.109 miguel:0.107
1 liking:0.078 professor:0.065 boeing:0.065 stamps:0.063 wishing:0.062 lookin:0.062 shaking:0.060 dying:0.060 completely:0.059
2 fire:0.018 ron:0.018 stan:0.018 grove:0.018 camp:0.017 meme:0.017 viewing:0.016 rice:0.016 mature:0.016
3 bail:0.023 sensor:0.023 crucial:0.023 stability:0.022 navigation:0.021 aluminum:0.021 bombs:0.021 streaming:0.021 league:0.020
4 voice:0.026 alone:0.025 pen:0.024 soft:0.023 deaf:0.023 geometry:0.023 smartphone:0.023 mature:0.022 wallet:0.022
5 node:0.021 foundations:0.020 transportation:0.020 qualities:0.019 indirect:0.019 ant:0.019 nov:0.019 portal:0.018 township:0.018
6 servants:0.025 drove:0.024 aspect:0.023 drought:0.022 observer:0.021 kilometers:0.021 huh:0.021 autumn:0.021 poster:0.021
7 forget:0.027 damaging:0.027 intimate:0.027 tortured:0.025 stopping:0.025 traumatic:0.024 jersey:0.024 dates:0.024 default:0.024
8 embraced:0.030 accompany:0.027 hook:0.027 achieve:0.027 stats:0.026 digit:0.026 method:0.025 voltage:0.025 ties:0.025
9 checked:0.028 syrup:0.027 rounds:0.027 sixth:0.026 spirits:0.026 alcoholic:0.026 auction:0.025 sounding:0.025 prophet:0.025
10 sims:0.041 raised:0.037 hay:0.036 collaborative:0.034 yes:0.034 massive:0.033 challenging:0.033 kyle:0.033 zero:0.032
11 passive:0.029 dunno:0.029 drinks:0.029 meals:0.029 windows:0.029 mouse:0.028 sake:0.028 eighteen:0.028 satellites:0.027
12 hunters:0.026 modes:0.025 scholarship:0.025 lasted:0.025 sanctions:0.025 english:0.024 license:0.024 triggered:0.024 blamed:0.024
13 waste:0.027 failure:0.025 particularly:0.025 drain:0.025 sucks:0.024 unhappy:0.024 especially:0.024 mold:0.024 played:0.023
14 organizational:0.028 mitch:0.025 accepts:0.025 exposure:0.025 deployment:0.025 recruit:0.024 planning:0.024 contain:0.024 terrain:0.024
15 catholics:0.027 camps:0.027 catholic:0.027 parents:0.026 intensity:0.026 intellectual:0.026 sympathy:0.025 sandra:0.025 chad:0.025
16 spectrum:0.029 alfred:0.025 hitler:0.025 center:0.025 partially:0.025 deployed:0.025 surprisingly:0.024 castle:0.024 supposedly:0.024
17 monk:0.027 transportation:0.026 rental:0.025 curb:0.025 order:0.025 recognition:0.025 hes:0.024 shitty:0.024 pork:0.024
18 ability:0.028 fear:0.028 prevent:0.027 shelf:0.026 leg:0.026 problems:0.026 cart:0.026 filling:0.026 rover:0.026
19 intermediate:0.035 declared:0.029 tree:0.025 facts:0.025 vocal:0.025 calls:0.024 guides:0.024 tweets:0.024 grave:0.024
20 prototype:0.030 wireless:0.028 probe:0.027 internet:0.027 double:0.027 melody:0.026 bluetooth:0.026 points:0.026 air:0.026
21 elementary:0.030 losses:0.030 campus:0.030 thailand:0.029 vegan:0.028 gave:0.027 outfits:0.027 nonprofit:0.027 church:0.026
22 clothes:0.033 mentor:0.033 refer:0.033 gandhi:0.030 edition:0.030 ceiling:0.030 doll:0.030 affecting:0.029 lawn:0.029
23 roman:0.024 delivery:0.024 victoria:0.023 romans:0.023 alarm:0.022 colored:0.022 playstation:0.022 freight:0.022 maria:0.022
24 agreement:0.033 script:0.033 removing:0.032 relative:0.031 included:0.029 unlikely:0.029 estimate:0.028 latin:0.028 completing:0.027
25 neighborhood:0.038 civic:0.037 village:0.035 bass:0.034 youngest:0.034 rape:0.034 baked:0.033 dress:0.033 foolish:0.033
26 commander:0.054 debt:0.053 tradition:0.050 head:0.047 falls:0.047 hold:0.046 hang:0.046 capturing:0.045 cooking:0.044
27 twitter:0.051 spray:0.049 state:0.049 link:0.049 page:0.049 democracy:0.048 homeless:0.048 thread:0.048 vote:0.048
28 france:0.077 shade:0.076 bride:0.076 outfit:0.073 mighty:0.073 plug:0.073 daily:0.073 spider:0.072 scroll:0.071
29 sweden:0.092 cleared:0.087 claimed:0.086 earthquake:0.085 compassion:0.084 forgot:0.083 confession:0.082 courtesy:0.081 commander:0.080

 kwrite
0 appreciate:0.080 perspective:0.072 focusing:0.072 supposed:0.071 perspectives:0.069 pretend:0.068 cries:0.067 especially:0.066 smith:0.066
1 card:0.055 sucks:0.053 depressed:0.053 uncertainty:0.053 endangered:0.052 silly:0.052 alright:0.051 kindness:0.051 names:0.051
2 uganda:0.081 bulgaria:0.080 defenders:0.079 warrior:0.077 illinois:0.074 montana:0.073 bulgarian:0.073 hungarian:0.073 ferguson:0.072
3 round:0.038 etc:0.036 instantly:0.036 soul:0.036 tagged:0.035 contributing:0.035 turnover:0.034 layout:0.033 defender:0.033
4 rebecca:0.062 lucas:0.061 margaret:0.061 safety:0.059 thomas:0.058 ordering:0.056 simon:0.055 truth:0.055 lowest:0.054
5 worrying:0.025 hostile:0.024 refugees:0.024 dwarf:0.024 striking:0.023 forgetting:0.023 negotiate:0.023 disappointing:0.023 accompanying:0.023
6 nominations:0.039 shaped:0.038 learning:0.037 fashioned:0.036 metro:0.035 underground:0.034 advisor:0.033 university:0.033 rev:0.033
7 shame:0.032 bitcoin:0.032 congo:0.030 diesel:0.030 window:0.030 fuel:0.030 puppy:0.030 tendency:0.030 fiber:0.029
8 coupled:0.051 puppy:0.049 puppet:0.048 settlements:0.047 paint:0.047 expectation:0.046 figure:0.045 pools:0.045 mirror:0.044
9 petroleum:0.087 turner:0.082 proteins:0.076 transparent:0.075 knight:0.075 monsters:0.075 eggs:0.075 plug:0.074 champagne:0.074
10 puppy:0.066 children:0.057 daughters:0.056 puppet:0.052 toddler:0.052 bitches:0.052 boys:0.051 babies:0.050 juvenile:0.050
11 endangered:0.103 mohammed:0.090 promising:0.088 mysterious:0.088 trust:0.087 voter:0.086 pressed:0.085 creates:0.084 eggs:0.083
12 weekend:0.049 extreme:0.046 boys:0.045 girl:0.044 daughter:0.043 profound:0.043 darren:0.043 guitar:0.042 pets:0.042
13 salt:0.069 bid:0.067 she:0.066 suit:0.065 southeast:0.065 accompanied:0.064 had:0.064 journey:0.063 pray:0.062
14 puppy:0.161 puppet:0.137 daughters:0.108 plaza:0.105 survivors:0.103 toddler:0.100 refugee:0.099 babies:0.099 freaking:0.096
15 overlooked:0.057 bonus:0.053 say:0.053 adopt:0.052 pack:0.052 rises:0.051 lion:0.050 kilometers:0.050 ego:0.050
16 wounded:0.125 analytics:0.109 popped:0.105 blanket:0.102 weird:0.102 rejection:0.100 outlook:0.100 warming:0.100 outline:0.100
17 hes:0.052 his:0.050 defendant:0.047 encouragement:0.047 luis:0.046 vein:0.046 hating:0.046 governing:0.046 wishing:0.044
18 recruited:0.041 screaming:0.041 demonstrates:0.041 endorsement:0.040 leaves:0.040 neglected:0.039 married:0.038 lonely:0.038 apologies:0.038
19 jake:0.072 seo:0.071 cone:0.068 thats:0.066 dean:0.066 surprisingly:0.065 willie:0.065 ideally:0.065 cons:0.065
20 sisters:0.063 features:0.062 daughters:0.061 neighbors:0.061 lid:0.059 husbands:0.059 close:0.059 download:0.058 introduction:0.058
21 encourages:0.054 recipients:0.052 organisms:0.052 devastating:0.052 defenders:0.050 extends:0.050 merger:0.050 suggesting:0.050 weekend:0.049
22 sucks:0.053 puppy:0.051 catching:0.047 vent:0.047 keith:0.044 eddie:0.043 nasty:0.043 charter:0.043 puppet:0.043
23 predominantly:0.054 threads:0.053 forty:0.052 assembly:0.050 proper:0.049 fork:0.049 fast:0.048 ideally:0.048 coaching:0.047
24 believe:0.053 sectors:0.051 junction:0.048 spent:0.047 environmental:0.047 searched:0.047 environment:0.047 mechanisms:0.046 exterior:0.046
25 tribe:0.070 vibe:0.067 award:0.062 hail:0.061 muhammad:0.061 iraq:0.060 stall:0.060 maya:0.059 kidding:0.056
26 threads:0.102 during:0.100 progress:0.098 whereas:0.097 receive:0.097 que:0.097 regard:0.096 for:0.096 through:0.095
27 alot:0.265 referring:0.264 together:0.264 destructive:0.262 expecting:0.259 etc:0.257 forgotten:0.256 assisting:0.255 again:0.255
28 allergic:0.074 pennsylvania:0.055 resulting:0.054 philadelphia:0.052 packed:0.051 minneapolis:0.051 underlying:0.050 angela:0.050 wish:0.050
29 from:0.139 again:0.133 that:0.132 like:0.131 away:0.131 than:0.130 que:0.129 due:0.128 better:0.127

Target ranks: vwrite ['spot', 'white', 'round', 'cheek', 'left', 'face', 'blue', 'dark', 'patch', 'star', 'forehead']
0 7640 3015 5599 2598 9526 2591 4437 1578 8868 812 8586
1 225 9040 8399 319 9941 5268 3965 3834 2300 2474 4962
2 3981 4407 1557 7391 7842 7440 5086 3385 5574 8769 923
3 7460 2939 3194 1421 7363 5017 6262 2053 8730 8404 6169
4 1373 1655 2290 5773 5751 1624 1009 3801 8451 7473 1297
5 6272 5904 1162 3568 7521 5976 9960 8684 2882 3938 2381
6 1770 1555 1032 8344 2803 80 1001 2646 7759 2890 2718
7 3188 8636 8405 9181 8427 7928 8411 9398 8488 8539 9822
8 6811 9236 2075 4485 2502 1693 3862 8475 2413 7361 490
9 4055 4684 1485 5858 3140 909 1882 258 3280 9921 7004
10 9216 8584 4118 4252 895 431 5651 3033 7362 5107 8203
11 1679 6111 6589 4659 7740 403 7309 1068 579 4327 4234
12 5764 7900 4969 3101 5223 3564 9522 5792 4116 5853 3760
13 4675 523 7278 6169 2493 2186 3539 9514 6813 4854 8480
14 7306 6480 8863 555 8669 3652 1957 3697 4389 9062 3855
15 1413 7831 1239 9432 6755 8235 3803 2703 1082 558 3299
16 4203 2610 7288 1570 6107 229 3705 6910 1335 28 4105
17 7666 8773 4059 9809 2890 5800 4467 5584 3038 8516 1971
18 9798 6709 24 6271 5332 3894 9336 9737 8087 1665 8299
19 8237 7463 9139 4177 4824 2617 2376 7308 5752 5158 3134
20 148 7859 7342 5962 7092 6409 8690 4217 9285 392 3923
21 2452 5846 5392 6030 8637 9065 7310 5438 4739 2441 3940
22 3260 5626 4547 2569 3799 1565 1691 1016 740 7990 1027
23 5621 7507 9278 6200 5146 8653 4370 56 8090 9051 3504
24 1283 1900 9253 8185 9884 5691 1829 8471 4798 5221 6564
25 7316 6879 3796 30 756 5186 8846 444 8196 9540 3785
26 1342 2159 9495 9955 6133 11 9361 2246 1577 880 8334
27 5643 9206 7446 1349 5923 4782 3255 3810 2232 5689 7085
28 2939 6782 2740 7884 8415 4200 2176 2080 5755 2392 7436
29 85 3407 8251 7473 8546 7185 2816 7976 5489 7841 8292

Target ranks: owrite ['spot', 'white', 'round', 'cheek', 'left', 'face', 'blue', 'dark', 'patch', 'star', 'forehead']
0 3421 1604 6921 2806 2633 3947 9840 2120 9897 1194 6977
1 3334 5928 6007 3282 2119 4672 4205 1774 2461 9487 518
2 2282 1579 2105 3261 5243 8814 3352 3572 6416 7072 7907
3 6540 1805 1564 1383 2470 4009 8883 9475 7023 5651 2187
4 9223 5805 6187 2070 3799 5986 3625 531 7291 9152 5973
5 4320 4378 3715 1974 9721 5424 3101 9147 8679 148 3078
6 260 900 70 5986 379 37 3371 314 5467 1609 3434
7 3182 2804 6942 6305 6830 9148 3598 8987 9780 7521 7667
8 1875 3265 1613 2783 219 233 146 8043 6684 4241 914
9 1322 9126 9318 5236 4173 5296 9249 2188 8924 6434 8344
10 8068 3132 2521 8627 1660 1903 379 7303 875 8228 6328
11 788 8307 9891 8386 7985 1153 6198 3520 714 2554 6622
12 3360 5763 4644 9998 4687 890 5566 9337 1388 4761 2469
13 6592 6341 3291 7628 5372 643 7948 4375 4744 2976 8282
14 1790 573 7158 7253 9430 9173 1073 1592 5286 2148 152
15 3236 6313 7887 2053 5792 4666 3069 6158 6795 8534 5596
16 8459 3923 6916 565 4017 69 481 4177 6830 573 4274
17 7780 9872 8008 6700 3415 1279 4899 1342 4550 9086 2174
18 7998 5549 7757 9191 7394 5894 1611 5548 1822 12 7430
19 2069 2145 7028 1005 7840 7249 602 260 1572 1602 2455
20 4196 1229 1150 6477 5101 3173 2849 2578 7915 7615 450
21 2910 4004 7819 3133 1635 3290 1523 95 2094 3607 1995
22 7392 5474 9050 856 2967 8894 6280 1529 1280 8761 2211
23 9490 1820 9306 7791 879 4235 1488 1507 7954 7248 429
24 4931 7237 8420 2937 8798 6076 5326 4089 2445 4075 3064
25 3246 623 5776 9004 9951 4449 1527 2514 6786 665 8706
26 5974 8628 7960 4000 7859 3983 3159 6762 6201 8252 9396
27 1897 1187 1696 2638 8 1486 1398 2581 4116 6927 280
28 1196 1583 3932 5008 2287 5105 4272 9180 1683 7427 240
29 3622 6743 9205 8031 8522 6412 7286 7287 5356 5322 5450

Target ranks: selfowrite ['spot', 'white', 'round', 'cheek', 'left', 'face', 'blue', 'dark', 'patch', 'star', 'forehead']
0 5137 5221 9846 8016 7388 9115 3763 9287 2716 5982 3713
1 4952 3065 8197 9138 7796 4684 2125 6645 3620 9249 6920
2 3679 714 469 1541 5782 9709 1280 6867 2139 2268 875
3 1407 3072 2024 2641 5272 8281 4718 8257 6391 4406 6681
4 9735 1064 2068 7388 8421 1552 6510 3403 5366 4735 6903
5 260 9621 5409 6010 7182 1504 88 1581 9435 601 9556
6 2501 906 6575 7257 5886 3607 633 2317 9066 2669 7537
7 4701 3939 72 6659 7297 6148 148 8421 4706 87 808
8 8842 4275 8254 6403 7621 9819 7778 5965 5724 7458 8492
9 4149 3952 267 1685 8925 2516 8567 76 6133 9277 3180
10 4010 9107 6009 6241 4460 5420 3608 3329 2375 2743 836
11 2749 269 830 9960 5746 463 1303 6317 6864 7349 9524
12 8939 3536 3475 1604 2809 9350 6154 8629 5485 3891 3760
13 1887 6184 7888 3297 2577 6336 6484 8068 8562 7635 6411
14 1578 766 8244 4991 4887 7718 3276 9923 9807 8010 4203
15 1730 7993 8421 4496 3673 4691 9433 1889 6818 8780 9461
16 592 3521 9321 5218 8545 4651 5116 1181 261 6135 8631
17 2150 2846 4639 4386 9353 9372 5461 8569 578 559 6209
18 8906 7016 3111 6543 8621 5093 7478 1626 9699 1535 582
19 647
[output cut at 20,000 characters]
```
````

## Astra, reply 4

```python
import numpy as np, torch
torch.set_num_threads(8)
words=np.asarray(W["words/words"]).reshape(-1).astype(str)
lookup={w:i for i,w in enumerate(words)}
X=np.load("/work/scratch/text.npy")
for label,E in [("encoder",W["words/vectors"]),("projected",X)]:
    C=E-E.mean(0); C=C/np.linalg.norm(C,axis=1,keepdims=True)
    print("\nNearest centered-cosine neighbors:",label)
    for word in ["spot","cheek","white","round","star","forehead","blue","patch","dog"]:
        y=C@C[lookup[word]]
        ix=np.argsort(y)[-12:][::-1]
        print(word,[(words[j],round(float(y[j]),3)) for j in ix])
print("\nSingular values of A and BA; largest three, smallest:")
for i in range(30):
    out=[]
    for p in ["to_k","to_v","to_out.0"]:
        s=f"lora/transformer.blocks.{i}.attn2.{p}."
        A=W[s+"lora_A.weight"]; B=W[s+"lora_B.weight"]
        sa=np.linalg.svd(A,compute_uv=False)
        _,ra=np.linalg.qr(A.T,mode="reduced"); _,rb=np.linalg.qr(B,mode="reduced")
        sd=np.linalg.svd(rb@ra.T,compute_uv=False)
        out.append(f"{p}: A={np.round(sa[[0,1,2,-1]],3)}, BA={np.round(sd[[0,1,2,-1]],3)}")
    print(i,"; ".join(out))
```

## Sandbox output (sent as message 5)

````text
OUTPUT of run 4 of at most 20:
```

Nearest centered-cosine neighbors: encoder
spot [(np.str_('spot'), 1.0), (np.str_('spots'), 0.552), (np.str_('stop'), 0.461), (np.str_('plot'), 0.426), (np.str_('pop'), 0.38), (np.str_('spy'), 0.368), (np.str_('sky'), 0.362), (np.str_('swing'), 0.357), (np.str_('scar'), 0.357), (np.str_('snap'), 0.357), (np.str_('clip'), 0.351), (np.str_('spit'), 0.348)]
cheek [(np.str_('cheek'), 1.0), (np.str_('cheeks'), 0.71), (np.str_('cheering'), 0.631), (np.str_('queer'), 0.576), (np.str_('peach'), 0.565), (np.str_('cheated'), 0.542), (np.str_('queens'), 0.513), (np.str_('derek'), 0.503), (np.str_('cheating'), 0.491), (np.str_('bye'), 0.491), (np.str_('greek'), 0.484), (np.str_('jay'), 0.477)]
white [(np.str_('white'), 1.0), (np.str_('black'), 0.604), (np.str_('blue'), 0.54), (np.str_('wit'), 0.486), (np.str_('yellow'), 0.47), (np.str_('water'), 0.453), (np.str_('orange'), 0.435), (np.str_('green'), 0.428), (np.str_('light'), 0.426), (np.str_('high'), 0.426), (np.str_('red'), 0.424), (np.str_('small'), 0.409)]
round [(np.str_('round'), 1.0), (np.str_('around'), 0.5), (np.str_('red'), 0.406), (np.str_('rode'), 0.403), (np.str_('big'), 0.392), (np.str_('ring'), 0.39), (np.str_('side'), 0.379), (np.str_('flat'), 0.378), (np.str_('run'), 0.377), (np.str_('double'), 0.377), (np.str_('black'), 0.371), (np.str_('turn'), 0.368)]
star [(np.str_('star'), 1.0), (np.str_('stare'), 0.483), (np.str_('stars'), 0.461), (np.str_('mar'), 0.454), (np.str_('sky'), 0.411), (np.str_('bar'), 0.399), (np.str_('start'), 0.398), (np.str_('side'), 0.395), (np.str_('day'), 0.393), (np.str_('scar'), 0.391), (np.str_('live'), 0.384), (np.str_('nov'), 0.383)]
forehead [(np.str_('forehead'), 1.0), (np.str_('overhead'), 0.528), (np.str_('isaac'), 0.527), (np.str_('deeds'), 0.519), (np.str_('somerset'), 0.509), (np.str_('leeds'), 0.499), (np.str_('leaning'), 0.499), (np.str_('fork'), 0.498), (np.str_('boeing'), 0.496), (np.str_('forgiveness'), 0.493), (np.str_('erected'), 0.491), (np.str_('dementia'), 0.478)]
blue [(np.str_('blue'), 1.0), (np.str_('black'), 0.576), (np.str_('blu'), 0.553), (np.str_('white'), 0.54), (np.str_('green'), 0.468), (np.str_('yellow'), 0.418), (np.str_('gold'), 0.41), (np.str_('pink'), 0.402), (np.str_('grey'), 0.394), (np.str_('red'), 0.392), (np.str_('new'), 0.391), (np.str_('orange'), 0.387)]
patch [(np.str_('patch'), 1.0), (np.str_('switch'), 0.39), (np.str_('flash'), 0.385), (np.str_('brush'), 0.376), (np.str_('batch'), 0.355), (np.str_('push'), 0.352), (np.str_('pack'), 0.351), (np.str_('clip'), 0.34), (np.str_('crack'), 0.338), (np.str_('mesh'), 0.335), (np.str_('touch'), 0.334), (np.str_('ping'), 0.332)]
dog [(np.str_('dog'), 1.0), (np.str_('leg'), 0.466), (np.str_('dig'), 0.456), (np.str_('pet'), 0.427), (np.str_('dot'), 0.422), (np.str_('fog'), 0.42), (np.str_('big'), 0.416), (np.str_('bed'), 0.406), (np.str_('bit'), 0.404), (np.str_('bug'), 0.402), (np.str_('bag'), 0.4), (np.str_('egg'), 0.399)]

Nearest centered-cosine neighbors: projected
spot [(np.str_('spot'), 1.0), (np.str_('spots'), 0.556), (np.str_('stop'), 0.381), (np.str_('pop'), 0.379), (np.str_('spa'), 0.363), (np.str_('snap'), 0.34), (np.str_('plot'), 0.319), (np.str_('spin'), 0.314), (np.str_('shot'), 0.31), (np.str_('slip'), 0.309), (np.str_('drop'), 0.309), (np.str_('bits'), 0.305)]
cheek [(np.str_('cheek'), 1.0), (np.str_('cheeks'), 0.694), (np.str_('cheering'), 0.537), (np.str_('queer'), 0.524), (np.str_('derek'), 0.482), (np.str_('cheated'), 0.476), (np.str_('queens'), 0.447), (np.str_('peach'), 0.443), (np.str_('queen'), 0.429), (np.str_('greek'), 0.416), (np.str_('chop'), 0.413), (np.str_('shook'), 0.413)]
white [(np.str_('white'), 1.0), (np.str_('black'), 0.563), (np.str_('wit'), 0.476), (np.str_('blue'), 0.467), (np.str_('yellow'), 0.462), (np.str_('whites'), 0.42), (np.str_('water'), 0.381), (np.str_('hair'), 0.381), (np.str_('wood'), 0.381), (np.str_('orange'), 0.373), (np.str_('silver'), 0.372), (np.str_('light'), 0.368)]
round [(np.str_('round'), 1.0), (np.str_('rounds'), 0.5), (np.str_('around'), 0.447), (np.str_('iron'), 0.383), (np.str_('black'), 0.346), (np.str_('double'), 0.318), (np.str_('quarter'), 0.316), (np.str_('foot'), 0.315), (np.str_('rough'), 0.313), (np.str_('big'), 0.307), (np.str_('red'), 0.307), (np.str_('side'), 0.297)]
star [(np.str_('star'), 1.0), (np.str_('stars'), 0.518), (np.str_('stare'), 0.436), (np.str_('superstar'), 0.427), (np.str_('mar'), 0.389), (np.str_('staring'), 0.379), (np.str_('starring'), 0.362), (np.str_('stir'), 0.357), (np.str_('scar'), 0.356), (np.str_('starving'), 0.347), (np.str_('sky'), 0.33), (np.str_('strike'), 0.325)]
forehead [(np.str_('forehead'), 1.0), (np.str_('overhead'), 0.474), (np.str_('forty'), 0.443), (np.str_('deeds'), 0.443), (np.str_('fork'), 0.427), (np.str_('foremost'), 0.424), (np.str_('leeds'), 0.407), (np.str_('forge'), 0.406), (np.str_('leaning'), 0.398), (np.str_('boeing'), 0.391), (np.str_('erected'), 0.388), (np.str_('terrifying'), 0.385)]
blue [(np.str_('blue'), 1.0), (np.str_('blu'), 0.531), (np.str_('black'), 0.515), (np.str_('white'), 0.467), (np.str_('blues'), 0.424), (np.str_('green'), 0.4), (np.str_('yellow'), 0.384), (np.str_('grey'), 0.372), (np.str_('silver'), 0.355), (np.str_('north'), 0.342), (np.str_('gray'), 0.34), (np.str_('bio'), 0.332)]
patch [(np.str_('patch'), 1.0), (np.str_('patches'), 0.445), (np.str_('flash'), 0.41), (np.str_('batch'), 0.377), (np.str_('push'), 0.366), (np.str_('switch'), 0.359), (np.str_('brush'), 0.358), (np.str_('ping'), 0.345), (np.str_('mesh'), 0.332), (np.str_('hack'), 0.32), (np.str_('check'), 0.316), (np.str_('finish'), 0.308)]
dog [(np.str_('dog'), 1.0), (np.str_('dogs'), 0.528), (np.str_('dig'), 0.422), (np.str_('pet'), 0.399), (np.str_('dock'), 0.376), (np.str_('bug'), 0.37), (np.str_('card'), 0.366), (np.str_('dot'), 0.364), (np.str_('big'), 0.363), (np.str_('bag'), 0.356), (np.str_('drug'), 0.347), (np.str_('cat'), 0.346)]

Singular values of A and BA; largest three, smallest:
0 to_k: A=[0.705 0.687 0.62  0.526], BA=[0.215 0.181 0.082 0.017]; to_v: A=[0.829 0.644 0.629 0.529], BA=[0.342 0.165 0.082 0.014]; to_out.0: A=[0.698 0.636 0.619 0.531], BA=[0.309 0.098 0.045 0.002]
1 to_k: A=[0.701 0.654 0.622 0.54 ], BA=[0.234 0.131 0.088 0.019]; to_v: A=[1.099 0.752 0.625 0.539], BA=[0.423 0.272 0.062 0.005]; to_out.0: A=[0.664 0.635 0.625 0.541], BA=[0.216 0.195 0.095 0.014]
2 to_k: A=[0.891 0.698 0.64  0.534], BA=[0.381 0.191 0.12  0.016]; to_v: A=[0.885 0.671 0.632 0.523], BA=[0.325 0.169 0.076 0.008]; to_out.0: A=[0.664 0.638 0.622 0.53 ], BA=[0.207 0.13  0.088 0.014]
3 to_k: A=[0.79  0.646 0.631 0.523], BA=[0.317 0.093 0.087 0.016]; to_v: A=[0.826 0.704 0.64  0.528], BA=[0.282 0.185 0.101 0.012]; to_out.0: A=[0.736 0.665 0.638 0.539], BA=[0.255 0.164 0.124 0.017]
4 to_k: A=[0.88  0.646 0.636 0.522], BA=[0.386 0.1   0.076 0.017]; to_v: A=[1.049 0.65  0.629 0.526], BA=[0.518 0.135 0.051 0.007]; to_out.0: A=[0.775 0.644 0.624 0.53 ], BA=[0.327 0.102 0.087 0.012]
5 to_k: A=[0.647 0.638 0.628 0.523], BA=[0.161 0.124 0.084 0.017]; to_v: A=[1.148 0.637 0.621 0.535], BA=[0.643 0.101 0.057 0.009]; to_out.0: A=[0.78  0.672 0.631 0.533], BA=[0.315 0.115 0.099 0.011]
6 to_k: A=[0.808 0.639 0.633 0.534], BA=[0.307 0.132 0.079 0.017]; to_v: A=[0.83  0.635 0.624 0.538], BA=[0.368 0.108 0.06  0.01 ]; to_out.0: A=[0.709 0.639 0.631 0.529], BA=[0.282 0.12  0.069 0.014]
7 to_k: A=[0.687 0.641 0.634 0.532], BA=[0.216 0.12  0.084 0.017]; to_v: A=[0.899 0.645 0.636 0.53 ], BA=[0.383 0.122 0.099 0.01 ]; to_out.0: A=[0.765 0.663 0.638 0.533], BA=[0.312 0.142 0.095 0.011]
8 to_k: A=[0.911 0.671 0.651 0.53 ], BA=[0.415 0.169 0.108 0.011]; to_v: A=[1.346 0.681 0.639 0.528], BA=[0.702 0.112 0.072 0.01 ]; to_out.0: A=[0.804 0.674 0.63  0.537], BA=[0.31  0.197 0.093 0.012]
9 to_k: A=[0.909 0.644 0.624 0.533], BA=[0.458 0.088 0.074 0.014]; to_v: A=[1.062 0.795 0.628 0.525], BA=[0.505 0.207 0.094 0.01 ]; to_out.0: A=[0.778 0.69  0.63  0.523], BA=[0.311 0.201 0.072 0.012]
10 to_k: A=[0.908 0.667 0.616 0.537], BA=[0.418 0.162 0.1   0.014]; to_v: A=[1.321 0.68  0.625 0.534], BA=[0.693 0.107 0.079 0.009]; to_out.0: A=[0.915 0.723 0.686 0.538], BA=[0.393 0.205 0.135 0.016]
11 to_k: A=[1.116 0.691 0.625 0.531], BA=[0.653 0.143 0.079 0.012]; to_v: A=[1.482 0.654 0.631 0.528], BA=[0.866 0.108 0.073 0.009]; to_out.0: A=[0.828 0.692 0.636 0.535], BA=[0.356 0.155 0.087 0.013]
12 to_k: A=[0.845 0.747 0.653 0.527], BA=[0.378 0.186 0.125 0.017]; to_v: A=[1.204 0.817 0.725 0.532], BA=[0.581 0.205 0.145 0.01 ]; to_out.0: A=[0.887 0.693 0.66  0.536], BA=[0.419 0.142 0.1   0.015]
13 to_k: A=[1.118 0.691 0.627 0.528], BA=[0.625 0.144 0.088 0.011]; to_v: A=[1.744 0.721 0.658 0.535], BA=[1.068 0.158 0.067 0.01 ]; to_out.0: A=[0.964 0.699 0.658 0.535], BA=[0.466 0.152 0.107 0.015]
14 to_k: A=[1.1   0.755 0.644 0.527], BA=[0.623 0.221 0.129 0.014]; to_v: A=[2.352 0.796 0.659 0.531], BA=[1.574 0.223 0.083 0.009]; to_out.0: A=[1.243 0.933 0.815 0.531], BA=[0.547 0.353 0.28  0.014]
15 to_k: A=[1.027 0.844 0.624 0.539], BA=[0.525 0.327 0.09  0.01 ]; to_v: A=[1.473 0.95  0.63  0.539], BA=[0.861 0.345 0.091 0.008]; to_out.0: A=[1.341 0.753 0.69  0.533], BA=[0.805 0.246 0.178 0.013]
16 to_k: A=[1.336 0.66  0.625 0.537], BA=[0.867 0.108 0.054 0.013]; to_v: A=[1.664 0.716 0.649 0.519], BA=[1.039 0.151 0.082 0.008]; to_out.0: A=[0.887 0.673 0.633 0.541], BA=[0.436 0.158 0.133 0.015]
17 to_k: A=[0.842 0.682 0.646 0.536], BA=[0.369 0.169 0.119 0.016]; to_v: A=[1.02  0.824 0.655 0.539], BA=[0.492 0.266 0.077 0.01 ]; to_out.0: A=[0.74  0.671 0.642 0.535], BA=[0.228 0.209 0.123 0.019]
18 to_k: A=[0.825 0.694 0.642 0.528], BA=[0.337 0.192 0.113 0.014]; to_v: A=[1.174 0.653 0.632 0.536], BA=[0.662 0.128 0.053 0.009]; to_out.0: A=[0.91  0.677 0.666 0.535], BA=[0.486 0.125 0.095 0.011]
19 to_k: A=[0.789 0.634 0.625 0.53 ], BA=[0.337 0.094 0.088 0.013]; to_v: A=[0.84  0.624 0.621 0.523], BA=[0.422 0.066 0.036 0.006]; to_out.0: A=[0.738 0.705 0.638 0.531], BA=[0.23  0.189 0.123 0.013]
20 to_k: A=[0.959 0.688 0.64  0.532], BA=[0.565 0.14  0.089 0.011]; to_v: A=[1.421 0.674 0.634 0.523], BA=[0.969 0.131 0.067 0.008]; to_out.0: A=[1.689 0.671 0.642 0.532], BA=[1.464 0.157 0.08  0.009]
21 to_k: A=[0.797 0.682 0.63  0.533], BA=[0.368 0.186 0.102 0.018]; to_v: A=[1.506 0.685 0.627 0.526], BA=[0.966 0.122 0.072 0.007]; to_out.0: A=[1.212 1.111 0.702 0.541], BA=[0.638 0.54  0.115 0.013]
22 to_k: A=[0.832 0.691 0.66  0.535], BA=[0.308 0.204 0.15  0.016]; to_v: A=[1.061 0.733 0.638 0.532], BA=[0.514 0.222 0.083 0.007]; to_out.0: A=[0.796 0.658 0.627 0.529], BA=[0.372 0.153 0.051 0.009]
23 to_k: A=[0.732 0.655 0.637 0.533], BA=[0.317 0.132 0.094 0.012]; to_v: A=[0.915 0.668 0.625 0.53 ], BA=[0.449 0.146 0.084 0.009]; to_out.0: A=[0.95  0.645 0.636 0.533], BA=[0.405 0.116 0.096 0.014]
24 to_k: A=[0.908 0.638 0.619 0.523], BA=[0.407 0.115 0.056 0.011]; to_v: A=[0.881 0.737 0.632 0.537], BA=[0.384 0.183 0.122 0.009]; to_out.0: A=[1.079 0.748 0.69  0.533], BA=[0.624 0.225 0.172 0.009]
25 to_k: A=[0.938 0.624 0.623 0.529], BA=[0.54  0.07  0.046 0.008]; to_v: A=[0.958 0.727 0.621 0.539], BA=[0.505 0.169 0.082 0.011]; to_out.0: A=[0.847 0.678 0.641 0.533], BA=[0.449 0.144 0.073 0.007]
26 to_k: A=[0.751 0.668 0.621 0.53 ], BA=[0.366 0.212 0.105 0.015]; to_v: A=[1.691 0.651 0.619 0.519], BA=[1.677 0.088 0.056 0.007]; to_out.0: A=[1.375 1.064 0.694 0.545], BA=[1.046 0.355 0.179 0.008]
27 to_k: A=[0.957 0.629 0.623 0.523], BA=[0.597 0.172 0.049 0.009]; to_v: A=[1.177 0.903 0.63  0.526], BA=[0.858 0.561 0.086 0.01 ]; to_out.0: A=[1.434 0.838 0.635 0.524], BA=[0.781 0.392 0.064 0.005]
28 to_k: A=[0.955 0.728 0.664 0.533], BA=[0.57  0.249 0.191 0.016]; to_v: A=[1.73  0.829 0.656 0.524], BA=[1.546 0.249 0.139 0.011]; to_out.0: A=[1.117 0.741 0.692 0.533], BA=[0.778 0.261 0.203 0.012]
29 to_k: A=[0.973 0.64  0.622 0.529], BA=[0.576 0.153 0.063 0.01 ]; to_v: A=[1.273 0.642 0.633 0.531], BA=[1.065 0.141 0.092 0.01 ]; to_out.0: A=[0.949 0.704 0.634 0.53 ], BA=[0.631 0.243 0.052 0.004]

```
````

## Astra, reply 5

```python
import numpy as np, torch
torch.set_num_threads(8)
words=np.asarray(W["words/words"]).reshape(-1).astype(str)
lookup={w:i for i,w in enumerate(words)}
X=torch.from_numpy(np.load("/work/scratch/text.npy"))
X=X-X.mean(0)
Xn=X/X.norm(dim=1,keepdim=True)
def t(k): return torch.from_numpy(W[k])
def ab(i,p):
    s=f"lora/transformer.blocks.{i}.attn2.{p}."
    return t(s+"lora_A.weight"),t(s+"lora_B.weight")
termsS=["spot","spots","white","round","circular","circle","cheek","cheeks"]
termsF=["star","stars","blue","navy","dark","patch","patches","forehead"]
termsD=["dog","dogs","puppy","cartoon"]
groups={"S":[lookup[w] for w in termsS if w in lookup],
        "F":[lookup[w] for w in termsF if w in lookup],
        "dog":[lookup[w] for w in termsD if w in lookup]}
out={}
with torch.no_grad():
    for i in range(30):
        p=f"base/blocks.{i}.attn2."
        V=t(p+"to_v.weight"); O=t(p+"to_out.0.weight")
        for name,M,proj in [("v",V,"to_v"),("out",O@V,"to_out.0")]:
            A,B=ab(i,proj)
            gram=M@M.T
            reg=0.01*torch.trace(gram)/1536
            pull=M.T@torch.linalg.solve(gram+reg*torch.eye(1536),B)
            C=Xn@pull
            y=((C@(A@A.T))*C).sum(1).clamp_min(0).sqrt().numpy()
            out[f"{i}_{name}"]=y
np.savez("/work/scratch/pull.npz",**out)
for name in ["v","out"]:
    print("\nRidge pullback:",name,"regularization = 1% of mean squared singular value")
    for i in range(30):
        y=out[f"{i}_{name}"]
        z=(y-y.mean())/y.std()
        top=np.argsort(y)[-7:][::-1]
        print(i,"group mean z:",{g:round(float(z[ix].mean()),3) for g,ix in groups.items()},
              "top:",",".join(words[top]))
    for g,ix in groups.items():
        vals=[np.mean((out[f"{i}_{name}"][ix]-out[f"{i}_{name}"].mean())/out[f"{i}_{name}"].std()) for i in range(30)]
        print("Ranking",g,sorted(enumerate(vals),key=lambda p:-p[1])[:10])
```

## Sandbox output (sent as message 6)

````text
OUTPUT of run 5 of at most 20:
```

Ridge pullback: v regularization = 1% of mean squared singular value
0 group mean z: {'S': 0.081, 'F': 0.71, 'dog': -0.306} top: minds,inherited,feminism,rented,accounts,aids,losers
1 group mean z: {'S': -0.441, 'F': -0.078, 'dog': 0.646} top: inclined,predicted,expects,insist,advertisement,corrected,optimistic
2 group mean z: {'S': -0.474, 'F': -0.004, 'dog': -0.359} top: prototype,performances,comeback,twitch,designers,ufc,marvel
3 group mean z: {'S': 0.265, 'F': 0.712, 'dog': 0.119} top: branch,cabinet,microsoft,failing,answering,priest,commission
4 group mean z: {'S': 0.439, 'F': -0.176, 'dog': -0.669} top: week,angle,clearance,analyzed,difference,witch,procedures
5 group mean z: {'S': -0.062, 'F': -0.039, 'dog': -0.691} top: stake,massive,survive,night,counting,invited,nearby
6 group mean z: {'S': -0.338, 'F': -0.191, 'dog': 0.046} top: heat,detect,campaigns,department,hispanic,detention,telegraph
7 group mean z: {'S': -0.17, 'F': -0.08, 'dog': -0.184} top: spanish,banning,attracted,acquiring,admitting,shake,depressing
8 group mean z: {'S': -0.396, 'F': -0.346, 'dog': -0.314} top: communication,cleveland,comfortable,fantasy,beard,matt,gap
9 group mean z: {'S': -0.005, 'F': -0.279, 'dog': -0.438} top: mechanisms,clutch,semester,producer,facility,incident,our
10 group mean z: {'S': -0.648, 'F': -0.365, 'dog': 0.325} top: parked,oath,teens,shah,coins,hughes,brotherhood
11 group mean z: {'S': -0.27, 'F': -0.141, 'dog': 0.33} top: withdraw,quicker,imagined,duo,appearances,expect,northwest
12 group mean z: {'S': 0.029, 'F': -0.485, 'dog': 0.22} top: yourself,providing,jan,configuration,corridor,converted,performing
13 group mean z: {'S': 1.298, 'F': 0.031, 'dog': -1.004} top: capture,zoom,hub,controversy,layer,owners,blew
14 group mean z: {'S': 0.164, 'F': -0.227, 'dog': -0.889} top: inability,infinity,tours,shining,clips,cases,adults
15 group mean z: {'S': -0.558, 'F': 0.26, 'dog': 0.272} top: bedroom,screw,bomb,beds,column,boycott,blame
16 group mean z: {'S': -0.176, 'F': 0.277, 'dog': -0.281} top: users,photography,factions,aggressive,allows,floors,sit
17 group mean z: {'S': -0.148, 'F': -0.561, 'dog': -0.623} top: bump,falls,tend,accompany,speak,third,jump
18 group mean z: {'S': 0.036, 'F': -0.107, 'dog': 0.165} top: disappointing,neighbouring,baking,agreeing,convincing,straightforward,angel
19 group mean z: {'S': -0.474, 'F': -0.087, 'dog': -0.457} top: psychology,profiles,citizenship,spells,hurts,becomes,jobs
20 group mean z: {'S': -0.185, 'F': 0.311, 'dog': -0.671} top: measures,teach,walls,mountains,expand,tricky,operates
21 group mean z: {'S': -0.25, 'F': 0.132, 'dog': 0.354} top: thrust,zone,risk,phone,wish,forums,construct
22 group mean z: {'S': -0.028, 'F': 0.328, 'dog': -0.952} top: relied,mlb,break,weapons,gal,czech,questioned
23 group mean z: {'S': 0.048, 'F': 0.31, 'dog': 0.234} top: deal,breeze,playstation,sucked,gotten,system,britain
24 group mean z: {'S': -0.304, 'F': 0.33, 'dog': -0.292} top: font,forbes,liquid,rubber,enrolled,complex,shape
25 group mean z: {'S': -0.06, 'F': -0.282, 'dog': -0.299} top: agent,worthless,agencies,hydrogen,thoughtful,predictable,agents
26 group mean z: {'S': -0.181, 'F': 0.045, 'dog': 0.227} top: medals,morality,chicago,expose,cancer,tactics,hope
27 group mean z: {'S': -0.736, 'F': -0.357, 'dog': 0.04} top: parliamentary,arm,patents,somerset,stem,group,tribute
28 group mean z: {'S': 0.256, 'F': 0.884, 'dog': 0.453} top: criminals,madame,compromised,claude,epic,electricity,rogue
29 group mean z: {'S': -0.625, 'F': -0.331, 'dog': 0.285} top: newspaper,eva,jessica,stands,thief,author,beaches
Ranking S [(13, np.float32(1.2982421)), (4, np.float32(0.43930382)), (3, np.float32(0.26534206)), (28, np.float32(0.25606632)), (14, np.float32(0.1639704)), (0, np.float32(0.08058223)), (23, np.float32(0.047838703)), (18, np.float32(0.03644736)), (12, np.float32(0.029316083)), (9, np.float32(-0.005363375))]
Ranking F [(28, np.float32(0.8841928)), (3, np.float32(0.71235776)), (0, np.float32(0.71002424)), (24, np.float32(0.3301549)), (22, np.float32(0.32841173)), (20, np.float32(0.31104273)), (23, np.float32(0.3103406)), (16, np.float32(0.27699015)), (15, np.float32(0.25971547)), (21, np.float32(0.13187118))]
Ranking dog [(1, np.float32(0.6458738)), (28, np.float32(0.4534733)), (21, np.float32(0.35397276)), (11, np.float32(0.33012813)), (10, np.float32(0.3248536)), (29, np.float32(0.2848825)), (15, np.float32(0.27208763)), (23, np.float32(0.23400968)), (26, np.float32(0.22678)), (12, np.float32(0.2195751))]

Ridge pullback: out regularization = 1% of mean squared singular value
0 group mean z: {'S': 0.304, 'F': -0.221, 'dog': -0.252} top: turkish,week,soviet,frequently,connecting,systematic,destroyed
1 group mean z: {'S': 0.434, 'F': 0.222, 'dog': 0.113} top: linear,grandmother,chess,treaty,monitor,apples,jill
2 group mean z: {'S': 0.345, 'F': 0.949, 'dog': -0.121} top: vegan,permanent,urged,myself,leslie,yemen,felt
3 group mean z: {'S': 0.167, 'F': 0.123, 'dog': -0.539} top: bridge,announces,blade,keeps,administrators,ring,anyways
4 group mean z: {'S': -0.66, 'F': 0.396, 'dog': 0.081} top: liberal,telling,everyday,worst,tells,letters,migration
5 group mean z: {'S': 0.297, 'F': -0.057, 'dog': -0.021} top: morality,sickness,bobby,safety,balancing,banking,bombing
6 group mean z: {'S': -0.355, 'F': -0.267, 'dog': 1.146} top: beth,cos,margaret,intersection,peaks,choosing,fact
7 group mean z: {'S': -0.003, 'F': 0.043, 'dog': 0.66} top: belonging,designs,hopes,navy,discharge,hairs,poets
8 group mean z: {'S': -0.261, 'F': -0.078, 'dog': -0.615} top: recovered,eternity,nevertheless,ass,arc,nonetheless,countless
9 group mean z: {'S': 0.186, 'F': 0.233, 'dog': 0.146} top: other,oils,heavy,irs,this,violation,ana
10 group mean z: {'S': -0.557, 'F': -0.342, 'dog': -0.558} top: controversial,offer,messaging,wait,manchester,contacted,bullshit
11 group mean z: {'S': -0.197, 'F': -0.107, 'dog': 0.047} top: shooter,mechanics,addresses,assumptions,distraction,occurring,phenomenal
12 group mean z: {'S': 0.283, 'F': -0.372, 'dog': -0.349} top: increased,shift,mates,difference,fries,beast,inches
13 group mean z: {'S': 0.349, 'F': -0.282, 'dog': -0.299} top: superstar,delegation,negotiating,lending,lid,bonds,entities
14 group mean z: {'S': 0.166, 'F': 0.019, 'dog': 0.018} top: slightest,explosive,customer,luther,joining,signals,waste
15 group mean z: {'S': -0.119, 'F': 0.374, 'dog': -0.008} top: essex,injury,rated,satisfied,clarke,netflix,protective
16 group mean z: {'S': 0.682, 'F': 0.369, 'dog': 0.259} top: radius,continent,asian,interact,audience,lyrics,haul
17 group mean z: {'S': 0.059, 'F': -0.449, 'dog': 0.3} top: man,dollars,prices,decisions,inland,lived,fortress
18 group mean z: {'S': -0.025, 'F': 0.353, 'dog': 0.371} top: bury,decay,considering,lmao,ours,connected,magnitude
19 group mean z: {'S': -0.623, 'F': 0.689, 'dog': -0.522} top: studied,copyright,limited,entering,explained,bore,discovered
20 group mean z: {'S': -0.387, 'F': 0.394, 'dog': -1.082} top: dallas,eventually,sweat,additions,playoff,wear,warrant
21 group mean z: {'S': 0.34, 'F': 0.016, 'dog': 1.08} top: downloaded,thought,eleven,sydney,share,becoming,confined
22 group mean z: {'S': -0.27, 'F': 0.164, 'dog': -0.858} top: ohio,thomas,programs,artificial,programme,adoption,yang
23 group mean z: {'S': 0.64, 'F': -0.014, 'dog': 0.687} top: comparable,cooling,novel,reviewed,legend,announcing,cold
24 group mean z: {'S': 0.215, 'F': 0.139, 'dog': 0.769} top: thy,shopping,differ,calculation,symphony,policies,dye
25 group mean z: {'S': -0.441, 'F': 0.521, 'dog': -0.297} top: fires,finest,ski,serious,bishop,ninth,dangerous
26 group mean z: {'S': 0.18, 'F': 0.116, 'dog': -0.167} top: developing,considerably,bucket,stairs,balcony,organizational,planning
27 group mean z: {'S': -0.497, 'F': -0.202, 'dog': 0.109} top: reported,identified,prompt,article,wings,implemented,expense
28 group mean z: {'S': -0.425, 'F': -0.559, 'dog': 0.069} top: tons,traveling,marriage,walmart,stand,trip,constant
29 group mean z: {'S': 0.075, 'F': 0.006, 'dog': 0.182} top: buddha,bow,filmed,irish,donor,raped,shut
Ranking S [(16, np.float32(0.6821109)), (23, np.float32(0.6401705)), (1, np.float32(0.43402532)), (13, np.float32(0.34882352)), (2, np.float32(0.34459895)), (21, np.float32(0.3395815)), (0, np.float32(0.3039854)), (5, np.float32(0.29660165)), (12, np.float32(0.28342396)), (24, np.float32(0.21469143))]
Ranking F [(2, np.float32(0.9490685)), (19, np.float32(0.68893516)), (25, np.float32(0.52053016)), (4, np.float32(0.39573795)), (20, np.float32(0.39447385)), (15, np.float32(0.3738147)), (16, np.float32(0.36909682)), (18, np.float32(0.35258943)), (9, np.float32(0.23304877)), (1, np.float32(0.2219618))]
Ranking dog [(6, np.float32(1.145585)), (21, np.float32(1.0803729)), (24, np.float32(0.76916015)), (23, np.float32(0.6867001)), (7, np.float32(0.65984946)), (18, np.float32(0.37072295)), (17, np.float32(0.3003584)), (16, np.float32(0.25923747)), (29, np.float32(0.18213202)), (9, np.float32(0.1458686))]

```
````

## Astra, reply 6

```python
import numpy as np
words=np.asarray(W["words/words"]).reshape(-1).astype(str)
ix={w:i for i,w in enumerate(words)}
S=np.load("/work/scratch/scores.npz")
groups={
    "S":["white","round","spot","cheek","left","face"],
    "F":["dark","blue","patch","white","star","forehead"],
    "character":["dog","dogs","puppy","cartoon"],
}
print("All scores are RMS centered text-response norms, not measured video effects.")
for g,ws in groups.items():
    ids=[ix[w] for w in ws]
    vals=[]
    for b in range(30):
        y=S[f"{b}_total"]
        rms=float(np.sqrt(np.mean(y[ids]**2)))
        baseline=float(np.sqrt(np.mean(y**2)))
        vals.append((b,rms,rms/baseline))
    print("\n",g,ws)
    print("Top absolute:",sorted(vals,key=lambda z:-z[1])[:10])
    print("Top relative:",sorted(vals,key=lambda z:-z[2])[:10])
print("\nCharacter response by projection, with word-by-word total responses:")
for b in [8,10,11,13,14,15,16,20,21,26,28,29]:
    ids=[ix[w] for w in groups["character"]]
    print("block",b,
          "projection RMS", {p:round(float(np.sqrt(np.mean(S[f"{b}_{p}"][ids]**2))),6) for p in ["k","v","Ov","oV","total"]},
          "words",{w:round(float(S[f"{b}_total"][ix[w]]),6) for w in groups["character"]})
print("\nDetail-specific versus generic-character response profile correlations:")
for g in ["S","F"]:
    a=np.array([np.sqrt(np.mean(S[f"{b}_total"][[ix[w] for w in groups[g]]]**2)) for b in range(30)])
    c=np.array([np.sqrt(np.mean(S[f"{b}_total"][[ix[w] for w in groups["character"]]]**2)) for b in range(30)])
    print(g,float(np.corrcoef(a,c)[0,1]))
```

## Sandbox output (sent as message 7)

````text
OUTPUT of run 6 of at most 20:
```
All scores are RMS centered text-response norms, not measured video effects.

 S ['white', 'round', 'spot', 'cheek', 'left', 'face']
Top absolute: [(29, 0.24265658855438232, 0.7927426240856476), (28, 0.2383454293012619, 0.7056287546559322), (14, 0.23791494965553284, 0.5636760136048754), (13, 0.23271577060222626, 0.6532394585587791), (16, 0.22096742689609528, 0.6914956728573056), (11, 0.17484799027442932, 0.6418438296434773), (26, 0.1739967167377472, 0.6394550707634094), (21, 0.17265890538692474, 0.6422171237754194), (27, 0.15716113150119781, 0.8067329110982574), (5, 0.15638409554958344, 0.7906276492190462)]
Top relative: [(23, 0.08126790076494217, 1.1091505692489445), (7, 0.12470466643571854, 0.8662769995107984), (22, 0.09778857976198196, 0.8361212192715779), (20, 0.12927855551242828, 0.819534164397907), (27, 0.15716113150119781, 0.8067329110982574), (3, 0.058431848883628845, 0.801854822029125), (2, 0.06510153412818909, 0.7975628902113987), (25, 0.06082978472113609, 0.7954078751701015), (29, 0.24265658855438232, 0.7927426240856476), (5, 0.15638409554958344, 0.7906276492190462)]

 F ['dark', 'blue', 'patch', 'white', 'star', 'forehead']
Top absolute: [(14, 0.43882131576538086, 1.0396700598831992), (13, 0.36139115691185, 1.0144347461201637), (16, 0.35536420345306396, 1.1120770713944503), (28, 0.2965337038040161, 0.8778968774109029), (29, 0.2745721936225891, 0.8970087421489583), (11, 0.2575940191745758, 0.9455935495785022), (21, 0.23294799029827118, 0.8664666788160311), (15, 0.22585980594158173, 0.8917496247310283), (10, 0.193341463804245, 0.9203752740747781), (26, 0.18936291337013245, 0.6959273567878428)]
Top relative: [(16, 0.35536420345306396, 1.1120770713944503), (23, 0.07910021394491196, 1.0795658125644563), (14, 0.43882131576538086, 1.0396700598831992), (22, 0.11995140463113785, 1.0256199132622787), (13, 0.36139115691185, 1.0144347461201637), (18, 0.1709674596786499, 0.9916119340190205), (3, 0.07202436029911041, 0.9883835906754224), (11, 0.2575940191745758, 0.9455935495785022), (5, 0.18644845485687256, 0.9426233725748286), (20, 0.14564171433448792, 0.9232649621237347)]

 character ['dog', 'dogs', 'puppy', 'cartoon']
Top absolute: [(14, 3.21173095703125, 7.609339830270918), (11, 1.392951488494873, 5.113340545006442), (13, 1.3099629878997803, 3.6771015162970944), (8, 1.2792296409606934, 5.5693853818604335), (15, 1.0302281379699707, 4.067592069302004), (16, 0.9680266976356506, 3.0293436549820663), (10, 0.9656087160110474, 4.59664662282416), (12, 0.9118925929069519, 4.7021699677581035), (5, 0.6402893662452698, 3.2370969354357655), (7, 0.5986454486846924, 4.158567581147332)]
Top relative: [(14, 3.21173095703125, 7.609339830270918), (8, 1.2792296409606934, 5.5693853818604335), (11, 1.392951488494873, 5.113340545006442), (2, 0.38532930612564087, 4.720692978933148), (12, 0.9118925929069519, 4.7021699677581035), (6, 0.4844302535057068, 4.625703433652636), (10, 0.9656087160110474, 4.59664662282416), (7, 0.5986454486846924, 4.158567581147332), (15, 1.0302281379699707, 4.067592069302004), (13, 1.3099629878997803, 3.6771015162970944)]

Character response by projection, with word-by-word total responses:
block 8 projection RMS {'k': 0.22135, 'v': 0.413748, 'Ov': 1.139109, 'oV': 0.25649, 'total': 1.27923} words {'dog': 0.946943, 'dogs': 1.335894, 'puppy': 1.945413, 'cartoon': 0.282433}
block 10 projection RMS {'k': 0.275078, 'v': 0.361319, 'Ov': 0.867731, 'oV': 0.196617, 'total': 0.965609} words {'dog': 0.614753, 'dogs': 1.038408, 'puppy': 1.496863, 'cartoon': 0.181076}
block 11 projection RMS {'k': 0.324265, 'v': 0.485179, 'Ov': 1.202591, 'oV': 0.305376, 'total': 1.392951} words {'dog': 1.020287, 'dogs': 1.505389, 'puppy': 2.070556, 'cartoon': 0.408499}
block 13 projection RMS {'k': 0.182649, 'v': 0.437531, 'Ov': 1.094162, 'oV': 0.368464, 'total': 1.309963} words {'dog': 0.993151, 'dogs': 1.464125, 'puppy': 1.880607, 'cartoon': 0.444203}
block 14 projection RMS {'k': 0.483223, 'v': 1.284872, 'Ov': 2.982059, 'oV': 0.456148, 'total': 3.211731} words {'dog': 2.285752, 'dogs': 3.461445, 'puppy': 4.859384, 'cartoon': 0.664069}
block 15 projection RMS {'k': 0.132524, 'v': 0.394179, 'Ov': 0.969218, 'oV': 0.155527, 'total': 1.030228} words {'dog': 0.644454, 'dogs': 1.088773, 'puppy': 1.612392, 'cartoon': 0.211948}
block 16 projection RMS {'k': 0.174647, 'v': 0.335117, 'Ov': 0.848211, 'oV': 0.209889, 'total': 0.968027} words {'dog': 0.658207, 'dogs': 1.081249, 'puppy': 1.418926, 'cartoon': 0.364161}
block 20 projection RMS {'k': 0.033884, 'v': 0.087044, 'Ov': 0.139143, 'oV': 0.06745, 'total': 0.150236} words {'dog': 0.033869, 'dogs': 0.097199, 'puppy': 0.220913, 'cartoon': 0.175745}
block 21 projection RMS {'k': 0.057175, 'v': 0.131407, 'Ov': 0.241616, 'oV': 0.066626, 'total': 0.256972} words {'dog': 0.114062, 'dogs': 0.074388, 'puppy': 0.444564, 'cartoon': 0.218994}
block 26 projection RMS {'k': 0.028924, 'v': 0.17993, 'Ov': 0.253866, 'oV': 0.052936, 'total': 0.268923} words {'dog': 0.09786, 'dogs': 0.117022, 'puppy': 0.512202, 'cartoon': 0.060462}
block 28 projection RMS {'k': 0.070594, 'v': 0.173717, 'Ov': 0.298898, 'oV': 0.119755, 'total': 0.333862} words {'dog': 0.205115, 'dogs': 0.147016, 'puppy': 0.540696, 'cartoon': 0.299694}
block 29 projection RMS {'k': 0.035425, 'v': 0.146437, 'Ov': 0.282561, 'oV': 0.050496, 'total': 0.293181} words {'dog': 0.162418, 'dogs': 0.055572, 'puppy': 0.497022, 'cartoon': 0.259464}

Detail-specific versus generic-character response profile correlations:
S 0.5274574869178934
F 0.7271979527495852

```
````

## Astra, reply 7

```python
import numpy as np, torch
torch.set_num_threads(8)
words=np.asarray(W["words/words"]).reshape(-1).astype(str)
ix={w:i for i,w in enumerate(words)}
X=torch.from_numpy(np.load("/work/scratch/text.npy"))
X=X-X.mean(0)
groups={"S":["white","round","spot","cheek","left","face"],
        "F":["dark","blue","patch","white","star","forehead"]}
scores=np.load("/work/scratch/scores.npz")
def t(k):return torch.from_numpy(W[k])
def ab(b,p):
    s=f"lora/transformer.blocks.{b}.attn2.{p}."
    return t(s+"lora_A.weight"),t(s+"lora_B.weight")
rng=np.random.default_rng(0)
for g,ws in groups.items():
    ids=[ix[w] for w in ws]
    Y=np.array([scores[f"{b}_total"][ids] for b in range(30)])
    raw=np.sqrt(np.mean(Y**2,axis=1))
    unit=np.sqrt(np.mean((Y/X[ids].norm(dim=1).numpy())**2,axis=1))
    hits=np.zeros(30)
    for _ in range(10000):
        jj=rng.integers(0,len(ids),len(ids))
        rr=np.sqrt(np.mean(Y[:,jj]**2,axis=1))
        hits[np.argsort(rr)[-3:]]+=1
    print("\n",g)
    print("raw top 6:",[(int(b),round(float(raw[b]),6)) for b in np.argsort(-raw)[:6]])
    print("input-norm-normalized top 6:",[(int(b),round(float(unit[b]),6)) for b in np.argsort(-unit)[:6]])
    print("Descriptor bootstrap top-3 inclusion:",[(int(b),round(float(hits[b]/10000),4)) for b in np.argsort(-hits)[:8]])
    for b in np.argsort(-raw)[:3]:
        b=int(b)
        print("block",b,"per word",dict(zip(ws,np.round(Y[b],6))),
              "RMS components",{p:round(float(np.sqrt(np.mean(scores[f"{b}_{p}"][ids]**2))),6) for p in ["k","v","Ov","oV","total"]})
        with torch.no_grad():
            p=f"base/blocks.{b}.attn2."
            V=t(p+"to_v.weight"); O=t(p+"to_out.0.weight")
            av,bv=ab(b,"to_v"); ao,bo=ab(b,"to_out.0")
            Z=X[ids]
            dv=Z@av.T@bv.T
            do=Z@V.T@ao.T@bo.T
            cross=dv@ao.T@bo.T
            total=dv@O.T+do+cross
            # Marginal contribution when disabling just one update in the adapted value/output path.
            no_v=total-do
            no_o=total-dv@O.T
            print("  marginal RMS from deleting v / out:",
                  round(float(no_v.square().sum(1).mean().sqrt()),6),
                  round(float(no_o.square().sum(1).mean().sqrt()),6),
                  "interaction RMS",round(float(cross.square().sum(1).mean().sqrt()),6))
```

## Sandbox output (sent as message 8)

````text
OUTPUT of run 7 of at most 20:
```

 S
raw top 6: [(29, 0.242657), (28, 0.238345), (14, 0.237915), (13, 0.232716), (16, 0.220967), (11, 0.174848)]
input-norm-normalized top 6: [(29, 0.133248), (28, 0.131404), (14, 0.129181), (13, 0.12526), (16, 0.11604), (26, 0.096213)]
Descriptor bootstrap top-3 inclusion: [(14, 0.7271), (29, 0.6882), (28, 0.5991), (13, 0.4687), (16, 0.4273), (11, 0.0492), (15, 0.0292), (27, 0.0085)]
block 29 per word {'white': np.float32(0.421811), 'round': np.float32(0.052524), 'spot': np.float32(0.069053), 'cheek': np.float32(0.181804), 'left': np.float32(0.126289), 'face': np.float32(0.344733)} RMS components {'k': 0.040354, 'v': 0.113245, 'Ov': 0.218578, 'oV': 0.074414, 'total': 0.242657}
  marginal RMS from deleting v / out: 0.219897 0.081264 interaction RMS 0.008251
block 28 per word {'white': np.float32(0.371642), 'round': np.float32(0.18521), 'spot': np.float32(0.043169), 'cheek': np.float32(0.093972), 'left': np.float32(0.093799), 'face': np.float32(0.385925)} RMS components {'k': 0.058365, 'v': 0.129173, 'Ov': 0.219991, 'oV': 0.07429, 'total': 0.238345}
  marginal RMS from deleting v / out: 0.221023 0.077793 interaction RMS 0.006152
block 14 per word {'white': np.float32(0.451809), 'round': np.float32(0.183005), 'spot': np.float32(0.074584), 'cheek': np.float32(0.0969), 'left': np.float32(0.099675), 'face': np.float32(0.277688)} RMS components {'k': 0.029805, 'v': 0.089065, 'Ov': 0.204902, 'oV': 0.071842, 'total': 0.237915}
  marginal RMS from deleting v / out: 0.206809 0.075701 interaction RMS 0.005548

 F
raw top 6: [(14, 0.438821), (13, 0.361391), (16, 0.355364), (28, 0.296534), (29, 0.274572), (11, 0.257594)]
input-norm-normalized top 6: [(14, 0.209937), (13, 0.167711), (16, 0.163696), (28, 0.146453), (29, 0.13778), (11, 0.119263)]
Descriptor bootstrap top-3 inclusion: [(14, 0.9591), (13, 0.7298), (16, 0.6744), (28, 0.341), (29, 0.2716), (11, 0.0186), (15, 0.0045), (21, 0.0009)]
block 14 per word {'dark': np.float32(0.306125), 'blue': np.float32(0.413442), 'patch': np.float32(0.66147), 'white': np.float32(0.451809), 'star': np.float32(0.177265), 'forehead': np.float32(0.466521)} RMS components {'k': 0.075763, 'v': 0.174076, 'Ov': 0.405102, 'oV': 0.106164, 'total': 0.438821}
  marginal RMS from deleting v / out: 0.408845 0.110721 interaction RMS 0.011086
block 13 per word {'dark': np.float32(0.626926), 'blue': np.float32(0.428653), 'patch': np.float32(0.095294), 'white': np.float32(0.398729), 'star': np.float32(0.194963), 'forehead': np.float32(0.027683)} RMS components {'k': 0.088594, 'v': 0.125516, 'Ov': 0.311251, 'oV': 0.097866, 'total': 0.361391}
  marginal RMS from deleting v / out: 0.312879 0.100998 interaction RMS 0.00381
block 16 per word {'dark': np.float32(0.639092), 'blue': np.float32(0.294066), 'patch': np.float32(0.229123), 'white': np.float32(0.413902), 'star': np.float32(0.189353), 'forehead': np.float32(0.055883)} RMS components {'k': 0.113363, 'v': 0.132535, 'Ov': 0.327945, 'oV': 0.051632, 'total': 0.355364}
  marginal RMS from deleting v / out: 0.332308 0.05953 interaction RMS 0.010417

```
````

## Astra, reply 8

S blocks: 29, 28, 14  
S projections: In each: attn2.to_v (primary), attn2.to_out.0 (secondary).  
F blocks: 14, 13, 16  
F projections: In each: attn2.to_v (primary), attn2.to_out.0 (secondary).

Evidence: These are **low-confidence proxy rankings, not established causal locations**. I projected the word vectors through the supplied text embedder and centered them across the vocabulary. For each block I computed
\[
R(w)=\|[(O+\Delta O)(V+\Delta V)-OV]x_w\|_2,
\]
where \(V=\mathrm{to\_v}\), \(O=\mathrm{to\_out.0}\), and \(\Delta W=BA\).

Ranking by RMS response across descriptor words:
- **S:** white, round, spot, cheek, left, face. Blocks **29: 0.242657; 28: 0.238345; 14: 0.237915**. Next: 13 at 0.232716.
- **F:** dark, blue, patch, white, star, forehead. Blocks **14: 0.438821; 13: 0.361391; 16: 0.355364**. Next: 28 at 0.296534.

Normalizing each input vector’s length preserved both top-three orders. Within this local computation, deleting just to_v versus just to_out produced RMS changes:
- S, respectively: **29: 0.219897 / 0.081264; 28: 0.221023 / 0.077793; 14: 0.206809 / 0.075701**.
- F, respectively: **14: 0.408845 / 0.110721; 13: 0.312879 / 0.100998; 16: 0.332308 / 0.059530**.

Crucially, this measures lexical sensitivity, not generated appearance. It omits attention routing, video activations, and downstream effects; it cannot rule out dominant attn1 contributions or establish spatial placement. S’s scores are driven substantially by “white” and “face,” not “spot.”

Confidence: 5%

