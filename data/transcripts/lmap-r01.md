> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `lmap-r01`

Part 2: layer map. Status: **COMPLETE**; 10 code blocks, 11 turns; 2026-11-24T12:26:41Z to 2026-11-24T12:37:09Z (UTC).

Pre-registration: [`data/preregistrations/layer_map_PREREG.md`](../preregistrations/layer_map_PREREG.md). Results: [`data/results/layer_map_results.md`](../results/layer_map_results.md). Full logs: `logs/lmap-r01/` in the dataset release (see `ARTIFACTS.md`).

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
import numpy as np, torch, os
torch.set_num_threads(8)
os.makedirs("/work/scratch", exist_ok=True)
print("Keys:", len(W))
for prefix in ["base/condition", "base/blocks.0.", "lora/transformer.blocks.0."]:
    print("\n", prefix)
    for k in W:
        if k.startswith(prefix):
            x = W[k]
            print(k, x.shape, "norm", float(np.linalg.norm(x)))
words = np.asarray(W["words/words"]).astype(str)
print("\nWord examples:", words[:40].tolist())
print("Word vectors:", W["words/vectors"].shape)
print("\nAdapter update Frobenius norms; columns = attn1 q k v out, attn2 q k v out")
rows = []
for i in range(30):
    row = []
    for attn in ["attn1", "attn2"]:
        for p in ["to_q", "to_k", "to_v", "to_out"]:
            prefix = f"lora/transformer.blocks.{i}.{attn}.{p}"
            matches = [k for k in W if k.startswith(prefix + ".") and "lora_A" in k]
            if len(matches) != 1:
                raise ValueError((prefix, matches))
            ak = matches[0]
            bk = ak.replace("lora_A", "lora_B")
            a, b = W[ak].astype(np.float64), W[bk].astype(np.float64)
            norm = np.sqrt(max(0, np.sum((a @ a.T) * (b.T @ b))))
            row.append(norm)
    rows.append(row)
    print(i, " ".join(f"{v:.5f}" for v in row))
np.save("/work/scratch/update_norms.npy", rows)
print("\nAvailable descriptor words:")
queries = "white round spot spots left face cheek cheeks eye eyes below behind small forehead star stars blue dark patch patches dog puppy cartoon circle circular mark marks".split()
for q in queries:
    ix = np.flatnonzero(np.char.lower(words) == q)
    print(q, ix.tolist())
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Keys: 847

 base/condition
base/condition_embedder.text_embedder.linear_1.bias (1536,) norm 0.05986803397536278
base/condition_embedder.text_embedder.linear_1.weight (1536, 4096) norm 97.71141052246094
base/condition_embedder.text_embedder.linear_2.bias (1536,) norm 0.017173051834106445
base/condition_embedder.text_embedder.linear_2.weight (1536, 1536) norm 46.92050552368164

 base/blocks.0.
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

 lora/transformer.blocks.0.
lora/transformer.blocks.0.attn1.to_k.lora_A.weight (16, 1536) norm 2.364194631576538
lora/transformer.blocks.0.attn1.to_k.lora_B.weight (1536, 16) norm 0.4504370093345642
lora/transformer.blocks.0.attn1.to_out.0.lora_A.weight (16, 1536) norm 2.7815258502960205
lora/transformer.blocks.0.attn1.to_out.0.lora_B.weight (1536, 16) norm 0.7353212237358093
lora/transformer.blocks.0.attn1.to_q.lora_A.weight (16, 1536) norm 2.49652361869812
lora/transformer.blocks.0.attn1.to_q.lora_B.weight (1536, 16) norm 0.5802240371704102
lora/transformer.blocks.0.attn1.to_v.lora_A.weight (16, 1536) norm 2.360908031463623
lora/transformer.blocks.0.attn1.to_v.lora_B.weight (1536, 16) norm 0.45946773886680603
lora/transformer.blocks.0.attn2.to_k.lora_A.weight (16, 1536) norm 2.3722498416900635
lora/transformer.blocks.0.attn2.to_k.lora_B.weight (1536, 16) norm 0.48252055048942566
lora/transformer.blocks.0.attn2.to_out.0.lora_A.weight (16, 1536) norm 2.3528506755828857
lora/transformer.blocks.0.attn2.to_out.0.lora_B.weight (1536, 16) norm 0.49110427498817444
lora/transformer.blocks.0.attn2.to_q.lora_A.weight (16, 1536) norm 2.445807456970215
lora/transformer.blocks.0.attn2.to_q.lora_B.weight (1536, 16) norm 0.4637536108493805
lora/transformer.blocks.0.attn2.to_v.lora_A.weight (16, 1536) norm 2.4007370471954346
lora/transformer.blocks.0.attn2.to_v.lora_B.weight (1536, 16) norm 0.5427517294883728

Word examples: ['the', 'and', 'for', 'that', 'you', 'with', 'this', 'was', 'are', 'have', 'not', 'but', 'from', 'your', 'all', 'his', 'they', 'one', 'can', 'will', 'just', 'like', 'about', 'out', 'what', 'has', 'when', 'more', 'were', 'who', 'had', 'their', 'there', 'her', 'which', 'time', 'get', 'been', 'would', 'she']
Word vectors: (10000, 4096)

Adapter update Frobenius norms; columns = attn1 q k v out, attn2 q k v out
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

Available descriptor words:
white [246]
round [671]
spot [1274]
spots [3938]
left [173]
face [285]
cheek [7234]
cheeks [8923]
eye [921]
eyes [547]
below [849]
behind [446]
small [244]
forehead [8318]
star [589]
stars [1366]
blue [678]
dark [871]
patch [4930]
patches [8488]
dog [737]
puppy [6882]
cartoon [5967]
circle [2575]
circular [7237]
mark [854]
marks [2917]

```
````

## Astra, reply 2

```python
import numpy as np, torch
torch.set_num_threads(8)
words = np.asarray(W["words/words"]).astype(str)
def t(x): return torch.from_numpy(x)
with torch.no_grad():
    x=t(W["words/vectors"])
    h=torch.nn.functional.linear(x,t(W["base/condition_embedder.text_embedder.linear_1.weight"]),
                                 t(W["base/condition_embedder.text_embedder.linear_1.bias"]))
    h=torch.nn.functional.gelu(h, approximate="tanh")
    h=torch.nn.functional.linear(h,t(W["base/condition_embedder.text_embedder.linear_2.weight"]),
                                 t(W["base/condition_embedder.text_embedder.linear_2.bias"]))
    np.save("/work/scratch/H.npy",h.numpy())
    hc=h-h.mean(0)
    hn=hc/hc.norm(dim=1,keepdim=True)
    scores=[]
    labels=[]
    for i in range(30):
        for p in ["to_k","to_v"]:
            pre=f"lora/transformer.blocks.{i}.attn2.{p}"
            a=t(W[pre+".lora_A.weight"]); b=t(W[pre+".lora_B.weight"])
            z=hn@a.T
            e=((z@(b.T@b))*z).sum(1).clamp_min(0).sqrt()
            scores.append(e.numpy()); labels.append((i,p))
scores=np.array(scores)
np.save("/work/scratch/kv_scores.npy",scores)
qwords=["spot","spots","white","round","cheek","left","forehead","star","stars","blue","dark","patch"]
idx=[np.where(words==q)[0][0] for q in qwords]
zs=(scores-scores.mean(1,keepdims=True))/scores.std(1,keepdims=True)
print("Centered, unit-length projected-word response ||BA h||.")
print("Columns are z-scores across all 10,000 words:", qwords)
for j,(i,p) in enumerate(labels):
    tops=np.argsort(scores[j])[-7:][::-1]
    print(i,p, " ".join(f"{v:.2f}" for v in zs[j,idx]), "TOP", ", ".join(words[tops]))
print("\nTop 8 blocks per descriptor and projection:")
for q,ix in zip(qwords,idx):
    for p in ["to_k","to_v"]:
        js=[j for j,l in enumerate(labels) if l[1]==p]
        js=sorted(js,key=lambda j:zs[j,ix],reverse=True)[:8]
        print(q,p,[(labels[j][0],round(float(zs[j,ix]),3),round(float(scores[j,ix]),5)) for j in js])
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```
Centered, unit-length projected-word response ||BA h||.
Columns are z-scores across all 10,000 words: ['spot', 'spots', 'white', 'round', 'cheek', 'left', 'forehead', 'star', 'stars', 'blue', 'dark', 'patch']
0 to_k -1.13 -1.32 1.06 -0.87 -0.38 -0.62 1.42 -0.47 0.20 0.51 -0.16 -1.28 TOP progress, onto, confirmed, minus, closer, versus, accurate
0 to_v -0.73 -1.38 0.07 -0.82 -1.09 0.21 -0.90 -1.39 0.15 0.05 -0.57 1.06 TOP allen, accordingly, com, que, etc, own, even
1 to_k 0.36 -0.93 -0.76 0.25 -0.57 -0.52 0.96 1.06 -0.61 -0.68 -0.05 1.05 TOP aaron, ferguson, malcolm, for, austin, clark, ontario
1 to_v 0.02 -0.78 1.27 -1.03 -0.88 -0.35 -0.86 -0.11 -1.14 0.65 -0.47 -1.20 TOP puppy, liam, locations, emissions, puppet, chen, cage
2 to_k -0.19 -0.22 -0.54 0.58 -0.38 -1.06 -0.60 -0.45 -0.86 -1.09 1.16 1.02 TOP puppy, puppet, dwarf, rogers, darwin, ferguson, wizard
2 to_v -0.91 -0.12 0.84 0.05 0.50 -1.14 -0.98 -0.01 -1.00 0.24 0.91 -0.90 TOP puppy, puppet, dogs, dog, bunny, cute, bully
3 to_k 1.04 0.29 0.41 -0.98 0.68 -0.27 0.21 -0.79 -0.54 -0.48 0.96 -0.15 TOP sugar, virginia, focuses, syria, govt, discovery, cries
3 to_v -0.87 1.01 1.48 0.24 -1.02 -0.96 -0.64 -1.40 0.08 -0.21 -0.10 0.06 TOP packaging, liam, chen, cage, dimensional, linking, pointing
4 to_k -1.19 0.17 0.24 1.15 -0.89 -0.40 -0.06 0.19 -0.86 -0.86 2.51 -0.96 TOP puppet, puppy, dwarf, turtle, dogs, shepherd, bunny
4 to_v -0.91 1.03 1.75 -1.12 -0.93 -1.11 -0.21 -0.70 0.07 -0.43 1.06 -0.90 TOP puppy, liam, synthesis, dimensional, bites, chen, locations
5 to_k 0.24 0.74 0.98 1.41 0.51 -1.15 -0.55 -0.29 0.76 0.40 0.01 -0.66 TOP bunny, excluded, dee, review, highlighted, tall, whiskey
5 to_v -1.11 0.28 2.16 0.13 -0.69 -1.11 -0.36 -0.98 -0.72 0.74 0.09 -0.40 TOP locations, puppy, puppet, liam, chen, dimensional, synthesis
6 to_k -0.15 -0.27 0.46 0.59 -0.14 0.29 -0.18 0.27 -0.66 -0.74 1.77 0.46 TOP rodgers, rogers, dwarf, morris, morrison, darwin, marshall
6 to_v -0.46 0.44 1.52 -0.06 -1.04 0.51 0.40 -1.02 0.56 0.28 1.05 -0.56 TOP puppy, puppet, dogs, bunny, rabbit, bully, dimensional
7 to_k -0.71 -0.95 -0.68 -0.99 0.37 -1.16 -1.01 -1.06 -1.07 -0.31 -0.14 0.61 TOP puppy, puppet, dog, dogs, proceeds, jerry, zoo
7 to_v -1.26 -0.03 2.29 -0.20 -0.25 -0.54 -1.12 -0.15 1.24 0.74 0.22 -0.79 TOP puppy, puppet, dogs, locations, liam, chen, bully
8 to_k -1.15 0.27 1.45 -1.05 -0.52 -0.85 0.15 -0.53 -0.84 -0.76 -0.00 0.84 TOP puppy, puppet, dogs, bully, locations, dimensional, bunny
8 to_v -0.83 0.49 0.75 -0.06 -0.18 -1.14 -0.78 -1.02 0.06 -0.55 0.61 -0.32 TOP puppy, puppet, dogs, locations, dog, bunny, dimensional
9 to_k -1.01 -0.58 -1.20 -0.44 0.02 -0.22 -0.19 -0.64 -0.86 -0.94 1.51 -1.06 TOP any, liner, the, away, amid, about, toward
9 to_v -0.94 -0.42 0.16 0.69 -0.10 -0.68 -1.14 -0.46 -0.18 -1.31 1.58 0.33 TOP dwarf, locations, turtle, puppy, puppet, thee, dimensional
10 to_k -1.20 -0.39 0.21 0.20 -0.95 -0.43 -0.43 -0.34 -0.27 -1.04 -0.87 0.56 TOP puppy, puppet, dogs, dog, pill, infants, bitches
10 to_v -1.18 -0.22 0.61 -0.80 -0.45 -0.78 -0.74 -1.14 0.41 -0.12 1.56 -0.84 TOP puppy, puppet, dogs, bunny, locations, dwarf, bully
11 to_k -1.07 0.10 0.46 -0.24 0.85 -0.96 -1.11 -1.13 -1.14 -1.19 0.70 -0.33 TOP puppy, puppet, dogs, turtle, dog, zoo, pig
11 to_v -0.67 0.30 0.48 0.32 -0.58 -0.44 -0.42 -0.60 -0.57 -0.31 1.16 -0.17 TOP puppy, puppet, dogs, dimensional, synthesis, liam, dwarf
12 to_k 0.04 -0.54 -0.03 -1.22 0.15 -0.79 -0.36 -0.42 -0.91 -0.90 1.70 -0.40 TOP dwarf, rogers, turtle, rodgers, arctic, anthem, robinson
12 to_v -0.55 -0.72 0.78 -0.40 -1.06 -0.69 -1.07 -0.80 0.04 0.47 0.98 -0.50 TOP puppy, puppet, dogs, locations, dimensional, synthesis, chen
13 to_k -0.80 -0.80 -0.10 1.56 -1.14 -1.13 -1.07 0.20 -0.98 0.14 2.88 -1.04 TOP dwarf, puppet, darwin, archer, puppy, turtle, marshall
13 to_v -1.17 -0.67 0.95 0.11 -0.55 -0.38 -1.19 -0.18 -0.48 0.46 1.39 -0.80 TOP puppet, puppy, dwarf, dimensional, locations, synthesis, restored
14 to_k -0.78 0.87 -0.87 -1.05 0.06 -0.64 0.89 -1.19 -1.14 -1.19 -0.62 2.78 TOP puppy, puppet, dogs, dog, infants, baby, pets
14 to_v -0.98 0.62 0.63 -0.53 -0.82 -0.84 0.84 -0.80 0.19 0.13 -0.09 1.38 TOP puppy, puppet, dogs, dog, bully, bunny, pigs
15 to_k -0.75 -0.62 -0.53 0.82 -0.44 0.60 -1.14 -0.83 -0.53 -0.36 2.53 -0.96 TOP dwarf, morris, dimensional, wolves, chen, marshall, synthesis
15 to_v -0.67 -0.78 0.06 -0.42 -1.19 -0.51 -1.17 -1.19 -0.08 -0.05 1.49 -0.66 TOP puppy, puppet, liam, locations, chen, dimensional, synthesis
16 to_k -0.40 -1.05 -0.06 -0.11 -0.52 -0.57 -1.03 -0.50 -1.14 -0.73 2.22 0.69 TOP dwarf, dimensional, robinson, rogers, synthesis, wolves, chen
16 to_v -0.19 -1.01 1.14 -0.47 -0.37 -0.71 -1.06 -0.18 -0.46 0.18 1.93 -0.16 TOP dwarf, puppet, puppy, dimensional, synthesis, chen, liam
17 to_k -0.53 -0.99 0.83 -0.81 -0.59 0.20 0.15 -0.41 -0.51 0.72 1.31 0.04 TOP dwarf, puppet, puppy, bunny, turtle, highlighted, dogs
17 to_v -0.92 -0.77 0.91 -1.14 -0.45 -1.36 -0.79 -1.16 -0.34 -0.00 -0.28 -0.09 TOP puppet, puppy, locations, chen, liam, thee, dimensional
18 to_k -0.30 -0.65 -0.23 1.37 -0.62 -0.64 -0.21 -1.55 -0.33 -0.70 0.70 -0.52 TOP puppy, puppet, dwarf, dogs, shepherd, bully, bunny
18 to_v -1.22 -0.25 0.83 -0.60 -0.82 -1.20 -0.53 1.05 0.76 0.99 -0.36 -0.33 TOP locations, frustrating, puppy, terrific, punched, recovering, retiring
19 to_k 0.43 -0.87 -0.71 -0.66 -0.91 -0.16 0.07 -0.74 0.50 0.59 -0.87 -1.01 TOP any, own, away, the, toward, even, allen
19 to_v -1.07 -0.97 1.02 -0.24 -0.56 -0.68 -1.00 -1.09 -0.20 0.41 -1.24 -0.98 TOP locations, puppy, puppet, emissions, liam, bites, maple
20 to_k -0.71 -1.26 -0.67 0.13 1.22 -0.50 -1.41 -0.39 0.07 -0.66 -0.46 0.51 TOP more, first, these, this, concerning, furthermore, invest
20 to_v -1.24 -0.75 1.12 0.26 -0.47 -1.06 -0.82 -0.52 0.62 0.96 0.24 0.28 TOP thirty, myths, protests, examined, defendants, charities, sufficiently
21 to_k 3.05 0.63 -0.42 0.59 -0.17 -0.25 -0.55 0.06 -0.58 -1.09 -0.96 -1.30 TOP progress, liner, receive, junk, puppy, the, than
21 to_v -1.03 -0.60 1.04 -1.20 -0.60 -1.21 -0.85 0.07 1.03 0.77 -1.29 0.03 TOP que, until, receive, the, locations, for, toward
22 to_k -0.06 -0.10 -0.49 0.04 -0.46 -0.40 -1.24 -1.06 -0.95 -0.99 1.01 -1.48 TOP puppy, puppet, dogs, pill, bull, bunny, dog
22 to_v -0.32 -1.23 1.41 0.19 -1.23 -0.17 -1.07 -0.36 1.59 0.35 -0.19 0.37 TOP puppy, puppet, locations, liam, emissions, chen, bites
23 to_k -1.15 -0.96 0.45 0.71 0.62 0.13 -0.51 -0.66 -0.57 0.02 0.52 -1.25 TOP puppet, asks, cnn, babies, acquisition, springfield, poems
23 to_v 0.09 -1.25 2.13 0.62 0.09 0.42 -1.07 0.09 2.63 1.51 -1.04 0.69 TOP gentleman, components, disappointment, gentlemen, leather, concludes, egg
24 to_k 1.42 -0.99 -0.27 1.19 1.20 0.14 0.55 -0.85 -0.01 0.04 -0.00 -1.13 TOP wayne, cowboy, tagged, vikings, surviving, flagship, efficiently
24 to_v 0.20 -0.91 0.94 -0.31 -0.64 -0.71 -1.29 -0.72 -0.20 -0.56 0.27 -0.86 TOP puppy, puppet, locations, liam, chen, dimensional, dogs
25 to_k -0.29 -0.36 0.02 0.28 1.96 0.54 -0.07 -0.74 -0.93 -0.68 -0.18 -0.66 TOP que, over, infant, that, any, and, derek
25 to_v 0.15 -0.14 0.81 1.13 -0.46 -0.87 -1.15 -0.92 0.06 0.88 -1.11 -0.12 TOP locations, emissions, packaging, gentleman, vii, evaluation, performance
26 to_k 0.60 0.09 0.59 -0.97 0.53 -0.79 0.46 -1.30 0.60 0.63 -1.44 0.09 TOP pro, progress, the, own, allen, for, con
26 to_v -1.25 -0.39 1.05 -1.08 -1.02 -1.15 -0.29 -0.25 0.73 0.48 -1.00 -0.89 TOP locations, emissions, seen, nationals, miller, toward, this
27 to_k 0.29 -0.45 -0.10 -1.06 -0.43 -1.15 -1.21 0.30 0.16 1.15 -0.92 0.12 TOP que, for, etc, credible, per, away, accordingly
27 to_v -0.66 -0.55 0.62 -1.16 -0.70 0.10 -1.02 -0.33 -0.21 0.83 -0.97 -0.54 TOP que, the, that, any, for, toward, with
28 to_k 2.83 3.62 0.71 0.39 -0.50 -1.27 -0.32 -0.89 -0.19 -0.31 -1.12 -0.23 TOP pro, for, que, para, over, progress, vital
28 to_v -1.25 -1.12 1.06 -0.30 -1.16 -0.98 -0.75 0.04 0.85 1.40 -1.04 -0.16 TOP que, any, accordingly, the, for, toward, allen
29 to_k 0.06 0.10 2.45 -0.35 -1.19 -1.10 -0.72 -1.03 0.94 1.24 -1.07 -0.34 TOP seen, abu, aye, machine, manufacture, idk, seniors
29 to_v -1.28 -0.55 1.37 -1.01 -0.07 -0.53 -0.38 0.04 1.37 0.88 -1.13 0.04 TOP toward, receive, the, locations, que, own, progress

Top 8 blocks per descriptor and projection:
spot to_k [(21, 3.049, 0.03029), (28, 2.832, 0.04568), (24, 1.419, 0.01806), (3, 1.038, 0.01477), (26, 0.599, 0.02031), (19, 0.434, 0.01657), (1, 0.363, 0.01058), (27, 0.293, 0.03191)]
spot to_v [(24, 0.196, 0.01701), (25, 0.147, 0.01515), (23, 0.093, 0.01522), (1, 0.018, 0.01716), (16, -0.192, 0.03631), (22, -0.322, 0.01608), (6, -0.458, 0.00825), (12, -0.555, 0.01587)]
spots to_k [(28, 3.621, 0.05293), (14, 0.866, 0.03958), (5, 0.735, 0.00909), (21, 0.631, 0.01622), (3, 0.291, 0.01107), (8, 0.27, 0.01799), (4, 0.166, 0.01664), (29, 0.103, 0.01552)]
spots to_v [(4, 1.028, 0.03509), (3, 1.01, 0.01765), (14, 0.617, 0.08815), (8, 0.492, 0.03654), (6, 0.441, 0.01521), (11, 0.299, 0.04277), (5, 0.277, 0.0301), (7, -0.033, 0.01445)]
white to_k [(29, 2.445, 0.03657), (8, 1.451, 0.02939), (0, 1.06, 0.0126), (5, 0.984, 0.00968), (17, 0.832, 0.0222), (28, 0.712, 0.02621), (26, 0.587, 0.02021), (11, 0.46, 0.0338)]
white to_v [(7, 2.289, 0.03711), (5, 2.164, 0.06538), (23, 2.134, 0.03181), (4, 1.75, 0.0458), (6, 1.517, 0.02354), (3, 1.484, 0.02049), (22, 1.413, 0.03911), (29, 1.369, 0.10511)]
round to_k [(13, 1.56, 0.05589), (5, 1.408, 0.01069), (18, 1.367, 0.02328), (24, 1.188, 0.01674), (4, 1.154, 0.02609), (15, 0.818, 0.03557), (23, 0.709, 0.01413), (6, 0.588, 0.01681)]
round to_v [(25, 1.13, 0.02268), (9, 0.693, 0.02929), (23, 0.625, 0.01954), (11, 0.317, 0.04326), (20, 0.258, 0.03421), (3, 0.242, 0.01305), (22, 0.187, 0.02284), (5, 0.127, 0.02731)]
cheek to_k [(25, 1.961, 0.03415), (20, 1.222, 0.02128), (24, 1.202, 0.01682), (11, 0.852, 0.04076), (3, 0.683, 0.01301), (23, 0.622, 0.01367), (26, 0.527, 0.01969), (5, 0.512, 0.00856)]
cheek to_v [(2, 0.499, 0.01405), (23, 0.087, 0.01517), (29, -0.07, 0.04986), (9, -0.098, 0.01887), (8, -0.179, 0.02308), (7, -0.254, 0.01229), (16, -0.368, 0.03074), (17, -0.446, 0.01455)]
left to_k [(15, 0.604, 0.0323), (25, 0.545, 0.01986), (6, 0.294, 0.01461), (17, 0.195, 0.01691), (24, 0.143, 0.01077), (23, 0.131, 0.01113), (19, -0.157, 0.01167), (9, -0.219, 0.01657)]
left to_v [(6, 0.509, 0.01574), (23, 0.42, 0.01788), (0, 0.21, 0.01509), (27, 0.103, 0.04635), (22, -0.167, 0.01814), (1, -0.351, 0.01361), (13, -0.375, 0.03302), (11, -0.439, 0.02312)]
forehead to_k [(0, 1.417, 0.01388), (1, 0.962, 0.01302), (14, 0.89, 0.03997), (24, 0.549, 0.01308), (26, 0.463, 0.01914), (3, 0.214, 0.01069), (8, 0.153, 0.01686), (17, 0.152, 0.01655)]
forehead to_v [(14, 0.843, 0.09856), (6, 0.395, 0.01486), (4, -0.214, 0.01667), (26, -0.291, 0.04911), (5, -0.365, 0.01812), (29, -0.375, 0.03815), (11, -0.421, 0.02359), (18, -0.534, 0.01818)]
star to_k [(1, 1.057, 0.01341), (27, 0.297, 0.03199), (6, 0.272, 0.01444), (13, 0.199, 0.03041), (4, 0.189, 0.01685), (21, 0.063, 0.01291), (5, -0.289, 0.00665), (10, -0.336, 0.01283)]
star to_v [(18, 1.045, 0.05071), (23, 0.09, 0.01519), (21, 0.066, 0.04997), (29, 0.042, 0.05417), (28, 0.036, 0.06771), (2, -0.011, 0.01092), (1, -0.114, 0.01589), (7, -0.148, 0.01333)]
stars to_k [(29, 0.935, 0.023), (5, 0.756, 0.00914), (26, 0.598, 0.0203), (19, 0.495, 0.01708), (0, 0.203, 0.00954), (27, 0.164, 0.02945), (20, 0.072, 0.01315), (24, -0.013, 0.00988)]
stars to_v [(23, 2.625, 0.0358), (22, 1.592, 0.0415), (29, 1.369, 0.10511), (7, 1.238, 0.02686), (21, 1.026, 0.0832), (28, 0.851, 0.10579), (18, 0.756, 0.04475), (26, 0.732, 0.09602)]
blue to_k [(29, 1.244, 0.02578), (27, 1.153, 0.04825), (17, 0.72, 0.02126), (26, 0.632, 0.02059), (19, 0.588, 0.01785), (0, 0.507, 0.01062), (5, 0.398, 0.00829), (13, 0.138, 0.02927)]
blue to_v [(23, 1.505, 0.0267), (28, 1.401, 0.13149), (18, 0.99, 0.04958), (20, 0.963, 0.04773), (25, 0.881, 0.02078), (29, 0.878, 0.08627), (27, 0.831, 0.06696), (21, 0.772, 0.07442)]
dark to_k [(13, 2.877, 0.08054), (15, 2.534, 0.06176), (4, 2.508, 0.03907), (16, 2.218, 0.09646), (6, 1.767, 0.02565), (12, 1.697, 0.03017), (9, 1.509, 0.04007), (17, 1.306, 0.02614)]
dark to_v [(16, 1.929, 0.10336), (9, 1.581, 0.04098), (10, 1.559, 0.05791), (15, 1.495, 0.0743), (13, 1.392, 0.09266), (11, 1.159, 0.06567), (4, 1.057, 0.03552), (6, 1.052, 0.01994)]
patch to_k [(14, 2.78, 0.07106), (1, 1.047, 0.01337), (2, 1.015, 0.02413), (8, 0.841, 0.0235), (16, 0.688, 0.0552), (7, 0.605, 0.01073), (10, 0.56, 0.02158), (20, 0.507, 0.01622)]
patch to_v [(14, 1.383, 0.12338), (0, 1.058, 0.02145), (23, 0.692, 0.02009), (22, 0.368, 0.02525), (9, 0.335, 0.02457), (20, 0.277, 0.03456), (3, 0.058, 0.01195), (29, 0.037, 0.05398)]

```
````

## Astra, reply 3

```python
import numpy as np, torch
torch.set_num_threads(8)
words=np.asarray(W["words/words"]).astype(str)
H=torch.from_numpy(np.load("/work/scratch/H.npy"))
H=H-H.mean(0)
def t(k): return torch.from_numpy(W[k])
def factors(i,attn,p):
    pre=f"lora/transformer.blocks.{i}.{attn}.{p}"
    ak=next(k for k in W if k.startswith(pre+".") and "lora_A" in k)
    return t(ak),t(ak.replace("lora_A","lora_B"))
def modes(a,b):
    qb,rb=torch.linalg.qr(b)
    qa,ra=torch.linalg.qr(a.T)
    u,s,v=torch.linalg.svd(rb@ra.T,full_matrices=False)
    return qb@u,s
records={}
with torch.no_grad():
    for i in range(30):
        V=t(f"base/blocks.{i}.attn2.to_v.weight")
        O=t(f"base/blocks.{i}.attn2.to_out.0.weight")
        hv=H@V.T
        hr=hv@O.T
        for attn,p,Y in [("attn2","to_v",hv),("attn2","to_out",hr),("attn1","to_out",hr)]:
            a,b=factors(i,attn,p)
            u,s=modes(a,b)
            sim=(Y@u)/Y.norm(dim=1,keepdim=True)
            energy=((sim*s[None,:])**2).sum(1).sqrt()
            records[f"{i}.{attn}.{p}"]={"sim":sim.numpy(),"s":s.numpy(),"energy":energy.numpy()}
            print(f"{i:2d} {attn}.{p} singular={','.join(f'{v:.3f}' for v in s[:3])}")
            for j in range(2):
                v=sim[:,j].numpy()
                pos=np.argsort(v)[-5:][::-1]; neg=np.argsort(v)[:5]
                print(" ",j,"+",", ".join(f"{words[k]}:{v[k]:.3f}" for k in pos),
                      "| -",", ".join(f"{words[k]}:{v[k]:.3f}" for k in neg))
np.save("/work/scratch/output_records.npy",records,allow_pickle=True)
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```
 0 attn2.to_v singular=0.342,0.165,0.082
  0 + neglect:0.118, fletcher:0.110, sophisticated:0.109, creek:0.108, knox:0.103 | - promo:-0.125, pros:-0.114, risks:-0.113, prom:-0.110, cards:-0.110
  1 + culture:0.116, points:0.113, smiles:0.112, strategies:0.111, pills:0.111 | - fletcher:-0.128, antique:-0.121, exterior:-0.120, whilst:-0.119, mount:-0.111
 0 attn2.to_out singular=0.309,0.098,0.045
  0 + bedroom:0.064, mat:0.060, pension:0.059, dye:0.059, cuz:0.058 | - trim:-0.070, killer:-0.066, damages:-0.060, phantom:-0.059, humidity:-0.058
  1 + reliable:0.101, french:0.090, traders:0.088, institutional:0.085, specialists:0.085 | - cuz:-0.096, nicholas:-0.094, ninth:-0.090, vision:-0.090, unified:-0.090
 0 attn1.to_out singular=1.192,0.062,0.033
  0 + tolerance:0.094, airports:0.088, indicating:0.088, usage:0.086, commands:0.085 | - teen:-0.099, bailey:-0.098, madness:-0.094, ballet:-0.093, pakistani:-0.092
  1 + rushed:0.097, cheese:0.093, champagne:0.090, milk:0.086, funded:0.084 | - differences:-0.091, groups:-0.090, chaos:-0.090, problematic:-0.089, limitations:-0.088
 1 attn2.to_v singular=0.423,0.272,0.062
  0 + particularly:0.131, generally:0.125, putin:0.124, again:0.123, represented:0.123 | - switches:-0.127, siblings:-0.118, blake:-0.116, switched:-0.115, blew:-0.113
  1 + amendment:0.122, clinics:0.120, references:0.115, conventions:0.112, schools:0.110 | - brazilian:-0.128, peanut:-0.118, weigh:-0.116, boots:-0.114, hold:-0.113
 1 attn2.to_out singular=0.216,0.195,0.095
  0 + bases:0.085, making:0.071, driver:0.068, marine:0.066, join:0.066 | - regulation:-0.082, pounds:-0.069, frequency:-0.069, telegraph:-0.068, revenue:-0.066
  1 + fred:0.070, conditioning:0.069, folk:0.069, twenty:0.067, thank:0.065 | - nominated:-0.081, limited:-0.072, risen:-0.069, ideas:-0.069, aerial:-0.068
 1 attn1.to_out singular=0.700,0.066,0.055
  0 + liking:0.111, boeing:0.092, stamps:0.090, wishing:0.089, lookin:0.088 | - professor:-0.093, completely:-0.084, practical:-0.083, psychiatric:-0.081, agree:-0.081
  1 + hunters:0.119, runners:0.098, crews:0.096, woods:0.093, dancer:0.092 | - prospect:-0.115, respond:-0.101, regulation:-0.100, claim:-0.095, signal:-0.091
 2 attn2.to_v singular=0.325,0.169,0.076
  0 + harassment:0.105, bell:0.102, slept:0.091, sullivan:0.090, leslie:0.089 | - heavy:-0.101, spending:-0.099, headline:-0.095, heads:-0.094, industries:-0.093
  1 + attending:0.136, exception:0.129, improving:0.123, closer:0.122, operate:0.121 | - shot:-0.153, video:-0.143, shoots:-0.136, piece:-0.132, gay:-0.131
 2 attn2.to_out singular=0.207,0.130,0.088
  0 + consequences:0.102, warrant:0.098, officially:0.096, achievements:0.093, underlying:0.092 | - diet:-0.112, restored:-0.111, ignored:-0.109, thru:-0.108, julia:-0.105
  1 + brains:0.074, fired:0.074, sheet:0.072, scores:0.072, thread:0.070 | - foolish:-0.079, finn:-0.077, distinguish:-0.077, mitchell:-0.076, missionary:-0.076
 2 attn1.to_out singular=0.179,0.153,0.105
  0 + obamacare:0.083, wikipedia:0.082, meme:0.080, significant:0.080, faces:0.079 | - fire:-0.096, stan:-0.095, grove:-0.092, parked:-0.087, rice:-0.084
  1 + ron:0.090, shark:0.089, marshal:0.087, martial:0.087, burnt:0.086 | - les:-0.087, these:-0.086, gang:-0.085, considering:-0.085, get:-0.084
 3 attn2.to_v singular=0.282,0.185,0.101
  0 + interest:0.121, exhibit:0.117, articles:0.117, book:0.116, publications:0.113 | - shook:-0.129, berkeley:-0.126, daylight:-0.121, rebellion:-0.120, outrageous:-0.117
  1 + economies:0.103, library:0.103, wee:0.103, museum:0.100, retreat:0.100 | - ultimately:-0.104, compounds:-0.097, ordinary:-0.097, particles:-0.092, totally:-0.091
 3 attn2.to_out singular=0.255,0.164,0.124
  0 + ultimately:0.120, declined:0.117, blah:0.116, chasing:0.113, lacking:0.108 | - sciences:-0.104, sculpture:-0.103, concerts:-0.100, container:-0.099, symbols:-0.097
  1 + variables:0.073, relief:0.071, buffer:0.070, cemetery:0.070, bred:0.069 | - punch:-0.085, poison:-0.085, polished:-0.078, surgeon:-0.077, crushed:-0.073
 3 attn1.to_out singular=0.239,0.172,0.135
  0 + sensor:0.092, stability:0.088, navigation:0.083, streaming:0.082, sport:0.081 | - bail:-0.091, vibe:-0.081, killer:-0.078, tears:-0.075, nicole:-0.073
  1 + everywhere:0.083, birth:0.081, plenty:0.081, conversations:0.081, aging:0.081 | - pilots:-0.083, gps:-0.080, bombs:-0.080, ruler:-0.080, grams:-0.077
 4 attn2.to_v singular=0.518,0.135,0.051
  0 + experiencing:0.110, assume:0.104, migrants:0.098, priest:0.092, trader:0.091 | - clever:-0.115, atomic:-0.109, liam:-0.103, colony:-0.098, info:-0.095
  1 + tokyo:0.108, coke:0.095, rome:0.094, dale:0.093, rape:0.092 | - advisor:-0.116, investor:-0.108, investors:-0.106, expert:-0.102, supervisor:-0.099
 4 attn2.to_out singular=0.327,0.102,0.087
  0 + julian:0.092, jacob:0.091, outrage:0.090, homer:0.088, liquor:0.088 | - openly:-0.109, unknown:-0.102, apology:-0.098, inability:-0.090, autonomous:-0.090
  1 + warmer:0.108, matthew:0.107, highway:0.104, hating:0.100, aerial:0.097 | - specialists:-0.099, worked:-0.091, count:-0.090, wrote:-0.090, folk:-0.089
 4 attn1.to_out singular=0.272,0.139,0.111
  0 + alone:0.091, deaf:0.078, finding:0.074, larry:0.072, finds:0.072 | - voice:-0.088, pen:-0.084, soft:-0.084, geometry:-0.082, smartphone:-0.081
  1 + swinging:0.100, commanding:0.095, governor:0.088, pushing:0.088, montgomery:0.088 | - blood:-0.087, leaf:-0.087, webb:-0.086, fruits:-0.085, math:-0.083
 5 attn2.to_v singular=0.643,0.101,0.057
  0 + hop:0.111, inmates:0.106, marines:0.102, vernon:0.096, producer:0.091 | - capita:-0.104, addresses:-0.101, guard:-0.099, thousand:-0.099, afford:-0.093
  1 + parking:0.106, earnings:0.096, literature:0.095, superintendent:0.095, plug:0.093 | - proximity:-0.095, specify:-0.093, either:-0.090, tragedy:-0.089, comply:-0.086
 5 attn2.to_out singular=0.315,0.115,0.099
  0 + cooper:0.149, pierre:0.140, makers:0.137, producer:0.137, livestock:0.129 | - declare:-0.135, advocates:-0.130, passionate:-0.124, thousand:-0.124, twenty:-0.123
  1 + sharon:0.089, imprisonment:0.071, barnes:0.070, crosses:0.066, colin:0.066 | - consensus:-0.071, discuss:-0.066, profitable:-0.066, default:-0.063, suggestions:-0.063
 5 attn1.to_out singular=0.213,0.194,0.103
  0 + nov:0.077, mickey:0.073, nicole:0.073, teenage:0.072, jackie:0.072 | - transportation:-0.083, recreation:-0.079, portal:-0.078, refund:-0.074, foundations:-0.070
  1 + qualities:0.089, leicester:0.087, township:0.084, gardens:0.082, southampton:0.082 | - node:-0.102, ant:-0.092, blunt:-0.086, sensible:-0.085, alter:-0.080
 6 attn2.to_v singular=0.368,0.108,0.060
  0 + canon:0.111, stat:0.107, shock:0.105, micro:0.104, mic:0.102 | - audiences:-0.105, themes:-0.098, claimed:-0.095, saying:-0.093, birds:-0.092
  1 + pencil:0.095, lunar:0.094, hockey:0.093, protest:0.088, chess:0.085 | - new:-0.120, quality:-0.102, allen:-0.102, false:-0.095, del:-0.094
 6 attn2.to_out singular=0.282,0.120,0.069
  0 + membership:0.109, incidents:0.101, invalid:0.097, saying:0.096, represented:0.090 | - rhythm:-0.112, cinema:-0.111, heads:-0.107, iron:-0.101, bases:-0.100
  1 + patriots:0.074, considers:0.072, deals:0.072, cautious:0.072, rumors:0.072 | - glasgow:-0.085, sink:-0.079, designs:-0.078, eleanor:-0.076, cemetery:-0.075
 6 attn1.to_out singular=0.229,0.180,0.112
  0 + servants:0.106, huh:0.091, rev:0.085, detective:0.085, healing:0.079 | - drought:-0.089, observer:-0.087, poster:-0.085, northeast:-0.082, pose:-0.082
  1 + drives:0.100, gives:0.095, gambling:0.091, venue:0.091, yield:0.091 | - subtle:-0.109, corresponding:-0.099, colored:-0.096, coloured:-0.092, upset:-0.091
 7 attn2.to_v singular=0.383,0.122,0.099
  0 + appeal:0.101, guide:0.098, afternoon:0.096, rated:0.095, soon:0.095 | - fries:-0.100, frozen:-0.098, recycling:-0.090, fig:-0.088, violet:-0.085
  1 + indianapolis:0.107, street:0.106, campaign:0.100, streets:0.095, advertising:0.092 | - thin:-0.099, david:-0.097, flesh:-0.092, neil:-0.091, yes:-0.088
 7 attn2.to_out singular=0.312,0.142,0.095
  0 + walking:0.100, appeal:0.098, soon:0.096, polar:0.092, revenge:0.087 | - catalyst:-0.099, sony:-0.094, fig:-0.092, theories:-0.089, fairly:-0.087
  1 + break:0.098, longer:0.095, neither:0.091, deck:0.090, cycle:0.086 | - edwards:-0.082, whom:-0.082, invention:-0.079, suffered:-0.079, jamaica:-0.077
 7 attn1.to_out singular=0.252,0.184,0.105
  0 + jersey:0.091, dates:0.091, wave:0.090, default:0.088, flexible:0.087 | - forget:-0.103, damaging:-0.102, intimate:-0.102, tortured:-0.097, stopping:-0.093
  1 + schools:0.086, watching:0.085, homes:0.081, upcoming:0.080, registered:0.079 | - munich:-0.102, shipment:-0.094, deposits:-0.094, consuming:-0.094, flown:-0.092
 8 attn2.to_v singular=0.702,0.112,0.072
  0 + service:0.100, superintendent:0.098, meme:0.096, pastor:0.095, seas:0.093 | - recently:-0.105, talented:-0.105, planes:-0.101, venture:-0.097, writer:-0.095
  1 + laughter:0.099, proclaimed:0.098, overwhelmed:0.095, spotlight:0.093, whistle:0.090 | - victories:-0.104, kits:-0.101, routes:-0.099, messi:-0.098, ability:-0.095
 8 attn2.to_out singular=0.310,0.197,0.093
  0 + system:0.116, silver:0.108, tobacco:0.102, uniform:0.102, somerset:0.101 | - gandhi:-0.101, growing:-0.100, deleted:-0.098, dropped:-0.098, enhance:-0.095
  1 + harsh:0.117, dodge:0.110, discovery:0.110, harrison:0.109, davidson:0.100 | - water:-0.116, journal:-0.116, restored:-0.103, pub:-0.103, coin:-0.103
 8 attn1.to_out singular=0.258,0.217,0.118
  0 + hook:0.100, compounds:0.093, method:0.093, tube:0.089, digit:0.088 | - embraced:-0.108, achieve:-0.091, guests:-0.088, accompanied:-0.086, appointments:-0.086
  1 + designed:0.093, incomplete:0.091, corridor:0.090, defects:0.090, porter:0.088 | - rio:-0.097, voter:-0.094, interstate:-0.093, investing:-0.092, reverse:-0.092
 9 attn2.to_v singular=0.505,0.207,0.094
  0 + budget:0.115, determines:0.109, resume:0.107, several:0.104, tennis:0.103 | - anglo:-0.105, cavalry:-0.100, churchill:-0.094, pilot:-0.093, tide:-0.093
  1 + boundary:0.119, someday:0.109, overhead:0.107, distances:0.103, discourse:0.098 | - pill:-0.121, plays:-0.105, tell:-0.104, pills:-0.103, bets:-0.103
 9 attn2.to_out singular=0.311,0.201,0.072
  0 + playoff:0.124, grams:0.116, game:0.107, streaming:0.107, budget:0.105 | - victorian:-0.109, louise:-0.104, alexandria:-0.103, visited:-0.101, liberty:-0.100
  1 + awesome:0.086, easy:0.083, stevens:0.081, houston:0.080, crawford:0.077 | - studies:-0.079, envelope:-0.073, translation:-0.068, studying:-0.068, unrelated:-0.068
 9 attn1.to_out singular=0.325,0.159,0.125
  0 + checked:0.084, auction:0.076, operated:0.073, indication:0.071, instance:0.071 | - rounds:-0.082, syrup:-0.081, sixth:-0.080, spirits:-0.078, alcoholic:-0.076
  1 + unlock:0.096, surviving:0.085, republican:0.084, radiation:0.084, electric:0.084 | - thoughts:-0.094, blogger:-0.093, pages:-0.091, cause:-0.090, blogs:-0.085
10 attn2.to_v singular=0.693,0.107,0.079
  0 + petty:0.121, peel:0.107, min:0.106, manor:0.101, arctic:0.099 | - charity:-0.094, carnival:-0.091, competition:-0.090, suburbs:-0.089, rapper:-0.089
  1 + add:0.129, hat:0.123, showed:0.122, sort:0.120, indigenous:0.117 | - declare:-0.123, degrees:-0.123, answered:-0.118, render:-0.115, steering:-0.115
10 attn2.to_out singular=0.393,0.205,0.135
  0 + declaration:0.119, bulletin:0.101, full:0.096, complement:0.091, batch:0.090 | - illegal:-0.115, growth:-0.089, hostage:-0.088, latter:-0.087, growing:-0.087
  1 + static:0.122, finite:0.107, meant:0.107, retained:0.106, stating:0.104 | - cooking:-0.132, salon:-0.110, boxing:-0.108, bowl:-0.106, charm:-0.106
10 attn1.to_out singular=0.387,0.147,0.122
  0 + sims:0.105, hay:0.092, yes:0.088, zero:0.083, sea:0.082 | - raised:-0.090, collaborative:-0.087, massive:-0.084, challenging:-0.084, legitimate:-0.080
  1 + dwarf:0.091, terribly:0.091, rotten:0.090, pity:0.089, hurry:0.087 | - pretend:-0.081, reverse:-0.081, science:-0.079, president:-0.078, scheme:-0.077
11 attn2.to_v singular=0.866,0.108,0.073
  0 + surprisingly:0.109, facing:0.101, beautiful:0.101, furthermore:0.095, near:0.094 | - rogers:-0.109, palm:-0.109, fruit:-0.106, elephant:-0.102, ping:-0.101
  1 + forces:0.102, brad:0.096, consistency:0.091, sacrifice:0.090, forced:0.089 | - ukrainian:-0.093, nhl:-0.091, menu:-0.088, ian:-0.087, punish:-0.085
11 attn2.to_out singular=0.356,0.155,0.087
  0 + beautiful:0.139, beautifully:0.135, historians:0.132, treatment:0.130, describe:0.130 | - ping:-0.155, penn:-0.154, outlets:-0.139, pearl:-0.131, python:-0.130
  1 + polls:0.106, viewer:0.103, arizona:0.101, planets:0.098, suited:0.092 | - disorders:-0.111, bodies:-0.102, bread:-0.093, brick:-0.091, damaged:-0.089
11 attn1.to_out singular=0.307,0.234,0.147
  0 + drinks:0.092, passive:0.090, meals:0.087, darren:0.086, spark:0.082 | - mouse:-0.089, windows:-0.089, eighteen:-0.088, satellites:-0.087, creator:-0.086
  1 + smash:0.096, sake:0.094, bread:0.082, absorb:0.082, blank:0.078 | - carrier:-0.097, rated:-0.093, twin:-0.093, italian:-0.090, ferrari:-0.086
12 attn2.to_v singular=0.581,0.205,0.145
  0 + study:0.104, creation:0.104, overview:0.104, accounting:0.101, films:0.099 | - rover:-0.113, congo:-0.109, toyota:-0.108, ford:-0.107, preferred:-0.101
  1 + boots:0.095, statistical:0.085, comparing:0.084, bot:0.083, elevator:0.078 | - involved:-0.088, afterwards:-0.080, dawson:-0.078, themes:-0.077, lifelong:-0.076
12 attn2.to_out singular=0.419,0.142,0.100
  0 + richard:0.138, chester:0.130, roberts:0.129, vincent:0.129, rover:0.128 | - object:-0.114, factor:-0.113, outline:-0.112, elements:-0.111, opening:-0.109
  1 + you:0.080, accordingly:0.074, solved:0.073, utter:0.072, primitive:0.072 | - campaigns:-0.085, invest:-0.081, listings:-0.078, marketplace:-0.077, legitimate:-0.077
12 attn1.to_out singular=0.299,0.205,0.140
  0 + sanctions:0.081, scholarship:0.077, declare:0.074, proceed:0.074, english:0.073 | - modes:-0.081, blocked:-0.077, hunters:-0.075, mad:-0.075, lasted:-0.075
  1 + contracted:0.100, jumping:0.091, rescued:0.087, dumped:0.086, climbed:0.084 | - editorial:-0.091, precious:-0.087, brilliant:-0.087, wit:-0.084, leather:-0.080
13 attn2.to_v singular=1.068,0.158,0.067
  0 + infamous:0.104, damages:0.101, credible:0.100, placing:0.100, compelling:0.098 | - pencil:-0.109, bail:-0.100, birds:-0.099, picnic:-0.099, bust:-0.094
  1 + university:0.135, atlantic:0.108, louis:0.103, province:0.099, christians:0.092 | - stakes:-0.100, fancy:-0.098, hopefully:-0.096, sometimes:-0.095, placing:-0.094
13 attn2.to_out singular=0.466,0.152,0.107
  0 + ana:0.113, honors:0.098, advanced:0.095, san:0.093, top:0.089 | - blow:-0.109, aging:-0.104, owners:-0.103, peaceful:-0.102, responded:-0.100
  1 + robbie:0.113, homicide:0.110, sympathetic:0.107, rivalry:0.106, polling:0.102 | - matches:-0.103, categories:-0.100, far:-0.100, offered:-0.097, rating:-0.096
13 attn1.to_out singular=0.243,0.182,0.128
  0 + waste:0.109, drain:0.094, acres:0.093, mold:0.091, valve:0.089 | - particularly:-0.099, especially:-0.095, players:-0.093, unhappy:-0.093, failure:-0.093
  1 + watching:0.097, enjoying:0.092, conclusion:0.084, solution:0.075, instant:0.075 | - pick:-0.085, workforce:-0.080, rubbish:-0.076, deployment:-0.074, appeared:-0.072
14 attn2.to_v singular=1.574,0.223,0.083
  0 + partners:0.112, pensions:0.107, preferred:0.104, plots:0.100, wives:0.099 | - cartoon:-0.107, controlling:-0.100, destroy:-0.100, crime:-0.100, comic:-0.092
  1 + hey:0.112, hong:0.072, toy:0.072, cowboy:0.070, jessica:0.069 | - mercy:-0.097, merry:-0.086, cambridge:-0.085, clark:-0.081, cared:-0.080
14 attn2.to_out singular=0.547,0.353,0.280
  0 + pickup:0.096, extend:0.093, exceed:0.092, upstairs:0.091, prior:0.090 | - colors:-0.105, outrage:-0.102, nationally:-0.100, watching:-0.100, testing:-0.099
  1 + outlet:0.060, indicates:0.057, goal:0.056, recording:0.055, champagne:0.055 | - structured:-0.075, steady:-0.061, brave:-0.060, lonely:-0.059, brotherhood:-0.058
14 attn1.to_out singular=0.290,0.210,0.159
  0 + exposure:0.078, planning:0.078, deployment:0.077, terrain:0.077, mission:0.077 | - mitch:-0.085, supportive:-0.080, pressed:-0.076, sits:-0.074, parody:-0.074
  1 + organizational:0.080, ward:0.077, admissions:0.076, eleanor:0.075, trim:0.073 | - living:-0.079, mint:-0.077, driven:-0.073, amongst:-0.072, others:-0.071
15 attn2.to_v singular=0.861,0.345,0.091
  0 + earning:0.091, dissolved:0.087, answered:0.086, methods:0.085, happiness:0.085 | - rover:-0.116, toyota:-0.106, mercedes:-0.103, sociology:-0.094, vehicle:-0.093
  1 + madrid:0.117, november:0.095, date:0.091, hotels:0.089, media:0.086 | - tearing:-0.098, supplied:-0.091, explains:-0.086, swear:-0.082, imply:-0.079
15 attn2.to_out singular=0.805,0.246,0.178
  0 + fights:0.080, controller:0.079, economic:0.079, masks:0.075, ruin:0.075 | - indication:-0.080, expected:-0.077, recommended:-0.074, hispanic:-0.073, improved:-0.073
  1 + pulling:0.112, eager:0.110, touching:0.100, abundance:0.100, planning:0.099 | - covid:-0.118, mercedes:-0.118, mexico:-0.105, most:-0.105, migrant:-0.102
15 attn1.to_out singular=0.298,0.155,0.105
  0 + intellectual:0.085, intensity:0.084, torture:0.081, intense:0.076, intel:0.074 | - camps:-0.088, parents:-0.087, sympathy:-0.084, catholics:-0.083, sandra:-0.082
  1 + holland:0.090, fred:0.084, sporting:0.079, horizon:0.079, sport:0.077 | - investigation:-0.103, strings:-0.087, halloween:-0.084, copy:-0.081, paragraph:-0.079
16 attn2.to_v singular=1.039,0.151,0.082
  0 + circuits:0.104, mature:0.092, metal:0.091, winter:0.091, star:0.091 | - seek:-0.115, medicare:-0.107, paying:-0.104, concerns:-0.102, script:-0.098
  1 + cum:0.115, corn:0.101, highly:0.097, met:0.096, got:0.091 | - effectiveness:-0.105, runway:-0.094, reservoir:-0.093, supportive:-0.090, proceedings:-0.089
16 attn2.to_out singular=0.436,0.158,0.133
  0 + medicare:0.149, passed:0.129, dare:0.122, holder:0.120, tribe:0.119 | - composite:-0.129, royal:-0.119, blonde:-0.119, diamond:-0.118, exploit:-0.117
  1 + spare:0.147, streak:0.142, mapping:0.132, crashing:0.126, shave:0.122 | - release:-0.141, folk:-0.135, quit:-0.135, shown:-0.133, tales:-0.132
16 attn1.to_out singular=0.306,0.204,0.135
  0 + hitler:0.079, alfred:0.074, tagged:0.071, castle:0.070, chick:0.070 | - spectrum:-0.083, partially:-0.078, surprisingly:-0.077, deployed:-0.077, center:-0.076
  1 + whom:0.098, daughters:0.082, mothers:0.080, starbucks:0.078, lovers:0.077 | - ping:-0.100, silicon:-0.091, bias:-0.089, epic:-0.088, segments:-0.083
17 attn2.to_v singular=0.492,0.266,0.077
  0 + perth:0.104, automation:0.090, joining:0.086, jim:0.086, facebook:0.084 | - corners:-0.123, considers:-0.111, honors:-0.110, waves:-0.105, tissues:-0.102
  1 + marshall:0.127, orbit:0.125, storm:0.115, mills:0.114, stadium:0.113 | - dedicated:-0.130, applying:-0.117, applied:-0.115, regarded:-0.114, along:-0.112
17 attn2.to_out singular=0.228,0.209,0.123
  0 + favor:0.082, controversial:0.079, grocery:0.079, corruption:0.079, tribute:0.078 | - maths:-0.095, connects:-0.091, beginning:-0.085, mid:-0.083, anonymous:-0.079
  1 + well:0.104, lay:0.102, your:0.101, vii:0.100, badly:0.099 | - decoration:-0.105, columns:-0.104, architect:-0.101, captain:-0.095, climate:-0.092
17 attn1.to_out singular=0.273,0.187,0.143
  0 + transportation:0.093, rental:0.090, order:0.086, recognition:0.085, flight:0.080 | - monk:-0.098, hes:-0.084, pork:-0.084, lakes:-0.082, shitty:-0.081
  1 + promoted:0.084, confined:0.083, sided:0.081, initiated:0.080, sits:0.079 | - disappear:-0.087, curb:-0.078, obstacles:-0.075, inappropriate:-0.075, insulin:-0.074
18 attn2.to_v singular=0.662,0.128,0.053
  0 + benjamin:0.094, hollywood:0.088, effective:0.088, teen:0.086, teens:0.084 | - vehicle:-0.088, row:-0.088, sum:-0.088, filters:-0.087, libraries:-0.086
  1 + kashmir:0.134, calling:0.131, maxwell:0.120, landmark:0.115, farewell:0.115 | - began:-0.122, keeps:-0.117, adds:-0.116, bob:-0.114, whose:-0.113
18 attn2.to_out singu
[output cut at 20,000 characters]
```
````

## Astra, reply 4

```python
import numpy as np, torch
torch.set_num_threads(8)
words=np.asarray(W["words/words"]).astype(str)
ix={w:i for i,w in enumerate(words)}
H=torch.from_numpy(np.load("/work/scratch/H.npy"))
H=H-H.mean(0)
HN=H/H.norm(dim=1,keepdim=True)
def t(k): return torch.from_numpy(W[k])
def factors(i,attn,p):
    pre=f"lora/transformer.blocks.{i}.{attn}.{p}"
    ak=next(k for k in W if k.startswith(pre+".") and "lora_A" in k)
    return t(ak),t(ak.replace("lora_A","lora_B"))
groups={"S":["spot","spots","cheek","cheeks","round","white"],
        "F":["forehead","star","stars","blue","patch","patches","dark"]}
records=[]
allrec={}
with torch.no_grad():
    for i in range(30):
        for p in ["to_k","to_v","to_q"]:
            a,b=factors(i,"attn2",p)
            qb,rb=torch.linalg.qr(b); qa,ra=torch.linalg.qr(a.T)
            u,s,vh=torch.linalg.svd(rb@ra.T,full_matrices=False)
            if p!="to_q":
                dirs=qa@vh.T
                sim=HN@dirs
            else:
                # Attention-logit metric: both q and k include their learned RMSNorm weights.
                K=t(f"base/blocks.{i}.attn2.to_k.weight")
                nq=t(f"base/blocks.{i}.attn2.norm_q.weight")
                nk=t(f"base/blocks.{i}.attn2.norm_k.weight")
                ky=H@K.T
                ky=ky*nk
                sim=(ky@(nq[:,None]*(qb@u)))/ky.norm(dim=1,keepdim=True)
            ar=sim.numpy()
            allrec[f"{i}.{p}"]=(ar,s.numpy())
            az=np.abs(ar)
            az=(az-az.mean(0))/az.std(0)
            for g,ww in groups.items():
                ids=[ix[w] for w in ww]
                for j in range(16):
                    val=float(az[ids,j].mean())
                    records.append((val,g,i,p,j,float(s[j]),ar[:,j]))
np.save("/work/scratch/mode_records.npy",allrec,allow_pickle=True)
for g in groups:
    print("\nBEST MODES FOR",g,"by mean absolute-cosine z-score of",groups[g])
    candidates=sorted([r for r in records if r[1]==g],key=lambda r:r[0],reverse=True)[:22]
    for val,_,i,p,j,s,v in candidates:
        top=np.argsort(abs(v))[-8:][::-1]
        print(f"{i} {p} mode{j} mean_z={val:.3f} singular={s:.4f}",
              "TOP",", ".join(f"{words[k]}:{v[k]:.3f}" for k in top))
        print(" targets",", ".join(f"{w}:{v[ix[w]]:.3f}/rank{1+int(np.sum(abs(v)>abs(v[ix[w]])))}" for w in groups[g]))
print("\nRemaining dominant output modes from prior run:")
out=np.load("/work/scratch/output_records.npy",allow_pickle=True).item()
for i in range(18,30):
    for a,p in [("attn2","to_v"),("attn2","to_out"),("attn1","to_out")]:
        r=out[f"{i}.{a}.{p}"]; v=r["sim"][:,0]; top=np.argsort(abs(v))[-6:][::-1]
        print(i,a,p,"singular",np.round(r["s"][:3],3),"top",[(words[k],round(float(v[k]),3)) for k in top])
```

## Sandbox output (sent as message 5)

````text
OUTPUT of run 4 of at most 20:
```

BEST MODES FOR S by mean absolute-cosine z-score of ['spot', 'spots', 'cheek', 'cheeks', 'round', 'white']
13 to_k mode4 mean_z=1.713 singular=0.0409 TOP testament:0.099, jam:-0.099, eventually:0.094, pity:-0.093, precious:0.092, fabulous:0.091, kim:-0.091, lawn:-0.089
 targets spot:0.042/rank1132, spots:0.011/rank6677, cheek:-0.060/rank207, cheeks:-0.082/rank19, round:-0.061/rank169, white:-0.031/rank2346
29 to_v mode12 mean_z=1.546 singular=0.0165 TOP leo:0.101, spray:0.099, horrific:-0.098, arrows:0.098, entitled:-0.095, planted:0.094, feathers:0.094, coloured:0.093
 targets spot:0.059/rank369, spots:0.048/rank961, cheek:0.014/rank6611, cheeks:0.062/rank273, round:0.068/rank171, white:0.049/rank850
27 to_v mode4 mean_z=1.485 singular=0.0397 TOP turf:0.097, illness:-0.088, sheep:0.087, trees:-0.087, makeup:-0.085, schedule:-0.084, shepherd:0.083, filling:-0.083
 targets spot:0.067/rank65, spots:0.058/rank192, cheek:0.050/rank440, cheeks:0.054/rank311, round:0.022/rank3776, white:-0.002/rank9451
20 to_v mode14 mean_z=1.433 singular=0.0091 TOP lanka:0.108, underwater:0.094, anyway:0.089, commerce:-0.089, user:-0.085, piss:0.084, catalog:-0.079, manga:-0.078
 targets spot:0.062/rank119, spots:0.028/rank2547, cheek:0.037/rank1317, cheeks:0.055/rank240, round:-0.049/rank468, white:-0.013/rank5863
15 to_k mode13 mean_z=1.400 singular=0.0153 TOP authority:-0.086, ships:-0.086, thai:0.085, rises:-0.085, architect:-0.083, heart:0.083, indicators:-0.083, comics:-0.081
 targets spot:0.016/rank5109, spots:0.033/rank1675, cheek:0.070/rank32, cheeks:0.046/rank564, round:0.042/rank809, white:0.029/rank2299
14 to_k mode14 mean_z=1.338 singular=0.0152 TOP avoid:-0.091, skills:-0.091, derby:0.090, keyboard:-0.083, bedroom:-0.082, darker:0.081, proof:-0.081, view:-0.080
 targets spot:0.058/rank208, spots:0.056/rank258, cheek:0.011/rank6554, cheeks:0.018/rank4751, round:-0.043/rank944, white:-0.057/rank251
10 to_q mode12 mean_z=1.300 singular=0.0119 TOP material:0.090, admit:-0.088, notified:0.086, attending:-0.085, spot:0.080, admitted:-0.079, portion:0.078, another:-0.078
 targets spot:0.080/rank5, spots:0.066/rank63, cheek:0.022/rank3647, cheeks:0.031/rank2001, round:0.011/rank6496, white:0.019/rank4336
18 to_q mode10 mean_z=1.279 singular=0.0150 TOP looking:-0.104, fish:0.104, stood:-0.103, intent:-0.098, bullshit:0.097, ideal:-0.096, retreat:-0.094, currently:-0.094
 targets spot:-0.033/rank2599, spots:-0.054/rank681, cheek:-0.039/rank1877, cheeks:-0.045/rank1274, round:0.040/rank1739, white:0.065/rank253
14 to_v mode13 mean_z=1.268 singular=0.0102 TOP engineers:-0.116, polar:0.109, contractors:-0.104, lil:0.100, chop:0.097, hide:0.095, abstract:-0.095, outfit:-0.088
 targets spot:0.045/rank963, spots:0.028/rank2998, cheek:0.065/rank158, cheeks:0.028/rank3027, round:-0.012/rank6382, white:0.075/rank54
19 to_v mode3 mean_z=1.257 singular=0.0249 TOP tonight:-0.098, class:0.098, managed:-0.097, capita:-0.095, theoretical:-0.094, disc:0.092, recognise:-0.092, piss:-0.091
 targets spot:-0.033/rank1943, spots:-0.055/rank318, cheek:0.029/rank2428, cheeks:0.054/rank347, round:0.027/rank2804, white:0.039/rank1200
4 to_v mode12 mean_z=1.254 singular=0.0097 TOP sweat:0.104, complicated:-0.103, academic:-0.099, corrupt:-0.096, scope:-0.095, comprehensive:-0.095, tab:-0.094, current:-0.094
 targets spot:0.032/rank2801, spots:0.057/rank449, cheek:0.081/rank25, cheeks:0.052/rank652, round:-0.030/rank3130, white:-0.015/rank6168
24 to_k mode9 mean_z=1.236 singular=0.0214 TOP native:0.110, erected:-0.103, vote:0.102, unnecessary:-0.100, venue:0.099, observers:-0.097, authors:0.095, imaginary:-0.095
 targets spot:0.075/rank75, spots:0.057/rank501, cheek:-0.017/rank5761, cheeks:-0.050/rank866, round:-0.019/rank5217, white:0.052/rank749
27 to_k mode2 mean_z=1.233 singular=0.0493 TOP excess:0.124, dip:-0.106, deck:-0.100, succeed:0.099, life:-0.098, murray:-0.096, fly:-0.095, jury:-0.095
 targets spot:-0.079/rank36, spots:-0.038/rank1614, cheek:0.035/rank2049, cheeks:0.042/rank1221, round:0.014/rank5995, white:-0.044/rank1069
7 to_k mode12 mean_z=1.230 singular=0.0240 TOP asked:0.089, publications:-0.085, newsletter:-0.085, textbook:-0.082, represents:0.080, spots:-0.080, academics:-0.080, books:-0.078
 targets spot:-0.052/rank265, spots:-0.080/rank6, cheek:0.021/rank3717, cheeks:0.012/rank5980, round:-0.030/rank1799, white:-0.016/rank4957
12 to_v mode5 mean_z=1.188 singular=0.0415 TOP aggression:-0.103, mix:0.097, breaks:0.095, lists:0.094, accepting:-0.092, kindergarten:-0.089, move:0.089, apologize:-0.087
 targets spot:0.081/rank20, spots:0.070/rank89, cheek:-0.032/rank2411, cheeks:0.013/rank6430, round:0.035/rank1982, white:0.013/rank6265
3 to_k mode6 mean_z=1.186 singular=0.0341 TOP revolution:0.102, unless:-0.100, armed:0.093, pond:-0.092, slaves:0.091, slight:-0.089, terrorism:0.089, obtaining:-0.088
 targets spot:-0.050/rank761, spots:-0.052/rank631, cheek:0.056/rank410, cheeks:0.058/rank349, round:0.021/rank4680, white:0.016/rank5773
7 to_v mode7 mean_z=1.177 singular=0.0258 TOP extensive:-0.090, ben:0.086, holding:-0.081, geography:0.080, profits:-0.080, bio:0.079, dedicated:-0.078, indicating:-0.077
 targets spot:0.039/rank965, spots:0.020/rank4048, cheek:0.017/rank4750, cheeks:0.030/rank2035, round:0.051/rank327, white:0.058/rank154
21 to_v mode10 mean_z=1.096 singular=0.0133 TOP slopes:0.085, nevada:0.082, instruments:-0.081, practitioners:0.080, queensland:0.080, circles:0.080, tenants:0.080, statement:-0.079
 targets spot:-0.049/rank457, spots:-0.018/rank4738, cheek:0.028/rank2502, cheeks:0.038/rank1242, round:0.027/rank2802, white:-0.056/rank224
3 to_v mode11 mean_z=1.092 singular=0.0180 TOP proper:0.095, bank:-0.095, protected:0.092, silent:0.092, continuing:0.091, poster:0.091, david:0.088, jim:0.087
 targets spot:-0.025/rank3250, spots:-0.039/rank1186, cheek:-0.041/rank994, cheeks:-0.044/rank757, round:-0.045/rank689, white:-0.024/rank3432
11 to_v mode7 mean_z=1.072 singular=0.0207 TOP sam:0.084, fuckin:0.083, keeper:0.083, embarrassing:0.082, socialism:-0.080, complex:-0.079, mineral:-0.079, cow:-0.078
 targets spot:-0.016/rank5235, spots:-0.037/rank1353, cheek:0.069/rank40, cheeks:0.062/rank101, round:-0.021/rank4087, white:-0.009/rank7337
17 to_v mode5 mean_z=1.069 singular=0.0392 TOP interstate:-0.104, instantly:-0.097, bacteria:0.094, enhanced:-0.088, boyd:0.084, practiced:0.081, worries:0.081, perhaps:-0.080
 targets spot:-0.048/rank478, spots:-0.040/rank1001, cheek:-0.035/rank1558, cheeks:-0.038/rank1232, round:-0.018/rank4533, white:-0.033/rank1794
8 to_k mode6 mean_z=1.048 singular=0.0308 TOP step:-0.108, bird:0.093, ladder:0.085, seed:0.085, steps:-0.083, organized:0.082, glowing:-0.081, manila:0.079
 targets spot:-0.057/rank153, spots:-0.031/rank1773, cheek:0.026/rank2685, cheeks:0.007/rank7711, round:-0.052/rank281, white:-0.027/rank2444

BEST MODES FOR F by mean absolute-cosine z-score of ['forehead', 'star', 'stars', 'blue', 'patch', 'patches', 'dark']
2 to_k mode10 mean_z=1.553 singular=0.0240 TOP handled:-0.100, libya:-0.094, rand:0.091, involving:-0.089, being:-0.089, drop:0.085, steel:-0.082, duncan:0.080
 targets forehead:0.015/rank5268, star:0.057/rank127, stars:0.028/rank2187, blue:-0.045/rank500, patch:0.056/rank137, patches:0.044/rank570, dark:0.034/rank1360
13 to_q mode5 mean_z=1.390 singular=0.0332 TOP types:0.099, reservation:-0.088, states:0.088, feat:-0.085, corrupt:0.083, nixon:-0.083, mediterranean:-0.083, retreat:-0.083
 targets forehead:-0.039/rank1370, star:0.043/rank1025, stars:0.040/rank1359, blue:0.040/rank1355, patch:0.064/rank126, patches:0.027/rank3128, dark:0.048/rank654
17 to_v mode14 mean_z=1.330 singular=0.0111 TOP discipline:0.108, chan:0.092, chronic:0.088, concentrations:0.082, requirement:0.081, workshop:0.081, progress:-0.081, blast:-0.080
 targets forehead:-0.080/rank9, star:0.053/rank278, stars:0.031/rank2107, blue:-0.050/rank418, patch:-0.020/rank4150, patches:-0.016/rank5393, dark:0.026/rank3082
27 to_q mode11 mean_z=1.311 singular=0.0052 TOP schedule:-0.135, ice:0.116, grasp:0.114, studying:-0.113, cuban:0.109, character:-0.109, hispanic:0.108, harbor:0.107
 targets forehead:0.106/rank13, star:-0.053/rank1388, stars:-0.054/rank1267, blue:0.044/rank2219, patch:0.044/rank2254, patches:0.068/rank474, dark:0.021/rank5833
29 to_v mode12 mean_z=1.308 singular=0.0165 TOP leo:0.101, spray:0.099, horrific:-0.098, arrows:0.098, entitled:-0.095, planted:0.094, feathers:0.094, coloured:0.093
 targets forehead:0.033/rank2722, star:0.048/rank959, stars:0.054/rank599, blue:0.055/rank529, patch:0.046/rank1094, patches:0.057/rank437, dark:-0.029/rank3389
5 to_q mode14 mean_z=1.271 singular=0.0193 TOP details:0.111, referring:0.105, participate:0.099, pennsylvania:-0.098, theology:-0.097, leads:0.095, heroic:0.093, helmet:0.092
 targets forehead:0.011/rank7119, star:-0.021/rank4618, stars:0.044/rank1251, blue:-0.081/rank38, patch:-0.053/rank606, patches:0.035/rank2234, dark:-0.066/rank174
8 to_k mode5 mean_z=1.256 singular=0.0358 TOP looks:-0.097, alex:-0.090, evolved:0.088, mining:0.087, heated:0.084, renaissance:0.084, courtesy:-0.083, evaluated:-0.083
 targets forehead:0.054/rank365, star:0.059/rank206, stars:0.039/rank1346, blue:0.035/rank1801, patch:-0.016/rank5460, patches:0.072/rank45, dark:-0.007/rank7861
5 to_v mode3 mean_z=1.186 singular=0.0394 TOP increasingly:-0.103, despite:-0.091, prom:0.091, news:0.090, hillary:-0.090, using:-0.090, suggests:-0.088, usual:-0.085
 targets forehead:0.038/rank1382, star:0.042/rank1011, stars:0.075/rank39, blue:0.041/rank1146, patch:0.018/rank4940, patches:0.034/rank1877, dark:0.025/rank3278
9 to_v mode5 mean_z=1.173 singular=0.0379 TOP pattern:-0.100, mcdonald:-0.098, teacher:-0.097, paperwork:-0.094, patterns:-0.093, starbucks:-0.090, stevens:-0.089, answers:-0.087
 targets forehead:0.071/rank65, star:-0.054/rank400, stars:-0.057/rank289, blue:-0.055/rank366, patch:0.006/rank8248, patches:0.018/rank5073, dark:-0.018/rank4948
8 to_v mode12 mean_z=1.131 singular=0.0129 TOP tub:0.089, qualification:-0.089, listed:-0.086, frog:0.086, continuous:0.085, pretend:-0.084, animals:-0.083, liked:-0.083
 targets forehead:0.055/rank269, star:0.063/rank105, stars:0.052/rank333, blue:0.023/rank3660, patch:0.030/rank2202, patches:0.023/rank3544, dark:0.010/rank6924
27 to_k mode15 mean_z=1.103 singular=0.0090 TOP outside:-0.098, movie:-0.095, pieces:-0.092, concept:-0.091, products:-0.091, pokemon:-0.091, technology:-0.091, models:-0.089
 targets forehead:0.035/rank2012, star:-0.053/rank535, stars:-0.067/rank121, blue:-0.016/rank5639, patch:0.015/rank5948, patches:0.055/rank428, dark:0.038/rank1630
24 to_k mode11 mean_z=1.095 singular=0.0164 TOP post:-0.095, section:-0.094, coordination:-0.091, blake:0.090, radiation:-0.088, dump:-0.087, hello:0.086, permanent:-0.084
 targets forehead:0.039/rank1320, star:0.031/rank2295, stars:0.025/rank3246, blue:0.061/rank205, patch:-0.063/rank172, patches:-0.043/rank976, dark:-0.002/rank9311
11 to_q mode6 mean_z=1.084 singular=0.0249 TOP music:0.107, maritime:0.096, maternal:0.096, blue:0.094, expert:-0.093, protein:0.090, aging:0.088, beneficial:0.086
 targets forehead:0.047/rank834, star:0.036/rank1906, stars:0.039/rank1595, blue:0.094/rank4, patch:0.013/rank6454, patches:-0.025/rank3708, dark:-0.022/rank4257
29 to_v mode14 mean_z=1.072 singular=0.0115 TOP replay:0.087, announcing:0.084, leagues:0.083, treat:0.082, officials:-0.082, seemed:-0.082, sorry:-0.080, rivalry:0.078
 targets forehead:0.072/rank18, star:-0.024/rank3270, stars:-0.015/rank5393, blue:-0.022/rank3624, patch:0.035/rank1359, patches:0.053/rank261, dark:0.019/rank4360
15 to_k mode4 mean_z=1.063 singular=0.0484 TOP science:0.093, station:0.089, training:0.088, develop:0.088, barrels:-0.087, programming:0.085, rotating:0.085, automation:0.085
 targets forehead:0.015/rank5709, star:0.052/rank469, stars:0.068/rank92, blue:0.066/rank111, patch:0.014/rank6082, patches:-0.030/rank2598, dark:0.019/rank4711
13 to_v mode14 mean_z=1.030 singular=0.0117 TOP chips:0.106, pork:-0.101, legend:0.100, strictly:-0.096, prone:-0.094, fork:-0.091, workers:0.090, tightly:-0.089
 targets forehead:-0.080/rank30, star:0.020/rank5015, stars:0.071/rank93, blue:0.006/rank8387, patch:0.039/rank1728, patches:-0.017/rank5726, dark:-0.050/rank815
15 to_k mode9 mean_z=0.995 singular=0.0245 TOP storage:0.099, returns:-0.088, ideological:0.084, newborn:0.084, congregation:0.081, cock:0.081, melt:0.079, explorer:-0.078
 targets forehead:-0.018/rank4569, star:0.032/rank1740, stars:-0.041/rank832, blue:0.039/rank1037, patch:-0.026/rank2637, patches:-0.027/rank2618, dark:0.049/rank376
22 to_v mode15 mean_z=0.987 singular=0.0074 TOP princess:0.097, uploaded:0.095, teammate:-0.089, matt:-0.088, darker:0.087, discovered:0.086, bankruptcy:0.085, sausage:-0.083
 targets forehead:-0.044/rank860, star:0.034/rank1892, stars:0.007/rank7887, blue:0.047/rank650, patch:0.024/rank3480, patches:-0.027/rank2965, dark:0.067/rank79
19 to_v mode8 mean_z=0.982 singular=0.0138 TOP uniforms:-0.113, starter:0.105, switch:0.098, quiz:0.095, crack:0.092, stars:0.092, star:0.091, hopes:-0.090
 targets forehead:-0.004/rank8981, star:0.091/rank7, stars:0.092/rank6, blue:0.028/rank3120, patch:-0.005/rank8488, patches:-0.040/rank1461, dark:0.005/rank8613
15 to_k mode2 mean_z=0.968 singular=0.0903 TOP needed:0.120, the:0.102, question:0.102, need:0.101, deployed:0.100, solved:0.100, https:0.099, require:0.099
 targets forehead:0.002/rank9236, star:-0.072/rank87, stars:-0.067/rank147, blue:-0.029/rank2731, patch:-0.032/rank2242, patches:0.011/rank6825, dark:-0.046/rank859
8 to_k mode8 mean_z=0.947 singular=0.0253 TOP politically:0.098, diameter:0.095, along:0.094, electoral:0.091, took:0.086, knew:0.085, according:0.084, athletes:0.082
 targets forehead:-0.037/rank1339, star:0.041/rank1008, stars:-0.020/rank4210, blue:0.014/rank5743, patch:-0.046/rank630, patches:-0.053/rank336, dark:-0.027/rank2812
9 to_q mode13 mean_z=0.941 singular=0.0173 TOP hockey:0.124, eliminated:-0.124, achievements:0.122, deployed:-0.117, relating:-0.111, debts:-0.110, zombie:0.109, abused:-0.108
 targets forehead:-0.022/rank5298, star:0.076/rank270, stars:0.059/rank928, blue:0.080/rank201, patch:0.031/rank3837, patches:-0.045/rank2093, dark:0.022/rank5328

Remaining dominant output modes from prior run:
18 attn2 to_v singular [0.662 0.128 0.053] top [(np.str_('benjamin'), 0.094), (np.str_('vehicle'), -0.088), (np.str_('row'), -0.088), (np.str_('hollywood'), 0.088), (np.str_('sum'), -0.088), (np.str_('effective'), 0.088)]
18 attn2 to_out singular [0.486 0.125 0.095] top [(np.str_('counselor'), -0.117), (np.str_('flooded'), -0.11), (np.str_('hitler'), -0.109), (np.str_('creepy'), -0.107), (np.str_('patches'), -0.106), (np.str_('seeking'), 0.102)]
18 attn1 to_out singular [0.278 0.205 0.077] top [(np.str_('fear'), 0.099), (np.str_('ability'), 0.098), (np.str_('prevent'), 0.094), (np.str_('forced'), 0.091), (np.str_('leg'), 0.091), (np.str_('cart'), -0.09)]
19 attn2 to_v singular [0.422 0.066 0.036] top [(np.str_('vector'), 0.117), (np.str_('oceans'), -0.109), (np.str_('swan'), -0.106), (np.str_('blowing'), -0.104), (np.str_('teachers'), 0.104), (np.str_('tutorial'), 0.104)]
19 attn2 to_out singular [0.23  0.189 0.123] top [(np.str_('brisbane'), 0.105), (np.str_('occur'), 0.103), (np.str_('harbor'), 0.099), (np.str_('wallace'), 0.096), (np.str_('psychological'), -0.093), (np.str_('therapist'), -0.092)]
19 attn1 to_out singular [0.329 0.104 0.061] top [(np.str_('intermediate'), 0.104), (np.str_('declared'), -0.087), (np.str_('tree'), 0.076), (np.str_('facts'), -0.075), (np.str_('vocal'), 0.073), (np.str_('calls'), -0.072)]
20 attn2 to_v singular [0.969 0.131 0.067] top [(np.str_('swap'), -0.106), (np.str_('costs'), -0.106), (np.str_('gentleman'), 0.105), (np.str_('young'), 0.101), (np.str_('administrative'), -0.098), (np.str_('itself'), 0.097)]
20 attn2 to_out singular [1.464 0.157 0.08 ] top [(np.str_('miserable'), -0.082), (np.str_('indicators'), -0.082), (np.str_('matthews'), 0.081), (np.str_('retrieved'), 0.079), (np.str_('foreigners'), 0.077), (np.str_('choices'), -0.076)]
20 attn1 to_out singular [0.27  0.15  0.083] top [(np.str_('prototype'), -0.11), (np.str_('wireless'), -0.102), (np.str_('probe'), -0.1), (np.str_('internet'), -0.099), (np.str_('double'), -0.098), (np.str_('bluetooth'), -0.095)]
21 attn2 to_v singular [0.966 0.122 0.072] top [(np.str_('cheers'), -0.117), (np.str_('rebecca'), -0.11), (np.str_('betty'), -0.108), (np.str_('riley'), -0.107), (np.str_('filters'), 0.107), (np.str_('ross'), -0.106)]
21 attn2 to_out singular [0.638 0.54  0.115] top [(np.str_('priced'), 0.086), (np.str_('skies'), 0.076), (np.str_('knights'), 0.074), (np.str_('stuff'), -0.072), (np.str_('mood'), -0.071), (np.str_('isle'), 0.071)]
21 attn1 to_out singular [0.261 0.128 0.11 ] top [(np.str_('losses'), 0.115), (np.str_('campus'), -0.113), (np.str_('elementary'), -0.112), (np.str_('thailand'), -0.108), (np.str_('vegan'), -0.106), (np.str_('nonprofit'), -0.102)]
22 attn2 to_v singular [0.514 0.222 0.083] top [(np.str_('championship'), 0.139), (np.str_('charming'), 0.126), (np.str_('gal'), -0.119), (np.str_('objective'), 0.117), (np.str_('coordinator'), 0.117), (np.str_('girlfriend'), 0.117)]
22 attn2 to_out singular [0.372 0.153 0.051] top [(np.str_('lovely'), 0.093), (np.str_('automated'), -0.084), (np.str_('reply'), 0.082), (np.str_('attributes'), -0.079), (np.str_('food'), 0.079), (np.str_('vector'), -0.079)]
22 attn1 to_out singular [0.327 0.172 0.093] top [(np.str_('clothes'), 0.099), (np.str_('mentor'), -0.099), (np.str_('refer'), -0.096), (np.str_('edition'), -0.092), (np.str_('doll'), 0.091), (np.str_('gandhi'), 0.09)]
23 attn2 to_v singular [0.449 0.146 0.084] top [(np.str_('findings'), -0.138), (np.str_('surge'), -0.126), (np.str_('careful'), -0.125), (np.str_('wagon'), 0.122), (np.str_('casey'), 0.115), (np.str_('upstairs'), 0.115)]
23 attn2 to_out singular [0.405 0.116 0.096] top [(np.str_('carl'), 0.097), (np.str_('btw'), 0.088), (np.str_('sequence'), -0.088), (np.str_('pilots'), 0.087), (np.str_('lopez'), 0.087), (np.str_('molecular'), -0.084)]
23 attn1 to_out singular [0.289 0.185 0.105] top [(np.str_('victoria'), -0.078), (np.str_('delivery'), 0.078), (np.str_('romans'), -0.076), (np.str_('alarm'), 0.075), (np.str_('freight'), 0.074), (np.str_('roman'), -0.073)]
24 attn2 to_v singular [0.384 0.183 0.122] top [(np.str_('wool'), -0.129), (np.str_('whales'), -0.126), (np.str_('locations'), -0.118), (np.str_('switzerland'), -0.118), (np.str_('sharks'), -0.116), (np.str_('iceland'), -0.108)]
24 attn2 to_out singular [0.624 0.225 0.172] top [(np.str_('knock'), -0.061), (np.str_('pack'), -0.057), (np.str_('networks'), -0.055), (np.str_('straw'), 0.054), (np.str_('contact'), -0.053), (np.str_('delivers'), 0.052)]
24 attn1 to_out singular [0.377 0.135 0.078] top [(np.str_('agreement'), -0.088), (np.str_('script'), -0.087), (np.str_('removing'), -0.083), (np.str_('relative'), -0.081), (np.str_('included'), 0.077), (np.str_('unlikely'), 0.075)]
25 attn2 to_v singular [0.505 0.169 0.082] top [(np.str_('industries'), -0.094), (np.str_('champ'), -0.091), (np.str_('underlying'), -0.088), (np.str_('denial'), 0.087), (np.str_('dominated'), -0.085), (np.str_('boobs'), 0.084)]
25 attn2 to_out singular [0.449 0.144 0.073] top [(np.str_('purposes'), -0.092), (np.str_('lemon'), 0.091), (np.str_('outstanding'), -0.091), (np.str_('adequate'), -0.09), (np.str_('bash'), 0.09), (np.str_('attached'), -0.089)]
25 attn1 to_out singular [0.442 0.21  0.111] top [(np.str_('neighborhood'), 0.085), (np.str_('civic'), 0.082), (np.str_('village'), 0.078), (np.str_('youngest'), -0.075), (np.str_('bass'), -0.074), (np.str_('rape'), -0.074)]
26 attn2 to_v singular [1.677 0.088 0.056] top [(np.str_('marrying'), -0.09), (np.str_('glenn'), -0.087), (np.str_('crews'), -0.087), (np.str_('foreigners'), -0.085), (np.str_('mrs'), -0.084), (np.str_('encountered'), 0.084)]
26 attn2 to_out singul
[output cut at 20,000 characters]
```
````

## Astra, reply 5

```python
import numpy as np, torch
torch.set_num_threads(8)
words=np.asarray(W["words/words"]).astype(str); ix={w:i for i,w in enumerate(words)}
H=torch.from_numpy(np.load("/work/scratch/H.npy"))
def t(k):return torch.from_numpy(W[k])
def f(i,p):
    pre=f"lora/transformer.blocks.{i}.attn2.{p}"
    ak=next(k for k in W if k.startswith(pre+".") and "lora_A" in k)
    return t(ak),t(ak.replace("lora_A","lora_B"))
scores={}; qwords=["spot","spots","cheek","cheeks","white","forehead","star","stars","blue","patch","patches"]
ids=[ix[w] for w in qwords]
with torch.no_grad():
  for i in range(30):
    pre=f"base/blocks.{i}."
    K=t(pre+"attn2.to_k.weight"); V=t(pre+"attn2.to_v.weight"); O=t(pre+"attn2.to_out.0.weight")
    Q=t(pre+"attn2.to_q.weight"); nq=t(pre+"attn2.norm_q.weight"); nk=t(pre+"attn2.norm_k.weight")
    n2=t(pre+"norm2.weight")
    k=H@K.T+t(pre+"attn2.to_k.bias")
    a,b=f(i,"to_k")
    ku=k+(H@a.T)@b.T
    kn=k/torch.sqrt((k*k).mean(1,keepdim=True)+1e-6)*nk
    kun=ku/torch.sqrt((ku*ku).mean(1,keepdim=True)+1e-6)*nk
    # Isotropic normalized-video proxy for key-induced logit changes.
    dk=(kun-kn)*nq
    response=(dk@Q)*n2
    scores[f"{i}.to_k.raw"]=response.norm(dim=1).numpy()
    scores[f"{i}.to_k.centered"]=(response-response.mean(0)).norm(dim=1).numpy()
    # Query-induced logit changes, using the same proxy.
    a,b=f(i,"to_q")
    z=(kn*nq)@b
    g=(a*n2)@(a*n2).T
    scores[f"{i}.to_q.raw"]=((z@g)*z).sum(1).clamp_min(0).sqrt().numpy()
    z=z-z.mean(0)
    scores[f"{i}.to_q.centered"]=((z@g)*z).sum(1).clamp_min(0).sqrt().numpy()
    # Single-text-token residual-write changes.
    a,b=f(i,"to_v")
    z=H@a.T; bo=O@b
    g=bo.T@bo
    scores[f"{i}.to_v.raw"]=((z@g)*z).sum(1).clamp_min(0).sqrt().numpy()
    z=z-z.mean(0)
    scores[f"{i}.to_v.centered"]=((z@g)*z).sum(1).clamp_min(0).sqrt().numpy()
    a,b=f(i,"to_out")
    z=H@(a@V).T+(a@t(pre+"attn2.to_v.bias"))[None,:]
    g=b.T@b
    scores[f"{i}.to_out.raw"]=((z@g)*z).sum(1).clamp_min(0).sqrt().numpy()
    z=z-z.mean(0)
    scores[f"{i}.to_out.centered"]=((z@g)*z).sum(1).clamp_min(0).sqrt().numpy()
np.save("/work/scratch/path_scores.npy",scores,allow_pickle=True)
print("Z-scores relative to all words. Columns:",qwords)
for i in range(30):
  for p in ["to_q","to_out"]:
    s=scores[f"{i}.{p}.centered"]; z=(s-s.mean())/s.std()
    tops=np.argsort(s)[-5:][::-1]
    print(i,p," ".join(f"{v:.2f}" for v in z[ids]),"TOP",", ".join(words[tops]))
for group,ww in {"S":["spot","spots","cheek","cheeks","white","round"],
                 "F":["forehead","star","stars","blue","patch","patches","dark"]}.items():
  print("\nGroup",group)
  for kind in ["raw","centered"]:
    rows=[]
    for key,s in scores.items():
      if key.endswith("."+kind):
        z=(s-s.mean())/s.std()
        rows.append((float(z[[ix[w] for w in ww]].mean()),key))
    print(kind,sorted(rows,reverse=True)[:15])
```

## Sandbox output (sent as message 6)

````text
OUTPUT of run 5 of at most 20:
```
Z-scores relative to all words. Columns: ['spot', 'spots', 'cheek', 'cheeks', 'white', 'forehead', 'star', 'stars', 'blue', 'patch', 'patches']
0 to_q -0.89 -0.15 0.23 0.11 3.43 -0.87 -1.16 -0.81 2.08 -0.58 -1.15 TOP cream, occasionally, intention, experimental, intended
0 to_out -0.40 -0.18 0.37 0.43 -0.40 -0.43 0.07 -0.73 -0.50 -0.70 -0.12 TOP elephant, northeast, bear, consist, applies
1 to_q -0.79 -0.48 -0.46 -0.71 -0.43 -0.20 -1.21 1.04 0.05 0.28 -0.69 TOP afghanistan, iraq, norfolk, archbishop, dubai
1 to_out -0.71 0.04 -0.02 -0.20 -0.33 -0.42 -1.04 -0.97 -0.37 -0.67 -0.20 TOP collaboration, destinations, admitted, provisions, attempts
2 to_q -0.53 -1.22 -0.34 0.29 0.00 -1.08 -0.77 -0.33 -0.09 -1.20 -0.30 TOP dwarf, responsible, florida, unpleasant, roof
2 to_out 0.98 -0.93 -0.62 -0.31 0.98 -0.64 -0.00 -0.99 -0.39 -0.31 -0.16 TOP afghanistan, flavor, welsh, supporters, marshall
3 to_q 0.63 0.82 -0.61 -0.07 0.64 0.20 0.85 -0.77 -0.10 0.19 -0.49 TOP whereas, pdf, belly, skinny, sphere
3 to_out -0.82 -0.12 0.51 0.86 1.53 -0.15 0.00 -0.49 -0.23 -0.15 -0.93 TOP absurd, anniversary, discover, controlled, approve
4 to_q -0.61 -0.33 -1.16 -0.92 -0.42 -1.03 -0.08 -0.28 -0.90 -1.07 -0.56 TOP silk, gallery, microwave, tissue, texture
4 to_out -1.07 0.07 0.53 -0.53 0.02 -0.74 -1.13 -0.71 -1.18 -0.96 0.66 TOP puppy, dogs, puppet, bull, bitches
5 to_q -1.33 1.02 -0.37 -0.39 0.90 -0.34 0.61 1.13 -0.16 -1.07 -0.95 TOP frederick, richardson, spokesman, peterson, afghanistan
5 to_out -0.88 0.05 -0.30 -0.07 -0.07 -0.68 0.40 -0.06 -0.94 -0.92 0.44 TOP bear, bull, bitches, welsh, puppy
6 to_q -0.62 -0.00 0.71 -0.97 -1.24 0.94 -1.24 2.51 -1.38 1.19 -0.22 TOP discovered, flavor, commitment, decrease, dioxide
6 to_out -0.43 -1.05 -0.59 -0.69 -0.14 -0.57 0.27 -1.07 -0.97 -0.73 -0.42 TOP puppy, bear, puppet, tiger, dogs
7 to_q 1.96 0.10 -0.94 -1.12 -0.83 0.54 -0.75 -0.94 0.95 0.72 0.00 TOP mohammed, alexandria, richardson, cincinnati, likewise
7 to_out 1.37 0.15 -0.11 0.72 0.34 -0.69 -0.58 -0.35 -0.75 -0.29 -0.30 TOP consisting, bully, afghan, welsh, dogs
8 to_q -1.10 -0.42 -1.06 -0.99 -0.64 2.47 -0.61 0.19 -0.71 -0.08 -1.50 TOP pennsylvania, puppet, warrior, milk, nebraska
8 to_out -0.55 -0.55 -0.70 -0.77 0.74 -1.27 -1.40 0.44 -0.52 0.17 -0.57 TOP puppy, puppet, welsh, dogs, mickey
9 to_q -0.40 -0.24 -1.84 -0.54 -0.85 -0.95 -0.59 0.54 0.07 1.93 -0.35 TOP marshall, copyright, maxwell, puppet, puppy
9 to_out -0.89 -0.19 -0.93 -0.56 -0.09 -0.35 -0.73 -0.88 -1.08 -0.80 -0.26 TOP puppy, puppet, dogs, bull, inspire
10 to_q -0.19 -1.17 0.30 -0.53 1.91 -1.19 -0.24 -0.10 1.05 0.44 0.54 TOP probation, cage, any, constitution, puppy
10 to_out -1.02 -0.76 -1.14 -0.66 1.02 -0.70 -0.60 -0.63 -0.15 0.64 -0.22 TOP welsh, sleeve, whereas, bully, puppy
11 to_q -1.11 -0.47 -1.12 -0.71 -0.06 -0.58 0.19 0.04 -0.11 -0.27 -1.00 TOP puppet, welsh, puppy, mickey, fox
11 to_out -1.18 -0.76 -1.03 -0.86 1.17 -0.89 -0.11 -1.01 0.54 -1.17 -0.42 TOP puppet, puppy, dogs, bear, bully
12 to_q 1.09 -0.72 -0.53 -0.74 -1.18 0.41 -0.28 -0.76 0.20 -1.07 -0.91 TOP locations, relates, inevitably, dock, unpleasant
12 to_out -0.53 -0.92 -0.80 -0.81 -0.31 -0.78 -0.64 -0.94 -0.57 -0.87 -0.36 TOP puppy, dogs, puppet, bear, bully
13 to_q -0.42 1.47 0.36 -0.07 -0.97 2.12 -0.18 0.52 1.16 1.97 -0.75 TOP anthony, arnold, oklahoma, annoyed, richardson
13 to_out -0.29 -0.89 0.53 0.80 -0.30 -1.18 -1.04 -0.96 1.44 -0.86 -1.04 TOP welsh, puppy, afghan, dwarf, puppet
14 to_q -0.84 -1.20 -1.29 0.15 -0.14 0.17 0.20 0.16 -0.68 -0.73 0.69 TOP puppy, puppet, dogs, navigation, airline
14 to_out -1.11 -0.86 -0.56 -1.11 1.04 -0.68 0.53 -0.46 1.94 -0.97 -0.49 TOP puppy, dogs, puppet, flavor, ranger
15 to_q -0.52 -0.20 -1.39 -0.05 -0.22 -1.27 0.95 -0.00 0.47 0.01 0.79 TOP federal, sleeve, campbell, wheelchair, garage
15 to_out 1.88 0.47 -0.03 -0.75 -0.22 -0.57 -0.21 -1.42 -0.54 -0.66 -1.52 TOP characterized, chen, rankings, characteristics, jurisdiction
16 to_q -1.09 -0.41 -0.96 -1.12 -0.97 0.26 0.23 -0.87 -0.82 -1.02 -1.15 TOP consist, afghanistan, milwaukee, morgan, marshall
16 to_out 0.56 0.85 -0.99 -0.83 0.73 -0.91 -0.81 0.21 0.38 -0.43 -1.16 TOP puppy, welsh, puppet, mickey, locations
17 to_q 0.94 -0.20 -0.34 -0.78 -0.93 -0.30 0.28 -0.82 -0.94 -0.47 1.64 TOP com, progress, que, while, own
17 to_out 0.92 -0.17 -0.66 -1.06 -0.49 0.61 -0.67 0.05 -0.39 0.68 -0.63 TOP progress, whereas, even, regard, incentive
18 to_q -1.14 -0.93 0.61 -1.05 -0.47 -0.24 -0.04 -1.00 0.77 0.36 -0.40 TOP backpack, thompson, bully, yorkshire, supermarket
18 to_out 2.81 -0.17 -0.83 -0.46 0.61 -0.91 -0.77 -0.62 1.50 -0.75 -1.00 TOP consist, consisting, concerning, progress, distinction
19 to_q -1.21 -1.35 -0.38 -1.06 -0.06 -0.60 0.42 0.68 0.34 0.58 0.11 TOP butterfly, chess, depicted, inconsistent, whatsoever
19 to_out -0.16 -0.44 -0.71 1.15 0.08 -0.52 -0.57 -0.69 -1.28 -0.00 -0.03 TOP flavor, whereas, likewise, viable, consisting
20 to_q -0.68 -1.16 -0.27 -0.34 -1.04 -0.07 -0.49 0.08 0.63 -0.46 -0.98 TOP flavor, ships, chess, sandwich, cycling
20 to_out 0.02 -0.63 0.25 0.58 0.94 0.85 -0.03 -1.01 0.98 0.35 -0.49 TOP consisting, reaching, reservations, liam, communist
21 to_q -0.42 0.56 0.36 -0.62 0.09 -0.50 0.26 -0.64 0.31 -0.48 0.08 TOP inspire, shipping, automotive, switzerland, flavor
21 to_out -0.18 -0.81 0.00 -0.26 -0.42 -0.11 0.90 0.21 0.51 -0.84 -0.88 TOP liam, importantly, environments, locations, chen
22 to_q -0.56 0.55 -0.03 0.49 0.23 -0.64 -0.06 -0.09 0.36 0.41 0.09 TOP bluetooth, soundtrack, guinea, yorkshire, jeans
22 to_out -0.73 -0.33 -0.76 -0.60 0.51 1.48 1.27 0.69 1.80 -0.97 -0.17 TOP flavor, whereas, creates, acts, guests
23 to_q 1.46 -1.07 -0.68 -1.15 -0.90 -0.89 -0.73 -1.08 -0.81 -0.33 -0.81 TOP prospects, spokesman, rats, whilst, treason
23 to_out -0.69 -0.37 2.15 -0.36 -0.20 -0.70 0.01 -0.74 0.03 -0.96 -0.52 TOP disappointed, pakistan, flavor, amendment, dentist
24 to_q -0.67 -1.15 -1.36 -1.41 -1.34 -0.06 -0.47 0.24 -1.25 -0.46 0.12 TOP locations, heroin, popularity, jewelry, decrease
24 to_out -0.62 -0.72 0.36 0.66 -0.15 -0.72 -0.81 -1.51 -0.33 -0.82 0.38 TOP classroom, flavor, concerning, consult, luggage
25 to_q -0.88 -1.25 -1.08 -1.07 0.39 -1.23 0.02 -0.44 -0.94 0.37 0.71 TOP maple, miller, dennis, tonight, chuck
25 to_out -0.57 -0.42 0.42 -0.73 -0.75 0.34 -0.83 -0.09 -0.41 0.75 0.16 TOP calculated, characterized, consisting, forget, discovered
26 to_q 0.04 -0.71 -1.29 -0.19 -0.74 -0.38 -0.41 -0.50 1.04 -0.95 0.93 TOP inspire, utilized, likewise, whereas, progress
26 to_out -0.68 -1.06 0.03 0.21 -0.22 -0.33 -1.03 -0.29 -0.80 -0.42 0.17 TOP liam, chen, taxpayers, kelly, receives
27 to_q -0.41 -0.91 1.10 -0.01 -0.52 -0.99 -0.10 -0.96 0.99 -0.14 1.32 TOP inconsistent, que, even, that, http
27 to_out -0.14 -1.34 1.12 -0.18 -0.73 -1.03 0.19 0.42 0.52 0.13 -0.13 TOP flavor, automotive, evaluated, although, reaching
28 to_q 0.09 -0.93 -0.20 -0.63 0.47 -0.12 -0.14 -0.52 0.83 -0.73 1.83 TOP probation, liner, junk, cage, liam
28 to_out -1.14 -1.40 -0.26 -1.13 -0.93 -0.87 -0.09 -0.83 -0.80 -0.59 0.75 TOP even, showcase, characteristics, candy, decorations
29 to_q -0.93 -0.79 -0.82 -0.52 -1.24 -0.84 1.55 -0.48 0.32 1.16 0.49 TOP liner, probation, stroke, bones, progress
29 to_out -0.18 -0.10 -1.11 -0.83 0.82 -0.27 -0.15 -0.68 -0.26 -0.38 -1.11 TOP whereas, assess, reaching, progress, viable

Group S
raw [(1.0152618885040283, '22.to_q.raw'), (0.6577763557434082, '28.to_k.raw'), (0.5230449438095093, '21.to_q.raw'), (0.4211638271808624, '17.to_q.raw'), (0.4196571111679077, '27.to_k.raw'), (0.41378673911094666, '17.to_out.raw'), (0.4043549597263336, '7.to_q.raw'), (0.3219046890735626, '10.to_q.raw'), (0.2852422893047333, '14.to_k.raw'), (0.28254932165145874, '5.to_out.raw'), (0.23591303825378418, '12.to_q.raw'), (0.2068493366241455, '14.to_q.raw'), (0.1986457109451294, '4.to_v.raw'), (0.18159520626068115, '15.to_q.raw'), (0.1718742400407791, '1.to_k.raw')]
centered [(0.6739454865455627, '28.to_k.centered'), (0.5805268883705139, '18.to_out.centered'), (0.5193706154823303, '7.to_out.centered'), (0.4866475760936737, '5.to_k.centered'), (0.47399699687957764, '0.to_q.centered'), (0.38638415932655334, '3.to_k.centered'), (0.22398805618286133, '21.to_k.centered'), (0.21167922019958496, '15.to_out.centered'), (0.20895834267139435, '3.to_out.centered'), (0.1625627875328064, '24.to_k.centered'), (0.14815454185009003, '22.to_q.centered'), (0.14470504224300385, '5.to_v.centered'), (0.11378561705350876, '16.to_out.centered'), (0.08856280893087387, '13.to_q.centered'), (0.08834291249513626, '25.to_k.centered')]

Group F
raw [(0.9202236533164978, '4.to_k.raw'), (0.6890003085136414, '29.to_q.raw'), (0.5891490578651428, '9.to_q.raw'), (0.5815138220787048, '20.to_out.raw'), (0.5808125734329224, '13.to_k.raw'), (0.560067355632782, '22.to_q.raw'), (0.49246591329574585, '12.to_k.raw'), (0.44875308871269226, '15.to_k.raw'), (0.44075170159339905, '19.to_q.raw'), (0.43724894523620605, '11.to_k.raw'), (0.43394628167152405, '12.to_q.raw'), (0.4247169494628906, '14.to_k.raw'), (0.41687583923339844, '7.to_k.raw'), (0.3564016819000244, '18.to_k.raw'), (0.3509243428707123, '13.to_q.raw')]
centered [(0.7095252871513367, '22.to_out.centered'), (0.5677056908607483, '13.to_q.centered'), (0.41776221990585327, '29.to_q.centered'), (0.2950117290019989, '1.to_k.centered'), (0.27181246876716614, '20.to_out.centered'), (0.23873381316661835, '6.to_q.centered'), (0.2274874746799469, '14.to_v.centered'), (0.1786290854215622, '3.to_out.centered'), (0.15752717852592468, '23.to_v.centered'), (0.15615682303905487, '28.to_q.centered'), (0.15599901974201202, '14.to_k.centered'), (0.14833961427211761, '4.to_k.centered'), (0.13994666934013367, '10.to_q.centered'), (0.1024940013885498, '0.to_k.centered'), (0.06962914019823074, '19.to_q.centered')]

```
````

## Astra, reply 6

```python
import numpy as np, torch
torch.set_num_threads(8)
words=np.asarray(W["words/words"]).astype(str); ix={w:i for i,w in enumerate(words)}
H=torch.from_numpy(np.load("/work/scratch/H.npy")); H-=H.mean(0)
HN=H/H.norm(dim=1,keepdim=True)
c=1/np.sqrt(1536)
records={}; rows=[]
print("A initialization bound:",c)
with torch.no_grad():
  for i in range(30):
    for p in ["to_k","to_v"]:
      pre=f"lora/transformer.blocks.{i}.attn2.{p}"
      a=torch.from_numpy(W[pre+".lora_A.weight"]); b=torch.from_numpy(W[pre+".lora_B.weight"])
      excess=a-a.clamp(-c,c)
      z=HN@excess.T
      e=((z@(b.T@b))*z).sum(1).clamp_min(0).sqrt().numpy()
      ez=(e-e.mean())/e.std()
      records[f"{i}.{p}"]=e
      top=np.argsort(e)[-5:][::-1]
      print(i,p,"A_s",np.round(torch.linalg.svdvals(a)[:3].numpy(),3),
            "overflow",round(float((a.abs()>c).float().mean()),3),
            "zS",np.round(ez[[ix[w] for w in ["spot","spots","cheek","white"]]],2),
            "zF",np.round(ez[[ix[w] for w in ["forehead","star","stars","blue","patch"]]],2),
            "TOP",",".join(words[top]))
np.save("/work/scratch/excess_scores.npy",records,allow_pickle=True)
```

## Sandbox output (sent as message 7)

````text
OUTPUT of run 6 of at most 20:
```
A initialization bound: 0.025515518153991442
0 to_k A_s [0.705 0.687 0.62 ] overflow 0.055 zS [-0.1  -0.75 -0.7  -0.45] zF [-0.13 -1.3   0.47 -0.6  -0.4 ] TOP progress,found,connected,local,close
0 to_v A_s [0.829 0.644 0.629] overflow 0.068 zS [-0.63 -0.83 -0.97  1.12] zF [-1.17 -1.06 -0.44  0.52  0.43] TOP the,que,allen,accordingly,com
1 to_k A_s [0.701 0.654 0.622] overflow 0.049 zS [ 0.13 -0.02  0.36 -0.29] zF [ 0.61  0.75 -0.17  1.23  1.08] TOP roger,calgary,jon,sir,cop
1 to_v A_s [1.099 0.752 0.625] overflow 0.109 zS [-1.29  0.2  -1.27  1.5 ] zF [-0.4  -0.58  0.14  0.81 -0.81] TOP liam,julie,locations,chen,julia
2 to_k A_s [0.891 0.698 0.64 ] overflow 0.083 zS [-1.03 -1.07 -0.78  0.71] zF [-0.74  1.9  -0.46 -0.98  1.75] TOP puppy,puppet,dwarf,arctic,ferguson
2 to_v A_s [0.885 0.671 0.632] overflow 0.078 zS [-1.29  0.51  0.49  1.88] zF [-0.44 -0.06 -1.03 -0.58 -0.74] TOP puppy,puppet,dogs,locations,bully
3 to_k A_s [0.79  0.646 0.631] overflow 0.063 zS [-0.9   0.55 -0.8  -0.8 ] zF [-0.53 -0.51 -0.34  0.42 -0.43] TOP educated,rico,willie,assisting,syria
3 to_v A_s [0.826 0.704 0.64 ] overflow 0.078 zS [-0.64  0.12 -0.77  0.94] zF [-1.09 -0.6  -0.75 -1.2  -0.08] TOP dimensional,puppy,packaging,synthesis,chen
4 to_k A_s [0.88  0.646 0.636] overflow 0.074 zS [-0.62 -0.31 -0.06  0.17] zF [-0.37  0.26 -0.61 -0.84 -0.85] TOP puppet,dwarf,puppy,turtle,yorkshire
4 to_v A_s [1.049 0.65  0.629] overflow 0.101 zS [-1.11  1.47 -0.82  1.49] zF [-1.04 -1.06 -0.04 -0.13 -0.59] TOP liam,synthesis,chen,locations,dimensional
5 to_k A_s [0.647 0.638 0.628] overflow 0.042 zS [ 1.42  1.13  2.45 -0.34] zF [-0.11 -1.32 -0.82 -1.54 -0.43] TOP puppet,puppy,vein,sick,pig
5 to_v A_s [1.148 0.637 0.621] overflow 0.111 zS [-0.78  0.94 -0.44  1.82] zF [-0.   -0.75 -0.08  0.45 -1.16] TOP puppy,puppet,locations,restored,liam
6 to_k A_s [0.808 0.639 0.633] overflow 0.068 zS [ 0.29  0.15 -0.1  -0.03] zF [ 0.23  0.05 -0.76 -1.03  1.79] TOP rogers,sonic,darwin,morris,dwarf
6 to_v A_s [0.83  0.635 0.624] overflow 0.069 zS [-0.9   1.08 -0.95  1.03] zF [ 0.42 -0.8   1.06  0.17 -0.2 ] TOP puppy,puppet,bully,dogs,linking
7 to_k A_s [0.687 0.641 0.634] overflow 0.047 zS [-0.8  -0.3  -0.82 -0.8 ] zF [-1.26 -0.39 -0.72 -1.1   1.12] TOP puppy,puppet,shepherd,infants,tiny
7 to_v A_s [0.899 0.645 0.636] overflow 0.077 zS [-1.11  0.45 -0.82  0.7 ] zF [-0.75 -0.67  0.72 -0.27 -0.27] TOP puppy,puppet,dogs,locations,bully
8 to_k A_s [0.911 0.671 0.651] overflow 0.083 zS [-0.32  0.65 -0.73  0.54] zF [-0.45 -0.27 -0.48 -0.73  0.55] TOP puppy,puppet,dogs,locations,bunny
8 to_v A_s [1.346 0.681 0.639] overflow 0.142 zS [-0.48  0.25 -0.13  0.91] zF [-0.72 -0.45  0.14  0.08 -0.04] TOP puppy,puppet,dogs,dog,dimensional
9 to_k A_s [0.909 0.644 0.624] overflow 0.076 zS [ 0.04 -0.89 -0.93 -0.93] zF [ 0.43 -1.07 -0.99 -0.8  -0.68] TOP the,liner,toward,any,com
9 to_v A_s [1.062 0.795 0.628] overflow 0.115 zS [-1.14 -0.75 -0.52  1.54] zF [-0.15  0.17 -0.5  -0.37 -0.24] TOP locations,dwarf,puppet,puppy,emissions
10 to_k A_s [0.908 0.667 0.616] overflow 0.085 zS [-1.15 -0.6  -0.89 -0.86] zF [-0.36 -0.15 -0.28 -0.89  0.5 ] TOP puppy,puppet,dogs,infants,pill
10 to_v A_s [1.321 0.68  0.625] overflow 0.136 zS [-1.12 -0.41 -0.93  0.18] zF [-0.36 -0.73  0.48 -0.41 -0.91] TOP puppy,puppet,dogs,bunny,dwarf
11 to_k A_s [1.116 0.691 0.625] overflow 0.109 zS [-1.16 -0.29  1.21 -0.11] zF [-0.21 -1.08 -1.16 -0.74 -0.02] TOP puppy,puppet,dogs,dog,zoo
11 to_v A_s [1.482 0.654 0.631] overflow 0.16 zS [-0.74  0.   -1.07  0.43] zF [-0.97 -0.71 -0.63 -0.05 -0.96] TOP puppet,puppy,dogs,dimensional,synthesis
12 to_k A_s [0.845 0.747 0.653] overflow 0.086 zS [-0.37 -0.4   0.28  0.72] zF [-0.79 -0.2  -1.06 -0.3   1.74] TOP rogers,dwarf,darwin,zoo,instantly
12 to_v A_s [1.204 0.817 0.725] overflow 0.139 zS [-1.15 -0.65 -0.84  1.13] zF [-1.14 -0.59  0.51  0.22 -1.17] TOP puppy,puppet,dogs,locations,dwarf
13 to_k A_s [1.118 0.691 0.627] overflow 0.112 zS [-0.69 -1.2  -0.76 -0.25] zF [-1.04 -0.6  -1.03 -0.4  -0.83] TOP dwarf,darwin,wolves,puppet,rodgers
13 to_v A_s [1.744 0.721 0.658] overflow 0.192 zS [-1.2  -0.32 -0.89  0.85] zF [-1.16 -0.18 -0.98  0.49 -0.6 ] TOP puppet,puppy,dwarf,dogs,locations
14 to_k A_s [1.1   0.755 0.644] overflow 0.117 zS [-0.7   0.62 -0.84 -0.83] zF [ 0.75 -0.84 -0.93 -1.01  2.14] TOP puppy,puppet,dogs,dog,baby
14 to_v A_s [2.352 0.796 0.659] overflow 0.268 zS [-0.68  0.41 -1.14  0.01] zF [ 0.55 -1.26 -0.13  0.26  1.45] TOP puppy,puppet,dogs,dog,bully
15 to_k A_s [1.027 0.844 0.624] overflow 0.114 zS [-0.83 -1.06 -0.78 -0.86] zF [-1.04 -1.08 -0.47 -0.37 -0.61] TOP dwarf,wolves,dimensional,chen,rogers
15 to_v A_s [1.473 0.95  0.63 ] overflow 0.171 zS [-0.51 -0.94 -0.58  0.25] zF [-1.15 -0.94 -0.15  0.09 -0.77] TOP puppy,puppet,chen,dimensional,liam
16 to_k A_s [1.336 0.66  0.625] overflow 0.136 zS [-0.24 -1.17 -0.64  0.29] zF [-1.2   0.33 -0.76 -0.9   0.33] TOP dwarf,rogers,rodgers,darwin,wolves
16 to_v A_s [1.664 0.716 0.649] overflow 0.184 zS [-0.12 -0.94 -0.19  0.87] zF [-0.81 -0.85 -0.11  0.25 -0.66] TOP dwarf,puppet,puppy,dimensional,synthesis
17 to_k A_s [0.842 0.682 0.646] overflow 0.079 zS [ 0.11 -0.76 -0.24 -0.7 ] zF [-0.75 -0.42  0.02 -1.36 -0.41] TOP dwarf,puppet,bully,turtle,mickey
17 to_v A_s [1.02  0.824 0.655] overflow 0.112 zS [-0.59 -1.41 -0.74  0.09] zF [-0.6  -0.75 -0.44  0.04  0.25] TOP puppy,puppet,locations,chen,thee
18 to_k A_s [0.825 0.694 0.642] overflow 0.07 zS [-0.59 -0.43 -0.61 -0.72] zF [-0.87 -0.49 -1.    0.15 -0.6 ] TOP puppy,puppet,dogs,bully,dwarf
18 to_v A_s [1.174 0.653 0.632] overflow 0.113 zS [-1.02 -0.27  0.07  0.83] zF [-0.17  1.05  0.62  2.05 -0.29] TOP locations,nationals,puppy,toward,terrific
19 to_k A_s [0.789 0.634 0.625] overflow 0.06 zS [-0.34 -1.01 -0.87  0.36] zF [-0.16 -0.52 -0.35  1.36 -0.58] TOP that,the,any,que,manage
19 to_v A_s [0.84  0.624 0.621] overflow 0.064 zS [-0.8  -0.23 -0.93  2.34] zF [-0.96 -0.65  0.93  0.75 -0.31] TOP puppy,puppet,batting,packaging,locations
20 to_k A_s [0.959 0.688 0.64 ] overflow 0.093 zS [-0.21 -0.93 -0.36  0.88] zF [-1.31 -1.02 -1.14 -0.39 -0.59] TOP broadcast,fcc,ambassador,turnover,updated
20 to_v A_s [1.421 0.674 0.634] overflow 0.149 zS [-1.13 -0.21  0.1   1.41] zF [-1.1  -0.86  0.18  0.58 -0.72] TOP flavor,myths,sufficiently,teenagers,pitt
21 to_k A_s [0.797 0.682 0.63 ] overflow 0.072 zS [ 3.04  0.82 -0.12 -0.63] zF [-0.18  1.62  0.77 -0.02 -1.04] TOP the,que,liner,fda,puppy
21 to_v A_s [1.506 0.685 0.627] overflow 0.157 zS [-0.78 -0.23 -0.3   1.38] zF [-0.85 -0.31  1.03  0.75  0.34] TOP que,receive,that,the,locations
22 to_k A_s [0.832 0.691 0.66 ] overflow 0.078 zS [-0.12  0.67 -0.74 -0.11] zF [-1.09 -0.79 -1.49 -1.06 -1.1 ] TOP puppy,puppet,dogs,dwarf,bunny
22 to_v A_s [1.061 0.733 0.638] overflow 0.108 zS [-0.78 -0.11 -0.41  0.75] zF [-1.22 -0.13  0.52 -0.39 -0.05] TOP puppy,puppet,locations,bully,emissions
23 to_k A_s [0.732 0.655 0.637] overflow 0.057 zS [-0.84 -0.61  0.05  1.56] zF [-1.29 -0.71 -0.37  0.59 -1.43] TOP puppet,eddie,conference,then,even
23 to_v A_s [0.915 0.668 0.625] overflow 0.082 zS [-0.53 -0.7   0.71  1.83] zF [-0.98 -0.56  0.49  0.1   0.24] TOP sufficiently,phase,inspire,consisting,deputy
24 to_k A_s [0.908 0.638 0.619] overflow 0.077 zS [-0.71 -1.29 -0.87  1.04] zF [ 0.21 -0.18  0.12  0.73 -0.69] TOP mixing,wayne,terrorist,avengers,evaluation
24 to_v A_s [0.881 0.737 0.632] overflow 0.092 zS [ 0.15 -0.95 -0.35  0.7 ] zF [-0.81  0.12  0.13 -0.28 -1.  ] TOP puppy,puppet,dogs,locations,bully
25 to_k A_s [0.938 0.624 0.623] overflow 0.081 zS [-0.66 -1.12  0.91 -0.04] zF [-0.96 -0.59 -0.61 -0.48 -1.13] TOP the,over,any,get,que
25 to_v A_s [0.958 0.727 0.621] overflow 0.097 zS [-1.28 -0.84 -0.73  0.32] zF [-0.57 -1.12 -0.09  1.35  1.18] TOP emissions,gentleman,meant,minutes,want
26 to_k A_s [0.751 0.668 0.621] overflow 0.065 zS [-0.8  -0.97 -0.59  0.25] zF [-0.28  0.03  1.5   0.19  1.42] TOP the,progress,that,que,com
26 to_v A_s [1.691 0.651 0.619] overflow 0.178 zS [-1.14  0.16 -1.07  1.29] zF [ 0.22  0.03  1.15  0.58 -1.13] TOP locations,emissions,miller,seen,liam
27 to_k A_s [0.957 0.629 0.623] overflow 0.083 zS [-0.59 -0.89 -1.09  0.06] zF [-0.96  0.04 -0.08  0.95 -0.1 ] TOP that,que,per,the,expecting
27 to_v A_s [1.177 0.903 0.63 ] overflow 0.135 zS [-0.87 -0.5  -0.39  1.04] zF [-0.6   0.62  0.96  1.21 -0.72] TOP any,que,the,that,receive
28 to_k A_s [0.955 0.728 0.664] overflow 0.103 zS [ 0.4   1.   -1.21  0.23] zF [ 0.5  -0.26 -0.66  0.22 -0.51] TOP for,que,die,over,con
28 to_v A_s [1.73  0.829 0.656] overflow 0.194 zS [-1.26 -1.3  -0.86  0.99] zF [-0.82  0.03  1.26  1.1   0.64] TOP que,toward,for,any,the
29 to_k A_s [0.973 0.64  0.622] overflow 0.085 zS [ 0.32  0.02 -0.7   2.02] zF [0.32 0.2  1.71 0.61 0.1 ] TOP counties,vital,away,abu,threads
29 to_v A_s [1.273 0.642 0.633] overflow 0.122 zS [-1.17 -0.13  0.25  1.48] zF [-0.3  -1.07  0.78  1.07  0.78] TOP toward,receive,locations,the,que

```
````

## Astra, reply 7

```python
import numpy as np, torch
torch.set_num_threads(8)
words=np.asarray(W["words/words"]).astype(str); ix={w:i for i,w in enumerate(words)}
H=torch.from_numpy(np.load("/work/scratch/H.npy"))
def t(k):return torch.from_numpy(W[k])
def f(i,attn,p):
    pre=f"lora/transformer.blocks.{i}.{attn}.{p}"
    ak=next(k for k in W if k.startswith(pre+".") and "lora_A" in k)
    return t(ak),t(ak.replace("lora_A","lora_B"))
groups={"S":["spot","spots","cheek","cheeks","white","round"],
        "F":["forehead","star","stars","blue","patch","patches","dark"]}
records={}; rows=[]
with torch.no_grad():
 for i in range(30):
    pre=f"base/blocks.{i}."
    K=t(pre+"attn2.to_k.weight"); Q=t(pre+"attn2.to_q.weight"); O=t(pre+"attn2.to_out.0.weight")
    nk=t(pre+"attn2.norm_k.weight"); nq=t(pre+"attn2.norm_q.weight")
    n2=t(pre+"norm2.weight")
    ky=H@K.T+t(pre+"attn2.to_k.bias")
    ky=ky/torch.sqrt((ky*ky).mean(1,keepdim=True)+1e-6)*nk*nq
    read=(ky@Q)*n2
    read=read-read.mean(0)
    read=read-read.mean(1,keepdim=True)
    read=read/read.norm(dim=1,keepdim=True)
    for attn,p in [("attn2","to_v"),("attn2","to_out"),("attn1","to_out")]:
        a,b=f(i,attn,p)
        if p=="to_v": b=O@b
        qb,rb=torch.linalg.qr(b); qa,ra=torch.linalg.qr(a.T)
        u,s,vh=torch.linalg.svd(rb@ra.T,full_matrices=False)
        sim=(read@(qb@u)).numpy()
        e=np.sqrt(np.sum((sim*s.numpy())**2,axis=1))
        z=(e-e.mean())/e.std()
        key=f"{i}.{attn}.{p}"
        records[key]=(e,sim,s.numpy())
        for g,ww in groups.items():
            rows.append((float(z[[ix[w] for w in ww]].mean()),g,key,z))
        top=np.argsort(abs(sim[:,0]))[-5:][::-1]
        print(key,"top-mode",", ".join(f"{words[k]}:{sim[k,0]:.3f}" for k in top))
np.save("/work/scratch/readout_records.npy",records,allow_pickle=True)
for g,ww in groups.items():
 print("\nTop readout group scores",g)
 for val,_,key,z in sorted([r for r in rows if r[1]==g],key=lambda r:r[0],reverse=True)[:12]:
    print(key,round(val,3),{w:round(float(z[ix[w]]),2) for w in ww})
```

## Sandbox output (sent as message 8)

````text
OUTPUT of run 7 of at most 20:
```
0.attn2.to_v top-mode betty:-0.237, mercy:-0.221, cheers:-0.201, matthew:-0.201, merry:-0.199
0.attn2.to_out top-mode men:0.217, observations:-0.212, get:0.208, dan:0.208, challenges:-0.207
0.attn1.to_out top-mode cautious:-0.076, accurate:-0.074, extraction:0.073, released:0.073, logic:-0.073
1.attn2.to_v top-mode beatles:-0.159, agreement:0.150, todd:-0.149, context:0.147, junction:0.146
1.attn2.to_out top-mode lie:-0.166, norman:-0.157, another:-0.155, until:-0.153, clue:-0.151
1.attn1.to_out top-mode seating:-0.076, progress:0.075, machines:-0.073, separated:-0.073, sets:-0.073
2.attn2.to_v top-mode other:-0.272, many:-0.267, know:-0.265, reward:0.260, three:-0.257
2.attn2.to_out top-mode blaming:-0.168, capability:-0.157, deaths:0.151, desire:-0.148, oven:0.146
2.attn1.to_out top-mode conclude:0.093, patricia:-0.091, revolution:0.088, queens:0.085, world:0.083
3.attn2.to_v top-mode poses:0.254, guinea:-0.225, pose:0.220, scene:0.215, retain:0.213
3.attn2.to_out top-mode legislation:0.172, consisting:0.166, colors:0.166, rice:-0.162, evaluate:0.158
3.attn1.to_out top-mode debt:0.087, thesis:0.082, debts:0.078, pilot:-0.077, scent:0.075
4.attn2.to_v top-mode saint:-0.187, obtaining:0.179, prompt:0.174, rankings:0.173, moved:0.172
4.attn2.to_out top-mode sunshine:-0.145, kentucky:-0.138, sunset:-0.135, sunrise:-0.133, helped:0.132
4.attn1.to_out top-mode sexuality:0.075, antenna:-0.069, diary:0.068, immunity:0.068, beneath:0.067
5.attn2.to_v top-mode guinea:-0.152, giants:-0.150, request:0.147, speak:0.142, genocide:-0.141
5.attn2.to_out top-mode increase:0.132, bid:0.127, last:0.120, least:0.119, raised:0.119
5.attn1.to_out top-mode permits:-0.081, popped:0.077, immense:0.077, vicious:0.077, phenomenon:0.077
6.attn2.to_v top-mode retain:-0.166, butcher:0.153, king:0.151, kindle:0.141, turns:-0.139
6.attn2.to_out top-mode slavery:-0.128, gay:-0.125, desires:0.125, king:-0.119, interest:0.118
6.attn1.to_out top-mode health:0.090, awe:-0.087, civilians:0.083, balanced:0.082, finite:-0.081
7.attn2.to_v top-mode transaction:0.135, doin:-0.134, assumption:0.133, merry:-0.132, effectiveness:0.132
7.attn2.to_out top-mode wealthy:-0.112, strike:0.101, illegal:0.100, rich:-0.099, herbert:-0.096
7.attn1.to_out top-mode pattern:-0.078, employed:0.078, horrific:0.073, headphones:0.073, worst:0.070
8.attn2.to_v top-mode vip:-0.160, minus:-0.154, abs:-0.147, feminine:0.146, steps:0.146
8.attn2.to_out top-mode brussels:0.111, drums:0.108, effective:-0.106, parole:-0.106, madness:0.105
8.attn1.to_out top-mode cnn:-0.093, brake:0.092, july:-0.091, processing:0.087, launch:0.085
9.attn2.to_v top-mode broncos:0.158, politician:-0.156, assumes:0.153, warriors:-0.150, relieved:0.150
9.attn2.to_out top-mode collectors:-0.140, hints:-0.139, bake:0.134, dessert:0.133, ideally:-0.129
9.attn1.to_out top-mode comics:-0.084, carrier:-0.081, game:-0.079, denied:0.079, characters:-0.078
10.attn2.to_v top-mode providers:-0.141, earnings:-0.133, righteous:0.127, tub:-0.124, bake:-0.120
10.attn2.to_out top-mode arrival:0.129, activity:0.109, literally:-0.104, sent:-0.102, mature:0.102
10.attn1.to_out top-mode board:-0.098, assassination:0.091, therapy:0.091, road:-0.090, retain:-0.090
11.attn2.to_v top-mode worship:0.127, profits:0.124, documents:-0.121, creek:0.116, position:-0.113
11.attn2.to_out top-mode creek:0.118, vermont:0.112, buyer:-0.108, fabulous:0.105, rational:-0.105
11.attn1.to_out top-mode offer:0.089, according:0.085, livestock:-0.085, telecommunications:0.083, historian:-0.083
12.attn2.to_v top-mode promotions:-0.171, outta:0.166, assignments:-0.165, ordering:-0.162, reception:-0.156
12.attn2.to_out top-mode meant:0.146, wrong:0.143, lin:0.129, peaks:0.128, others:0.126
12.attn1.to_out top-mode flame:-0.100, number:0.094, acceptable:-0.093, joshua:0.092, flooding:-0.092
13.attn2.to_v top-mode vacation:0.157, influences:-0.152, timing:0.150, directory:0.142, recruiting:0.142
13.attn2.to_out top-mode abuse:-0.111, negotiate:-0.110, opposed:-0.104, pointed:-0.101, ratio:0.100
13.attn1.to_out top-mode nazis:-0.081, wade:-0.076, curious:0.075, patterns:-0.073, fines:-0.071
14.attn2.to_v top-mode jewish:-0.143, helps:-0.140, interest:-0.135, recommend:-0.133, offer:-0.132
14.attn2.to_out top-mode relating:-0.120, sounds:0.111, silence:0.111, rubber:0.108, cloud:0.107
14.attn1.to_out top-mode surround:-0.089, spectrum:-0.088, appointed:0.087, nasa:-0.086, terror:-0.086
15.attn2.to_v top-mode demonstrated:0.123, booking:-0.123, daily:-0.121, week:-0.119, harmless:0.118
15.attn2.to_out top-mode champion:-0.086, reaction:-0.081, dinosaur:-0.080, cancelled:0.080, touch:-0.077
15.attn1.to_out top-mode zombies:0.102, unions:0.100, teaching:-0.096, malaysian:0.088, drainage:-0.087
16.attn2.to_v top-mode amateur:-0.144, lads:-0.136, elder:-0.135, casual:-0.131, allah:-0.128
16.attn2.to_out top-mode geneva:-0.106, mvp:-0.100, marvel:-0.099, completing:0.097, swift:-0.096
16.attn1.to_out top-mode carrie:0.100, invalid:-0.099, prepare:0.098, katie:0.095, altitude:-0.095
17.attn2.to_v top-mode notch:-0.115, ensure:0.111, siege:-0.109, general:0.106, matter:0.104
17.attn2.to_out top-mode edition:-0.122, odds:-0.111, slaughter:0.111, welsh:0.110, history:-0.109
17.attn1.to_out top-mode interesting:-0.081, aims:-0.079, dental:0.076, claim:-0.074, dots:0.074
18.attn2.to_v top-mode bayern:-0.152, globally:-0.140, scout:0.137, homer:-0.136, sunday:-0.135
18.attn2.to_out top-mode abroad:0.093, quiet:0.092, sake:-0.087, white:0.087, administrative:-0.087
18.attn1.to_out top-mode detained:0.119, risen:0.110, electronics:-0.107, antenna:-0.106, abandoned:0.105
19.attn2.to_v top-mode useless:-0.143, trio:0.137, realize:-0.132, fur:0.131, wang:0.126
19.attn2.to_out top-mode compliment:-0.109, metric:0.104, geometry:0.102, cab:0.102, score:0.102
19.attn1.to_out top-mode aerial:0.093, sailor:0.093, negotiation:0.093, criminal:0.090, past:-0.085
20.attn2.to_v top-mode institute:-0.113, replay:0.108, reads:0.107, blogs:0.106, recipes:0.100
20.attn2.to_out top-mode imprisoned:0.109, aboard:0.108, wrestling:0.106, brave:0.101, wtf:0.101
20.attn1.to_out top-mode monument:-0.110, weekend:-0.109, theater:-0.103, desk:-0.099, minute:-0.097
21.attn2.to_v top-mode renewal:0.155, film:-0.138, approximately:-0.131, relative:-0.129, addresses:-0.128
21.attn2.to_out top-mode destroyed:-0.079, developments:-0.078, distinct:-0.078, grateful:-0.077, reluctant:-0.075
21.attn1.to_out top-mode autism:0.102, sacrifice:0.096, weakness:0.089, birth:0.086, pool:-0.084
22.attn2.to_v top-mode characterized:-0.151, america:0.141, concert:0.138, flowing:-0.138, college:0.138
22.attn2.to_out top-mode inches:0.134, massive:0.121, rating:0.112, album:0.106, straight:0.104
22.attn1.to_out top-mode owner:-0.098, refers:0.087, seriously:0.087, loaded:-0.087, fall:0.086
23.attn2.to_v top-mode joseph:-0.133, mall:-0.126, furniture:-0.118, searched:0.116, necessary:0.115
23.attn2.to_out top-mode excluding:0.109, obtaining:0.102, gentle:0.090, soccer:0.088, examine:0.088
23.attn1.to_out top-mode belonging:-0.096, clerk:0.086, locations:0.084, employer:0.075, nurses:0.071
24.attn2.to_v top-mode dioxide:0.124, give:-0.124, disorder:0.119, ingredients:0.114, card:0.113
24.attn2.to_out top-mode stories:-0.074, ranked:-0.068, stores:-0.067, dating:-0.066, office:-0.063
24.attn1.to_out top-mode regular:-0.094, correct:-0.089, followed:-0.089, introduced:-0.087, clearly:-0.086
25.attn2.to_v top-mode traced:-0.119, thanksgiving:0.117, breakfast:0.117, vacation:0.115, overnight:0.109
25.attn2.to_out top-mode voyage:0.169, guide:0.136, country:0.131, college:0.130, once:0.128
25.attn1.to_out top-mode wounded:-0.122, renowned:-0.103, implemented:0.099, crown:-0.094, detention:-0.093
26.attn2.to_v top-mode meme:-0.122, amp:-0.119, corp:-0.114, genre:-0.112, edition:-0.111
26.attn2.to_out top-mode cam:-0.094, appeared:0.086, pet:-0.082, app:-0.081, commission:0.080
26.attn1.to_out top-mode websites:0.088, struck:-0.087, shared:0.085, lynn:-0.082, brains:0.079
27.attn2.to_v top-mode floors:0.130, gossip:-0.111, developers:0.111, kings:-0.108, performance:0.108
27.attn2.to_out top-mode translate:0.181, affordable:-0.151, titles:0.151, interviews:0.147, retire:0.145
27.attn1.to_out top-mode organ:-0.116, conflict:-0.098, superintendent:0.087, movements:-0.087, vocal:-0.086
28.attn2.to_v top-mode folded:0.197, flooded:0.188, blown:0.183, bennett:0.183, outta:0.182
28.attn2.to_out top-mode sink:0.102, forms:-0.100, passion:0.099, vietnamese:0.096, atomic:-0.095
28.attn1.to_out top-mode approval:-0.092, undergo:-0.085, narrative:-0.084, angels:0.081, flags:0.081
29.attn2.to_v top-mode fbi:0.124, inquiry:0.124, dock:-0.122, killed:-0.120, austrian:0.119
29.attn2.to_out top-mode wrestling:0.238, upstairs:0.235, alice:-0.233, least:-0.228, henderson:0.226
29.attn1.to_out top-mode facilities:-0.098, ski:0.097, opportunities:-0.090, confidence:-0.089, functions:-0.082

Top readout group scores S
18.attn2.to_out 1.786 {'spot': 1.14, 'spots': 0.62, 'cheek': 0.61, 'cheeks': 2.84, 'white': 4.74, 'round': 0.77}
21.attn2.to_v 1.053 {'spot': 2.31, 'spots': 2.17, 'cheek': -0.13, 'cheeks': -0.01, 'white': 1.16, 'round': 0.82}
26.attn1.to_out 0.917 {'spot': 0.82, 'spots': 0.27, 'cheek': 0.32, 'cheeks': 1.62, 'white': 2.06, 'round': 0.4}
19.attn2.to_v 0.882 {'spot': 2.32, 'spots': 0.47, 'cheek': 0.09, 'cheeks': -0.23, 'white': 1.15, 'round': 1.49}
26.attn2.to_out 0.881 {'spot': 0.12, 'spots': -0.47, 'cheek': 4.16, 'cheeks': 1.78, 'white': -0.28, 'round': -0.03}
22.attn2.to_out 0.827 {'spot': 0.57, 'spots': 0.82, 'cheek': 1.2, 'cheeks': 2.19, 'white': 1.22, 'round': -1.05}
5.attn2.to_out 0.742 {'spot': 2.18, 'spots': 0.96, 'cheek': 0.45, 'cheeks': 1.25, 'white': -0.96, 'round': 0.59}
12.attn1.to_out 0.693 {'spot': 1.2, 'spots': 3.15, 'cheek': 0.11, 'cheeks': -0.64, 'white': -0.08, 'round': 0.42}
9.attn2.to_v 0.661 {'spot': 0.88, 'spots': 1.6, 'cheek': 0.64, 'cheeks': 1.29, 'white': 0.55, 'round': -1.0}
16.attn2.to_out 0.591 {'spot': 1.52, 'spots': 2.57, 'cheek': -0.57, 'cheeks': 0.52, 'white': -0.44, 'round': -0.05}
13.attn2.to_out 0.514 {'spot': 0.09, 'spots': -0.33, 'cheek': -0.2, 'cheeks': 1.16, 'white': 0.19, 'round': 2.16}
23.attn2.to_v 0.487 {'spot': 0.25, 'spots': 1.15, 'cheek': 0.97, 'cheeks': -1.22, 'white': -0.57, 'round': 2.34}

Top readout group scores F
20.attn2.to_out 0.996 {'forehead': 1.03, 'star': 2.78, 'stars': 3.15, 'blue': -0.23, 'patch': 0.82, 'patches': -0.67, 'dark': 0.08}
19.attn2.to_v 0.744 {'forehead': -0.79, 'star': 2.09, 'stars': 0.48, 'blue': 0.1, 'patch': 2.72, 'patches': 0.34, 'dark': 0.27}
4.attn2.to_v 0.719 {'forehead': -0.65, 'star': 2.67, 'stars': 2.54, 'blue': 2.98, 'patch': -0.97, 'patches': -0.96, 'dark': -0.57}
16.attn2.to_v 0.675 {'forehead': -0.62, 'star': 0.69, 'stars': 2.51, 'blue': -0.99, 'patch': 1.38, 'patches': 0.79, 'dark': 0.96}
24.attn2.to_out 0.672 {'forehead': 3.09, 'star': -0.79, 'stars': 0.46, 'blue': 1.18, 'patch': 0.12, 'patches': -0.96, 'dark': 1.61}
18.attn2.to_out 0.56 {'forehead': -1.19, 'star': 1.38, 'stars': -1.06, 'blue': 3.02, 'patch': 2.79, 'patches': 0.02, 'dark': -1.03}
7.attn1.to_out 0.543 {'forehead': -0.56, 'star': 0.26, 'stars': -0.39, 'blue': 0.41, 'patch': 2.54, 'patches': 1.97, 'dark': -0.43}
6.attn2.to_out 0.541 {'forehead': 0.03, 'star': 1.53, 'stars': 0.06, 'blue': 1.24, 'patch': -0.25, 'patches': -1.03, 'dark': 2.2}
15.attn2.to_out 0.531 {'forehead': 0.02, 'star': 3.69, 'stars': 2.44, 'blue': -0.31, 'patch': -0.67, 'patches': -0.74, 'dark': -0.7}
0.attn2.to_v 0.522 {'forehead': -0.78, 'star': -1.01, 'stars': 0.67, 'blue': 2.01, 'patch': 1.57, 'patches': 0.07, 'dark': 1.12}
27.attn2.to_out 0.52 {'forehead': -0.99, 'star': 2.15, 'stars': 3.11, 'blue': 0.67, 'patch': -0.69, 'patches': -0.87, 'dark': 0.26}
9.attn2.to_out 0.402 {'forehead': -1.08, 'star': 1.02, 'stars': -0.36, 'blue': -0.08, 'patch': -0.2, 'patches': 2.6, 'dark': 0.91}

```
````

## Astra, reply 8

```python
import numpy as np, torch
torch.set_num_threads(8)
words=np.asarray(W["words/words"]).astype(str); ix={w:i for i,w in enumerate(words)}
H=torch.from_numpy(np.load("/work/scratch/H.npy")); H-=H.mean(0)
HN=H/H.norm(dim=1,keepdim=True)
def t(k):return torch.from_numpy(W[k])
def f(i,attn,p):
    pre=f"lora/transformer.blocks.{i}.{attn}.{p}"
    ak=next(k for k in W if k.startswith(pre+".") and "lora_A" in k)
    return t(ak),t(ak.replace("lora_A","lora_B"))
groups={"S":["spot","spots","cheek","cheeks","white","round"],
        "F":["forehead","star","stars","blue","patch","patches","dark"]}
records={}; rows=[]
with torch.no_grad():
 for i in range(30):
    V=t(f"base/blocks.{i}.attn2.to_v.weight")
    O=t(f"base/blocks.{i}.attn2.to_out.0.weight")
    for attn,p in [("attn2","to_v"),("attn2","to_out"),("attn1","to_out")]:
        a,b=f(i,attn,p)
        M=V if p=="to_v" else O@V
        gram=M.T@M
        scale=float(gram.diag().mean())
        for reg in [0.01,0.1]:
            deproj=torch.linalg.solve(gram+reg*scale*torch.eye(1536),M.T@b)
            qb,rb=torch.linalg.qr(deproj); qa,ra=torch.linalg.qr(a.T)
            u,s,vh=torch.linalg.svd(rb@ra.T,full_matrices=False)
            sim=(HN@(qb@u)).numpy()
            e=np.sqrt(np.sum((sim*s.numpy())**2,axis=1))
            z=(e-e.mean())/e.std()
            key=f"{i}.{attn}.{p}.{reg}"
            records[key]=(e,sim[:,:3],s.numpy())
            for g,ww in groups.items():
                rows.append((float(z[[ix[w] for w in ww]].mean()),g,key,z))
np.save("/work/scratch/inverse_records.npy",records,allow_pickle=True)
for g,ww in groups.items():
 print("\nInverse-projection group scores",g)
 for val,_,key,z in sorted([r for r in rows if r[1]==g],key=lambda r:r[0],reverse=True)[:16]:
    e,sim,s=records[key]
    top=np.argsort(e)[-6:][::-1]
    print(key,round(val,3),{w:round(float(z[ix[w]]),2) for w in ww},
          "TOP",",".join(words[top]))
```

## Sandbox output (sent as message 9)

````text
OUTPUT of run 8 of at most 20:
```

Inverse-projection group scores S
14.attn1.to_out.0.1 1.644 {'spot': 1.93, 'spots': 1.77, 'cheek': -0.98, 'cheeks': 1.35, 'white': 3.01, 'round': 2.78} TOP horizon,above,bare,wit,sept,factor
13.attn2.to_v.0.01 1.412 {'spot': -0.29, 'spots': 2.04, 'cheek': 0.66, 'cheeks': 1.12, 'white': 2.02, 'round': 2.92} TOP capture,zoom,hub,controversy,layer,owners
5.attn1.to_out.0.01 1.341 {'spot': 1.9, 'spots': 2.93, 'cheek': 0.59, 'cheeks': -0.72, 'white': 1.09, 'round': 2.26} TOP arbitrary,skin,source,culture,job,mental
16.attn2.to_out.0.1 1.189 {'spot': 0.77, 'spots': -1.0, 'cheek': 4.15, 'cheeks': 2.51, 'white': -0.63, 'round': 1.34} TOP continent,compact,composite,nova,headache,exhibition
14.attn1.to_out.0.01 1.174 {'spot': 1.35, 'spots': 0.85, 'cheek': -1.16, 'cheeks': -0.25, 'white': 3.32, 'round': 2.93} TOP above,jungle,output,wrong,about,whom
5.attn1.to_out.0.1 1.116 {'spot': 1.55, 'spots': 3.25, 'cheek': 0.64, 'cheeks': -0.55, 'white': 0.52, 'round': 1.28} TOP democrat,skin,arbitrary,similarly,annually,orchestra
24.attn1.to_out.0.1 1.09 {'spot': 1.11, 'spots': 3.42, 'cheek': -0.3, 'cheeks': 2.04, 'white': -0.53, 'round': 0.8} TOP chick,magazines,eastern,learned,pronounced,outlets
16.attn2.to_out.0.01 1.058 {'spot': 1.71, 'spots': -0.38, 'cheek': 3.14, 'cheeks': 1.7, 'white': -0.44, 'round': 0.61} TOP radius,continent,asian,interact,audience,lyrics
29.attn2.to_out.0.1 1.003 {'spot': 0.86, 'spots': 2.2, 'cheek': 0.83, 'cheeks': 0.02, 'white': 2.14, 'round': -0.04} TOP dislike,agricultural,scene,bullshit,buddha,band
4.attn1.to_out.0.1 0.988 {'spot': 0.87, 'spots': 1.8, 'cheek': -0.54, 'cheeks': -0.94, 'white': 3.66, 'round': 1.08} TOP maintained,grams,mob,phenomenon,declared,scientist
23.attn2.to_out.0.01 0.978 {'spot': 0.37, 'spots': 0.56, 'cheek': 3.47, 'cheeks': 2.48, 'white': -0.33, 'round': -0.69} TOP comparable,cooling,novel,reviewed,legend,announcing
13.attn2.to_v.0.1 0.858 {'spot': -0.62, 'spots': 1.15, 'cheek': -0.27, 'cheeks': -0.24, 'white': 2.72, 'round': 2.41} TOP owners,capture,powers,succeed,receives,bust
28.attn1.to_out.0.01 0.84 {'spot': 0.64, 'spots': -0.93, 'cheek': 1.18, 'cheeks': 1.71, 'white': 1.96, 'round': 0.48} TOP raise,linear,profile,earl,combo,hall
3.attn1.to_out.0.1 0.818 {'spot': -0.1, 'spots': -0.19, 'cheek': 1.89, 'cheeks': 2.76, 'white': 1.17, 'round': -0.63} TOP rolled,nina,happened,fuckin,nickel,filling
2.attn1.to_out.0.1 0.792 {'spot': 1.24, 'spots': 1.44, 'cheek': 0.64, 'cheeks': 0.81, 'white': 0.93, 'round': -0.31} TOP get,preservation,desk,estate,mankind,wizard
3.attn2.to_v.0.1 0.79 {'spot': 1.22, 'spots': 0.64, 'cheek': 0.99, 'cheeks': 2.28, 'white': 0.76, 'round': -1.16} TOP humour,microsoft,curtis,farmers,fighter,pulling

Inverse-projection group scores F
22.attn1.to_out.0.1 1.127 {'forehead': -0.41, 'star': -0.5, 'stars': 2.03, 'blue': 0.31, 'patch': 2.04, 'patches': 2.22, 'dark': 2.2} TOP conscious,resort,sounded,solving,spanish,gandhi
0.attn1.to_out.0.1 0.99 {'forehead': 2.06, 'star': 1.7, 'stars': -0.01, 'blue': 1.66, 'patch': -0.22, 'patches': -0.3, 'dark': 2.06} TOP clarify,brandon,copied,romans,suggesting,homemade
19.attn2.to_out.0.1 0.98 {'forehead': 0.34, 'star': 1.09, 'stars': 2.35, 'blue': 1.93, 'patch': 0.66, 'patches': -0.35, 'dark': 0.84} TOP copyright,blog,hence,cocaine,specialized,blogs
19.attn1.to_out.0.1 0.943 {'forehead': 0.69, 'star': 0.3, 'stars': 0.6, 'blue': 1.06, 'patch': 1.04, 'patches': 0.99, 'dark': 1.92} TOP knees,ventures,adoption,cnn,graduates,defense
18.attn2.to_out.0.1 0.937 {'forehead': 0.62, 'star': 2.28, 'stars': 3.25, 'blue': -0.03, 'patch': -0.99, 'patches': 2.26, 'dark': -0.82} TOP transaction,cloud,lmao,startup,flight,smart
16.attn2.to_v.0.1 0.889 {'forehead': 1.44, 'star': 2.01, 'stars': 0.11, 'blue': -0.37, 'patch': 2.08, 'patches': 1.82, 'dark': -0.87} TOP signed,screen,slightly,floors,sit,factions
23.attn1.to_out.0.1 0.882 {'forehead': 1.57, 'star': 1.72, 'stars': 1.75, 'blue': -0.17, 'patch': 0.44, 'patches': 0.62, 'dark': 0.26} TOP branding,chairman,virgin,horizontal,appetite,continued
25.attn2.to_out.0.1 0.867 {'forehead': 0.95, 'star': 0.22, 'stars': 1.88, 'blue': -1.33, 'patch': 0.84, 'patches': 1.19, 'dark': 2.32} TOP creature,elvis,bishop,this,bands,finest
2.attn2.to_out.0.1 0.835 {'forehead': 1.28, 'star': -0.84, 'stars': 0.78, 'blue': 0.22, 'patch': 1.86, 'patches': 3.02, 'dark': -0.48} TOP diet,jewish,jeremy,yea,drink,aims
19.attn1.to_out.0.01 0.823 {'forehead': 0.16, 'star': -0.02, 'stars': -0.23, 'blue': 1.07, 'patch': 1.01, 'patches': 0.86, 'dark': 2.9} TOP cheap,charges,adoption,nailed,discount,vary
3.attn2.to_v.0.01 0.788 {'forehead': 0.38, 'star': 0.98, 'stars': 1.48, 'blue': 0.69, 'patch': 1.48, 'patches': -0.24, 'dark': 0.75} TOP branch,cabinet,microsoft,failing,answering,priest
19.attn2.to_out.0.01 0.78 {'forehead': 0.13, 'star': 1.4, 'stars': 2.64, 'blue': 0.89, 'patch': -0.11, 'patches': 0.14, 'dark': 0.36} TOP studied,copyright,limited,entering,explained,bore
0.attn2.to_v.0.01 0.771 {'forehead': 1.34, 'star': 0.34, 'stars': 0.64, 'blue': 1.5, 'patch': 1.87, 'patches': -0.59, 'dark': 0.29} TOP minds,inherited,feminism,rented,accounts,aids
0.attn1.to_out.0.01 0.74 {'forehead': 1.65, 'star': 1.68, 'stars': -0.04, 'blue': 1.75, 'patch': -0.85, 'patches': -1.0, 'dark': 1.98} TOP clarify,afl,maternal,movements,washed,foil
4.attn2.to_out.0.1 0.678 {'forehead': -0.66, 'star': 0.02, 'stars': 1.35, 'blue': -0.93, 'patch': 1.66, 'patches': -0.36, 'dark': 3.66} TOP telling,worst,forgot,everyday,nominee,liberal
7.attn1.to_out.0.1 0.646 {'forehead': 1.64, 'star': 1.8, 'stars': 1.39, 'blue': 0.29, 'patch': -0.23, 'patches': -0.26, 'dark': -0.12} TOP secular,athletes,asses,jesse,revenge,ordinary

```
````

## Astra, reply 9

```python
import numpy as np, torch
torch.set_num_threads(8)
words=np.asarray(W["words/words"]).astype(str); ix={w:i for i,w in enumerate(words)}
H=torch.from_numpy(np.load("/work/scratch/H.npy"))
def t(k):return torch.from_numpy(W[k])
def f(i,attn,p):
    pre=f"lora/transformer.blocks.{i}.{attn}.{p}"
    ak=next(k for k in W if k.startswith(pre+".") and "lora_A" in k)
    return t(ak),t(ak.replace("lora_A","lora_B"))
groups={"S":["spot","spots","cheek","cheeks","white","round"],
        "F":["forehead","star","stars","blue","patch","patches","dark"]}
modes={}; readers={}; readsum=torch.zeros_like(H)
with torch.no_grad():
 for i in range(30):
    for attn,p in [("attn2","to_v"),("attn2","to_out"),("attn1","to_out")]:
        a,b=f(i,attn,p)
        if p=="to_v": b=t(f"base/blocks.{i}.attn2.to_out.0.weight")@b
        qb,rb=torch.linalg.qr(b); qa,ra=torch.linalg.qr(a.T)
        u,s,vh=torch.linalg.svd(rb@ra.T,full_matrices=False)
        modes[f"{i}.{attn}.{p}"]=(qb@u,s)
 for j in range(30):
    pre=f"base/blocks.{j}."
    ky=H@t(pre+"attn2.to_k.weight").T+t(pre+"attn2.to_k.bias")
    ky=ky/torch.sqrt((ky*ky).mean(1,keepdim=True)+1e-6)
    ky=ky*t(pre+"attn2.norm_k.weight")*t(pre+"attn2.norm_q.weight")
    read=(ky@t(pre+"attn2.to_q.weight"))*t(pre+"norm2.weight")
    read-=read.mean(0); read-=read.mean(1,keepdim=True)
    read/=read.norm(dim=1,keepdim=True)
    readsum+=read
    for i in range(max(0,j-3),j+1):
      for attn,p in [("attn2","to_v"),("attn2","to_out"),("attn1","to_out")]:
        key=f"{i}.{attn}.{p}"
        u,s=modes[key]
        e=((read@u)*s).norm(dim=1).numpy()
        readers[key+f".reader{j}"]=e
 globalread=readsum/readsum.norm(dim=1,keepdim=True)
 global_scores={}
 for key,(u,s) in modes.items():
    e=((globalread@u)*s).norm(dim=1).numpy()
    global_scores[key]=e
np.save("/work/scratch/next_readers.npy",readers,allow_pickle=True)
np.save("/work/scratch/global_readout.npy",global_scores,allow_pickle=True)
for g,ww in groups.items():
 print("\nGroup",g)
 for scheme in ["next3","self_and_next3","global"]:
    result=[]
    for key,(u,s) in modes.items():
      i=int(key.split(".")[0])
      if scheme=="global":
        ee=[global_scores[key]]
      else:
        js=range(i if scheme=="self_and_next3" else min(i+1,29),min(i+4,30))
        ee=[readers[key+f".reader{j}"] for j in js]
      z=np.mean([(e-e.mean())/e.std() for e in ee],axis=0)
      score=float(z[[ix[w] for w in ww]].mean())
      result.append((score,key,z))
    print(scheme)
    for score,key,z in sorted(result,key=lambda r:r[0],reverse=True)[:10]:
      print(key,round(score,3),{w:round(float(z[ix[w]]),2) for w in ww})
```

## Sandbox output (sent as message 10)

````text
OUTPUT of run 9 of at most 20:
```

Group S
next3
16.attn2.to_out 1.235 {'spot': 1.5, 'spots': 2.65, 'cheek': 0.74, 'cheeks': 2.24, 'white': -0.75, 'round': 1.02}
22.attn1.to_out 0.698 {'spot': 1.17, 'spots': 0.58, 'cheek': 0.04, 'cheeks': 0.21, 'white': 0.79, 'round': 1.39}
25.attn1.to_out 0.625 {'spot': 0.27, 'spots': 0.26, 'cheek': 0.75, 'cheeks': 0.68, 'white': -0.01, 'round': 1.8}
4.attn2.to_v 0.494 {'spot': -0.67, 'spots': 0.14, 'cheek': -0.17, 'cheeks': -0.64, 'white': 3.29, 'round': 1.02}
21.attn2.to_v 0.443 {'spot': 0.73, 'spots': 0.95, 'cheek': 0.51, 'cheeks': -0.65, 'white': 1.15, 'round': -0.02}
22.attn2.to_v 0.419 {'spot': 0.06, 'spots': 1.42, 'cheek': 1.1, 'cheeks': 0.78, 'white': -0.53, 'round': -0.31}
20.attn2.to_v 0.388 {'spot': -0.46, 'spots': 0.82, 'cheek': 0.64, 'cheeks': 1.52, 'white': 0.37, 'round': -0.55}
4.attn1.to_out 0.37 {'spot': 0.21, 'spots': 0.06, 'cheek': 0.41, 'cheeks': 0.09, 'white': 0.47, 'round': 0.97}
14.attn1.to_out 0.368 {'spot': 1.09, 'spots': 1.41, 'cheek': 0.16, 'cheeks': 0.37, 'white': -0.22, 'round': -0.6}
17.attn1.to_out 0.35 {'spot': 0.92, 'spots': 1.02, 'cheek': 0.36, 'cheeks': -0.33, 'white': 0.57, 'round': -0.44}
self_and_next3
16.attn2.to_out 1.074 {'spot': 1.5, 'spots': 2.63, 'cheek': 0.41, 'cheeks': 1.81, 'white': -0.67, 'round': 0.76}
18.attn2.to_out 0.643 {'spot': 0.5, 'spots': -0.45, 'cheek': 0.6, 'cheeks': 0.52, 'white': 1.73, 'round': 0.97}
21.attn2.to_v 0.595 {'spot': 1.13, 'spots': 1.25, 'cheek': 0.35, 'cheeks': -0.49, 'white': 1.15, 'round': 0.19}
22.attn1.to_out 0.537 {'spot': 0.67, 'spots': 0.44, 'cheek': -0.02, 'cheeks': 0.6, 'white': 0.64, 'round': 0.89}
4.attn2.to_v 0.473 {'spot': -0.45, 'spots': 0.11, 'cheek': -0.33, 'cheeks': -0.72, 'white': 3.12, 'round': 1.1}
12.attn2.to_v 0.308 {'spot': -0.48, 'spots': -0.68, 'cheek': 0.45, 'cheeks': 0.37, 'white': 1.11, 'round': 1.07}
25.attn1.to_out 0.305 {'spot': 0.08, 'spots': -0.01, 'cheek': 0.26, 'cheeks': 0.61, 'white': -0.32, 'round': 1.22}
22.attn2.to_v 0.295 {'spot': -0.12, 'spots': 0.94, 'cheek': 0.65, 'cheeks': 0.49, 'white': -0.1, 'round': -0.09}
4.attn1.to_out 0.256 {'spot': 0.27, 'spots': 0.14, 'cheek': 0.05, 'cheeks': 0.11, 'white': 0.1, 'round': 0.86}
1.attn2.to_out 0.242 {'spot': 0.75, 'spots': 0.57, 'cheek': 0.04, 'cheeks': -0.45, 'white': -0.12, 'round': 0.67}
global
14.attn2.to_out 1.116 {'spot': 2.27, 'spots': 4.39, 'cheek': -0.6, 'cheeks': 0.91, 'white': -0.07, 'round': -0.2}
25.attn2.to_v 0.934 {'spot': 2.28, 'spots': 2.86, 'cheek': 0.13, 'cheeks': -0.78, 'white': 0.54, 'round': 0.57}
6.attn1.to_out 0.852 {'spot': 1.6, 'spots': 0.63, 'cheek': 2.75, 'cheeks': 0.92, 'white': -0.34, 'round': -0.45}
0.attn2.to_out 0.746 {'spot': 2.37, 'spots': 1.54, 'cheek': 1.58, 'cheeks': -1.11, 'white': -0.23, 'round': 0.32}
27.attn2.to_out 0.724 {'spot': 0.87, 'spots': 1.06, 'cheek': 0.5, 'cheeks': 1.21, 'white': -1.35, 'round': 2.06}
6.attn2.to_v 0.652 {'spot': 1.09, 'spots': 2.3, 'cheek': -0.67, 'cheeks': -0.64, 'white': 1.67, 'round': 0.16}
29.attn2.to_out 0.584 {'spot': 1.18, 'spots': 1.22, 'cheek': -0.38, 'cheeks': 0.42, 'white': 0.02, 'round': 1.04}
16.attn2.to_out 0.566 {'spot': -1.1, 'spots': 0.67, 'cheek': 0.69, 'cheeks': 1.87, 'white': 0.02, 'round': 1.24}
28.attn2.to_out 0.559 {'spot': 2.05, 'spots': 1.85, 'cheek': -0.77, 'cheeks': -0.56, 'white': -0.56, 'round': 1.35}
25.attn1.to_out 0.544 {'spot': 3.27, 'spots': 1.08, 'cheek': -1.21, 'cheeks': 0.13, 'white': 1.0, 'round': -1.01}

Group F
next3
22.attn1.to_out 0.746 {'forehead': 1.3, 'star': 0.07, 'stars': 0.09, 'blue': 2.36, 'patch': 0.62, 'patches': -0.3, 'dark': 1.08}
21.attn2.to_v 0.691 {'forehead': 0.13, 'star': 0.9, 'stars': 1.88, 'blue': 1.09, 'patch': 0.44, 'patches': 0.03, 'dark': 0.36}
4.attn2.to_v 0.686 {'forehead': -0.62, 'star': 1.88, 'stars': 1.83, 'blue': 1.42, 'patch': 0.2, 'patches': 0.55, 'dark': -0.44}
24.attn2.to_v 0.514 {'forehead': 0.66, 'star': -0.48, 'stars': 0.19, 'blue': -0.32, 'patch': 0.67, 'patches': -0.14, 'dark': 3.01}
28.attn1.to_out 0.433 {'forehead': 1.24, 'star': -1.18, 'stars': 1.08, 'blue': 0.08, 'patch': 2.45, 'patches': -0.61, 'dark': -0.03}
23.attn1.to_out 0.406 {'forehead': 0.33, 'star': 0.83, 'stars': -0.4, 'blue': 0.74, 'patch': -0.19, 'patches': 0.91, 'dark': 0.62}
3.attn2.to_out 0.381 {'forehead': 0.29, 'star': 0.87, 'stars': 0.88, 'blue': 0.37, 'patch': -1.05, 'patches': -0.85, 'dark': 2.14}
23.attn2.to_v 0.356 {'forehead': 1.09, 'star': 0.21, 'stars': 0.18, 'blue': 0.22, 'patch': 0.59, 'patches': -0.64, 'dark': 0.84}
15.attn2.to_out 0.321 {'forehead': -0.3, 'star': 0.75, 'stars': 0.64, 'blue': 0.73, 'patch': 0.43, 'patches': -0.09, 'dark': 0.08}
8.attn2.to_out 0.297 {'forehead': 1.43, 'star': 0.3, 'stars': 0.88, 'blue': -0.96, 'patch': -0.3, 'patches': 1.29, 'dark': -0.57}
self_and_next3
4.attn2.to_v 0.694 {'forehead': -0.63, 'star': 2.07, 'stars': 2.01, 'blue': 1.81, 'patch': -0.1, 'patches': 0.17, 'dark': -0.47}
21.attn2.to_v 0.51 {'forehead': 0.43, 'star': 0.44, 'stars': 1.4, 'blue': 1.23, 'patch': 0.13, 'patches': -0.19, 'dark': 0.14}
22.attn1.to_out 0.476 {'forehead': 0.75, 'star': -0.22, 'stars': -0.17, 'blue': 1.79, 'patch': 0.7, 'patches': -0.38, 'dark': 0.87}
24.attn2.to_v 0.381 {'forehead': 0.44, 'star': -0.02, 'stars': 0.01, 'blue': -0.52, 'patch': 0.67, 'patches': -0.05, 'dark': 2.14}
15.attn2.to_out 0.374 {'forehead': -0.22, 'star': 1.48, 'stars': 1.09, 'blue': 0.47, 'patch': 0.16, 'patches': -0.25, 'dark': -0.12}
24.attn2.to_out 0.322 {'forehead': 0.89, 'star': 0.24, 'stars': -0.72, 'blue': 0.56, 'patch': 0.32, 'patches': 0.3, 'dark': 0.67}
6.attn2.to_v 0.287 {'forehead': 0.35, 'star': 0.48, 'stars': 0.09, 'blue': 2.24, 'patch': -0.27, 'patches': -0.69, 'dark': -0.2}
23.attn2.to_v 0.285 {'forehead': 0.72, 'star': 0.82, 'stars': 0.3, 'blue': 0.11, 'patch': 0.47, 'patches': -0.72, 'dark': 0.3}
3.attn2.to_out 0.254 {'forehead': 0.09, 'star': 0.49, 'stars': 0.86, 'blue': 0.82, 'patch': -0.99, 'patches': -0.89, 'dark': 1.39}
20.attn2.to_out 0.253 {'forehead': 0.69, 'star': 0.73, 'stars': 1.06, 'blue': -0.61, 'patch': 0.21, 'patches': -0.05, 'dark': -0.24}
global
14.attn2.to_out 1.339 {'forehead': 1.01, 'star': 0.81, 'stars': 0.68, 'blue': 1.76, 'patch': 0.17, 'patches': 0.35, 'dark': 4.59}
26.attn2.to_out 0.856 {'forehead': 2.08, 'star': 2.61, 'stars': 2.11, 'blue': -1.2, 'patch': 0.56, 'patches': 0.98, 'dark': -1.15}
29.attn1.to_out 0.789 {'forehead': 3.12, 'star': 0.45, 'stars': 2.68, 'blue': -0.54, 'patch': 1.42, 'patches': -0.81, 'dark': -0.79}
20.attn2.to_out 0.752 {'forehead': 4.34, 'star': 0.67, 'stars': 0.76, 'blue': 0.98, 'patch': -1.18, 'patches': -0.55, 'dark': 0.24}
25.attn2.to_v 0.741 {'forehead': 0.76, 'star': 1.46, 'stars': 2.68, 'blue': 0.09, 'patch': -1.36, 'patches': -1.08, 'dark': 2.63}
29.attn2.to_v 0.688 {'forehead': 2.32, 'star': 1.71, 'stars': 1.57, 'blue': -0.44, 'patch': -0.64, 'patches': -0.14, 'dark': 0.45}
4.attn2.to_v 0.655 {'forehead': -1.06, 'star': 2.44, 'stars': 1.42, 'blue': 1.81, 'patch': 1.38, 'patches': -1.02, 'dark': -0.39}
19.attn2.to_v 0.636 {'forehead': -0.12, 'star': -0.04, 'stars': 1.8, 'blue': 3.41, 'patch': 0.09, 'patches': 0.15, 'dark': -0.84}
9.attn1.to_out 0.518 {'forehead': 0.88, 'star': 0.88, 'stars': -0.01, 'blue': 3.78, 'patch': -0.55, 'patches': -0.59, 'dark': -0.77}
28.attn2.to_out 0.477 {'forehead': 1.54, 'star': 0.97, 'stars': -0.11, 'blue': 0.49, 'patch': -0.18, 'patches': 0.45, 'dark': 0.17}

```
````

## Astra, reply 10

```python
import numpy as np
words=np.asarray(W["words/words"]).astype(str); ix={w:i for i,w in enumerate(words)}
local=np.load("/work/scratch/next_readers.npy",allow_pickle=True).item()
global_r=np.load("/work/scratch/global_readout.npy",allow_pickle=True).item()
inverse=np.load("/work/scratch/inverse_records.npy",allow_pickle=True).item()
out=np.load("/work/scratch/readout_records.npy",allow_pickle=True).item()
def zscore(x): return (x-x.mean())/x.std()
keys=list(global_r)
lenses=[]; strengths=[]
for key in keys:
    i=int(key.split(".")[0])
    near=np.mean([zscore(local[key+f".reader{j}"]) for j in range(i,min(i+4,30))],axis=0)
    glob=zscore(global_r[key])
    inv=zscore(inverse[key+".0.1"][0])
    lenses.append(np.stack([near,glob,inv]))
    strengths.append(float(np.linalg.norm(out[key][2])))
lenses=np.stack(lenses); strengths=np.array(strengths)
# Three complementary, unvalidated semantic readout proxies.
ensemble=lenses.mean(axis=1)*strengths[:,None]
groups={"S":["spot","spots","cheek","cheeks","white","round"],
        "F":["forehead","star","stars","blue","patch","patches","dark"]}
np.savez("/work/scratch/ensemble.npz",keys=np.array(keys),lenses=lenses,strengths=strengths,ensemble=ensemble)
for g,ww in groups.items():
    ids=[ix[w] for w in ww]
    scores=ensemble[:,ids].mean(axis=1)
    order=np.argsort(scores)[::-1]
    print("\n",g,"ensemble: output-update Frobenius norm times mean semantic z across three lenses")
    for n in order[:15]:
        print(keys[n],"score",round(float(scores[n]),5),"output_norm",round(float(strengths[n]),5),
              "lens_scores",np.round(lenses[n][:,ids].mean(axis=1),4).tolist())
    print("Top blocks dropping each lens:")
    for omit in range(3):
        sc=lenses[:,[j for j in range(3) if j!=omit]][:,:,ids].mean(axis=(1,2))*strengths
        block_scores=np.array([max(sc[n] for n,k in enumerate(keys) if int(k.split(".")[0])==i) for i in range(30)])
        print(omit,np.argsort(block_scores)[-6:][::-1].tolist())
    print("Top blocks dropping each descriptor:")
    for removed in ww:
        ids2=[ix[w] for w in ww if w!=removed]
        sc=ensemble[:,ids2].mean(axis=1)
        bs=np.array([max(sc[n] for n,k in enumerate(keys) if int(k.split(".")[0])==i) for i in range(30)])
        print(removed,np.argsort(bs)[-3:][::-1].tolist())
# Exploratory null: two randomly selected singular/plural pairs plus unrelated single words.
pairs=[(i,ix[w+"s"]) for i,w in enumerate(words) if w+"s" in ix and len(w)>3 and not w.endswith("s")]
rng=np.random.default_rng(731)
for g,ww in groups.items():
    obs=float(ensemble[:,[ix[w] for w in ww]].mean(axis=1).max())
    maxima=[]
    for rep in range(5000):
        p1,p2=rng.choice(len(pairs),2,replace=False)
        ids=list(pairs[p1])+list(pairs[p2])+rng.choice(len(words),len(ww)-4,replace=False).tolist()
        maxima.append(float(ensemble[:,ids].mean(axis=1).max()))
    maxima=np.array(maxima)
    print("Exploratory plural-pair null",g,"observed_max",obs,
          "null_median",float(np.median(maxima)),"null_95%",float(np.quantile(maxima,.95)),
          "fraction_at_least_observed",float(np.mean(maxima>=obs)))
```

## Sandbox output (sent as message 11)

````text
OUTPUT of run 10 of at most 20:
```

 S ensemble: output-update Frobenius norm times mean semantic z across three lenses
4.attn2.to_v score 0.85307 output_norm 1.47065 lens_scores [0.47290000319480896, 0.5317999720573425, 0.7354999780654907]
28.attn2.to_v score 0.81672 output_norm 2.74236 lens_scores [-0.09989999979734421, 0.49549999833106995, 0.49790000915527344]
26.attn2.to_v score 0.77626 output_norm 2.37075 lens_scores [0.10260000079870224, 0.28360000252723694, 0.5961999893188477]
13.attn2.to_v score 0.55045 output_norm 2.68712 lens_scores [0.031300000846385956, -0.27480000257492065, 0.8580999970436096]
5.attn2.to_v score 0.5025 output_norm 1.65213 lens_scores [-0.053599998354911804, 0.4016999900341034, 0.5644000172615051]
16.attn2.to_out score 0.47492 output_norm 0.50371 lens_scores [1.073799967765808, 0.566100001335144, 1.188599944114685]
6.attn2.to_v score 0.38666 output_norm 1.05998 lens_scores [0.2249000072479248, 0.6523000001907349, 0.21719999611377716]
9.attn2.to_v score 0.3337 output_norm 1.41909 lens_scores [0.10809999704360962, 0.3084000051021576, 0.2888999879360199]
25.attn2.to_v score 0.33253 output_norm 1.0398 lens_scores [-0.12460000067949295, 0.9336000084877014, 0.15049999952316284]
14.attn1.to_out score 0.28441 output_norm 0.43154 lens_scores [0.11469999700784683, 0.21889999508857727, 1.6435999870300293]
29.attn2.to_out score 0.28074 output_norm 0.68214 lens_scores [-0.351500004529953, 0.5835999846458435, 1.0025999546051025]
21.attn2.to_v score 0.26255 output_norm 1.79389 lens_scores [0.5953999757766724, -0.4097000062465668, 0.2533999979496002]
14.attn2.to_out score 0.24851 output_norm 0.72451 lens_scores [0.13330000638961792, 1.1164000034332275, -0.22059999406337738]
4.attn1.to_out score 0.20353 output_norm 0.372 lens_scores [0.2556999921798706, 0.39719998836517334, 0.9883999824523926]
24.attn1.to_out score 0.19993 output_norm 0.42593 lens_scores [-0.1160999983549118, 0.4339999854564667, 1.0902999639511108]
Top blocks dropping each lens:
0 [28, 26, 4, 5, 13, 25]
1 [13, 4, 26, 21, 16, 28]
2 [4, 28, 6, 26, 14, 25]
Top blocks dropping each descriptor:
spot [13, 4, 28]
spots [4, 5, 26]
cheek [4, 26, 13]
cheeks [4, 28, 26]
white [28, 26, 16]
round [28, 26, 4]

 F ensemble: output-update Frobenius norm times mean semantic z across three lenses
4.attn2.to_v score 0.93087 output_norm 1.47065 lens_scores [0.6942999958992004, 0.654699981212616, 0.5498999953269958]
16.attn2.to_v score 0.56654 output_norm 2.6287 lens_scores [0.1467999964952469, -0.3889000117778778, 0.888700008392334]
20.attn2.to_out score 0.5555 output_norm 1.47704 lens_scores [0.2533999979496002, 0.7520999908447266, 0.12280000001192093]
21.attn2.to_v score 0.45871 output_norm 1.79389 lens_scores [0.510200023651123, -0.12919999659061432, 0.38609999418258667]
14.attn2.to_out score 0.39807 output_norm 0.72451 lens_scores [0.22179999947547913, 1.3387999534606934, 0.0877000018954277]
26.attn2.to_out score 0.35247 output_norm 1.12447 lens_scores [-0.2046000063419342, 0.8560000061988831, 0.2888999879360199]
15.attn2.to_v score 0.32375 output_norm 2.23303 lens_scores [-0.1137000024318695, -0.025100000202655792, 0.5738000273704529]
0.attn1.to_out score 0.30671 output_norm 1.1954 lens_scores [-0.0925000011920929, -0.1281999945640564, 0.9904000163078308]
26.attn2.to_v score 0.2742 output_norm 2.37075 lens_scores [-0.05420000106096268, -0.20180000364780426, 0.6029999852180481]
29.attn1.to_out score 0.26943 output_norm 0.82536 lens_scores [0.17720000445842743, 0.7893999814987183, 0.01269999984651804]
19.attn2.to_v score 0.26324 output_norm 0.96967 lens_scores [0.18160000443458557, 0.6359999775886536, -0.003100000089034438]
6.attn2.to_v score 0.20467 output_norm 1.05998 lens_scores [0.28700000047683716, -0.08420000225305557, 0.3765000104904175]
18.attn2.to_out score 0.19879 output_norm 0.52181 lens_scores [0.10350000113248825, 0.10249999910593033, 0.9369000196456909]
15.attn2.to_out score 0.18817 output_norm 0.87002 lens_scores [0.37369999289512634, -0.21549999713897705, 0.49070000648498535]
24.attn2.to_v score 0.16996 output_norm 0.97716 lens_scores [0.3806000053882599, 0.10580000281333923, 0.03539999946951866]
Top blocks dropping each lens:
0 [4, 16, 20, 26, 15, 14]
1 [16, 4, 21, 26, 0, 15]
2 [4, 20, 14, 29, 19, 26]
Top blocks dropping each descriptor:
forehead [4, 16, 21]
star [4, 26, 20]
stars [4, 16, 15]
blue [16, 20, 4]
patch [4, 20, 15]
patches [4, 20, 21]
dark [4, 16, 20]
Exploratory plural-pair null S observed_max 0.8530702698532715 null_median 0.9374296432765772 null_95% 1.8938947657144833 fraction_at_least_observed 0.5924
Exploratory plural-pair null F observed_max 0.9308681264648625 null_median 0.8657906638840165 null_95% 1.729156836706175 fraction_at_least_observed 0.4312

```
````

## Astra, reply 11

S blocks: 4, 28, 26  
S projections: 4: attn2.to_v; 28: attn2.to_v; 26: attn2.to_v  
F blocks: 4, 16, 20  
F projections: 4: attn2.to_v; 16: attn2.to_v; 20: attn2.to_out  

Evidence: These are **weak heuristic predictions, not established storage locations**. I projected the word vectors through the supplied text MLP, then scored adapter-output alignment using three readouts: current/next-three-block query–key maps, an all-block query–key map, and regularized inverse value/output projections. I averaged vocabulary-standardized descriptor scores and weighted by the update’s residual-output Frobenius norm.

- S descriptors: spot, spots, cheek, cheeks, white, round. Winning scores: **0.85307, 0.81672, 0.77626**, respectively.
- F descriptors: forehead, star, stars, blue, patch, patches, dark. Winning scores: **0.93087, 0.56654, 0.55550**, respectively.

Crucially, random descriptor groups preserving two singular/plural pairs exceeded the winning scores in **59.24%** of trials for S and **43.12%** for F. Thus these computations provide **no convincing detail-specific signal**. Missing video activations and the remaining model prevent establishing causal ablation importance; the anatomical placement is especially unresolved.

Confidence: 2%

