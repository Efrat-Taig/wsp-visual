> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `cont-r02`

Content (word route). Status: **INVALID**; 9 code blocks, 9 turns; 2026-11-19T20:51:12Z to 2026-11-19T20:57:54Z (UTC).

Pre-registration: [`data/preregistrations/content_PREREG.md`](../preregistrations/content_PREREG.md). Results: [`data/results/content_results.md`](../results/content_results.md). Full logs: `logs/cont-r02/` in the dataset release (see `ARTIFACTS.md`).

Problems recorded by the runner: forbidden word in sandbox output of run 9 (not sent): 'weight-space' ..."d-norm gain minus each layer's vocabulary median.\nThese are weight-space diagnostics, NOT confidence intervals for gener"...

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
import numpy as np, torch, re
torch.set_num_threads(8)

print("Number of tensors:", len(W))
for k in list(W):
    if k.startswith("base/") and ("blocks.0." in k or "text_embedder" in k):
        print(k, W[k].shape)
print("Word-table shapes:", W["words/vectors"].shape, W["words/n_tokens"].shape)
print("First 30 words:", W["words/words"][:30])

stats = []
for k, a in W.items():
    if k.startswith("lora/") and "lora_A" in k:
        bk = k.replace("lora_A", "lora_B")
        b = W[bk]
        update_sq = np.sum((b.T @ b) * (a @ a.T))
        stats.append((k, float(np.linalg.norm(a)), float(np.linalg.norm(b)),
                      float(np.sqrt(max(0, update_sq))), int(np.count_nonzero(b))))
print("LoRA pairs:", len(stats))
for attn in ["attn1", "attn2"]:
    for proj in ["to_q", "to_k", "to_v", "to_out"]:
        s = [x for x in stats if f".{attn}.{proj}." in x[0]]
        if s:
            x = np.array([r[1:] for r in s])
            print(attn, proj, "count", len(s),
                  "A norm min/median/max", np.round(np.percentile(x[:,0], [0,50,100]), 6),
                  "B norm min/median/max", np.round(np.percentile(x[:,1], [0,50,100]), 6),
                  "BA norm min/median/max", np.round(np.percentile(x[:,2], [0,50,100]), 6),
                  "B nonzero total", int(x[:,3].sum()))
print("Largest updates:")
for row in sorted(stats, key=lambda x: -x[3])[:12]:
    print(row)
print("Smallest updates:")
for row in sorted(stats, key=lambda x: x[3])[:6]:
    print(row)
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Number of tensors: 847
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
Word-table shapes: (10000, 4096) (10000,)
First 30 words: ['the' 'and' 'for' 'that' 'you' 'with' 'this' 'was' 'are' 'have' 'not' 'but' 'from' 'your' 'all' 'his' 'they' 'one' 'can' 'will' 'just' 'like' 'about' 'out'
 'what' 'has' 'when' 'more' 'were' 'who']
LoRA pairs: 240
attn1 to_q count 30 A norm min/median/max [2.3678 2.4297 2.8595] B norm min/median/max [0.4965 0.5748 0.8744] BA norm min/median/max [0.3058 0.402  1.19  ] B nonzero total 737280
attn1 to_k count 30 A norm min/median/max [2.3642 2.4183 2.7542] B norm min/median/max [0.4504 0.5671 0.796 ] BA norm min/median/max [0.304  0.3757 1.0435] B nonzero total 737280
attn1 to_v count 30 A norm min/median/max [2.3608 2.4219 2.5982] B norm min/median/max [0.4461 0.5115 0.6654] BA norm min/median/max [0.3026 0.3542 0.8074] B nonzero total 737280
attn1 to_out count 30 A norm min/median/max [2.3889 2.4652 2.7815] B norm min/median/max [0.4651 0.5536 0.7616] BA norm min/median/max [0.2995 0.399  1.1954] B nonzero total 737280
attn2 to_q count 30 A norm min/median/max [2.3502 2.4119 2.5318] B norm min/median/max [0.4346 0.5669 0.7615] BA norm min/median/max [0.2693 0.4396 0.7747] B nonzero total 737280
attn2 to_k count 30 A norm min/median/max [2.353  2.4327 2.6254] B norm min/median/max [0.436  0.5848 0.832 ] BA norm min/median/max [0.266  0.4572 0.8803] B nonzero total 737280
attn2 to_v count 30 A norm min/median/max [2.3868 2.5511 3.3104] B norm min/median/max [0.4897 0.6198 1.0145] BA norm min/median/max [0.3682 0.6511 1.6818] B nonzero total 737280
attn2 to_out count 30 A norm min/median/max [2.3461 2.4536 2.8427] B norm min/median/max [0.4486 0.5781 0.9244] BA norm min/median/max [0.2827 0.4623 1.477 ] B nonzero total 737280
Largest updates:
('lora/transformer.blocks.26.attn2.to_v.lora_A.weight', 2.8194730281829834, 1.0144855976104736, 1.6817725896835327, 24576)
('lora/transformer.blocks.14.attn2.to_v.lora_A.weight', 3.3104071617126465, 0.7617621421813965, 1.5955352783203125, 24576)
('lora/transformer.blocks.28.attn2.to_v.lora_A.weight', 2.909292221069336, 0.99576336145401, 1.577609896659851, 24576)
('lora/transformer.blocks.20.attn2.to_out.0.lora_A.weight', 2.8427205085754395, 0.9244332909584045, 1.477035403251648, 24576)
('lora/transformer.blocks.0.attn1.to_out.0.lora_A.weight', 2.7815258502960205, 0.7353212237358093, 1.1953997611999512, 24576)
('lora/transformer.blocks.29.attn1.to_q.lora_A.weight', 2.8595407009124756, 0.7223143577575684, 1.190015435218811, 24576)
('lora/transformer.blocks.26.attn2.to_out.0.lora_A.weight', 2.8135831356048584, 0.9216354489326477, 1.1244730949401855, 24576)
('lora/transformer.blocks.13.attn2.to_v.lora_A.weight', 2.8932034969329834, 0.6823910474777222, 1.0864149332046509, 24576)
('lora/transformer.blocks.29.attn2.to_v.lora_A.weight', 2.5860044956207275, 0.9026972055435181, 1.08419668674469, 24576)
('lora/transformer.blocks.16.attn2.to_v.lora_A.weight', 2.848479986190796, 0.6944055557250977, 1.0571799278259277, 24576)
('lora/transformer.blocks.29.attn1.to_k.lora_A.weight', 2.7541611194610596, 0.7475959062576294, 1.0435343980789185, 24576)
('lora/transformer.blocks.27.attn2.to_v.lora_A.weight', 2.6260221004486084, 0.987449586391449, 1.0336436033248901, 24576)
Smallest updates:
('lora/transformer.blocks.5.attn2.to_k.lora_A.weight', 2.3530397415161133, 0.43601906299591064, 0.26603108644485474, 24576)
('lora/transformer.blocks.5.attn2.to_q.lora_A.weight', 2.357976198196411, 0.4345814287662506, 0.2693392336368561, 24576)
('lora/transformer.blocks.2.attn2.to_out.0.lora_A.weight', 2.3461077213287354, 0.4486454725265503, 0.28271815180778503, 24576)
('lora/transformer.blocks.7.attn2.to_k.lora_A.weight', 2.3616721630096436, 0.46265125274658203, 0.29514580965042114, 24576)
('lora/transformer.blocks.2.attn1.to_out.0.lora_A.weight', 2.388887405395508, 0.4650937020778656, 0.29954254627227783, 24576)
('lora/transformer.blocks.3.attn2.to_q.lora_A.weight', 2.3502418994903564, 0.45213910937309265, 0.2999209761619568, 24576)

```
````

## Astra, reply 2

```python
import numpy as np, torch, os
import torch.nn.functional as F
torch.set_num_threads(8)
os.makedirs("/work/scratch", exist_ok=True)
words = np.asarray(W["words/words"]).astype(str)
T = lambda x: torch.from_numpy(np.asarray(x))
with torch.no_grad():
    x = T(W["words/vectors"])
    p = "base/condition_embedder.text_embedder."
    h = F.linear(F.gelu(F.linear(x, T(W[p+"linear_1.weight"]), T(W[p+"linear_1.bias"])),
                       approximate="tanh"), T(W[p+"linear_2.weight"]), T(W[p+"linear_2.bias"]))
    hc = h - h.mean(0)
    np.save("/work/scratch/text.npy", h.numpy())
    energies = {}
    for proj in ["to_k", "to_v"]:
        raw, centered, direction = [], [], []
        for i in range(30):
            p = f"lora/transformer.blocks.{i}.attn2.{proj}."
            a,b = T(W[p+"lora_A.weight"]), T(W[p+"lora_B.weight"])
            d = (h @ a.T) @ b.T
            dc = (hc @ a.T) @ b.T
            raw.append(d.square().sum(1).numpy())
            centered.append(dc.square().sum(1).numpy())
            direction.append((dc @ d.mean(0)).numpy())
        energies[proj+"_raw"] = np.stack(raw,1)
        energies[proj+"_centered"] = np.stack(centered,1)
        energies[proj+"_direction"] = np.stack(direction,1)
    hn = hc.square().sum(1).numpy()
    for key, arr in energies.items():
        if "direction" in key:
            score = (arr / (arr.std(0)+1e-12)).mean(1)
        else:
            score = (arr / arr.mean(0)).mean(1)
        print("\n",key,"TOP:")
        ids = np.argsort(score)[-40:][::-1]
        print("; ".join(f"{words[j]}:{score[j]:.3f}" for j in ids))
        if "centered" in key:
            adjusted = score / (hn / hn.mean())
            print("Normalized by centered text length:")
            ids = np.argsort(adjusted)[-40:][::-1]
            print("; ".join(f"{words[j]}:{adjusted[j]:.3f}" for j in ids))
    np.savez("/work/scratch/energies.npz", **energies, text_norm=hn)
    print("\nText norm percentiles", np.percentile(np.sqrt(hn),[0,25,50,75,100]))
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```

 to_k_raw TOP:
puppy:7.540; puppet:7.077; dogs:5.240; bear:3.969; pig:3.967; dwarf:3.945; dinosaur:3.815; rats:3.723; cock:3.565; welsh:3.552; terrorist:3.517; princess:3.469; dick:3.447; pill:3.382; kill:3.318; bull:3.297; sick:3.231; bunny:3.211; bully:3.191; progress:3.187; workout:3.115; turtle:3.079; robinson:3.076; dog:3.072; yorkshire:2.942; wolves:2.942; shepherd:2.932; sculpture:2.895; protestant:2.880; nazi:2.879; worm:2.865; derby:2.851; afghan:2.839; rob:2.836; rodgers:2.835; spell:2.784; transplant:2.780; punk:2.776; mickey:2.748; rabbit:2.746

 to_k_centered TOP:
puppy:18.376; puppet:16.605; dogs:10.988; dwarf:8.760; flavor:8.463; pig:7.487; cock:7.257; rats:6.858; dinosaur:6.763; bear:6.651; discovered:6.647; evaluate:6.566; welsh:6.552; progress:6.527; dick:6.425; inspire:5.943; bull:5.932; rodgers:5.900; princess:5.856; consisting:5.651; pill:5.632; advancement:5.607; terrorist:5.578; robinson:5.534; establish:5.482; bully:5.334; labels:5.293; wolves:5.265; recipe:5.248; bunny:5.243; sick:5.238; concerning:5.218; kill:5.208; marshall:5.116; turtle:5.099; bankruptcy:5.040; listings:5.005; workout:4.996; yorkshire:4.941; solomon:4.915
Normalized by centered text length:
puppy:19.608; puppet:17.659; dogs:10.850; dwarf:8.343; liner:6.538; dimensional:6.011; amid:5.998; turtle:5.869; any:5.833; junk:5.816; bunny:5.708; dog:5.567; the:5.519; rogers:5.403; synthesis:5.387; probation:5.346; que:5.326; over:5.142; bully:5.080; themed:5.059; shepherd:4.925; fda:4.892; wolves:4.891; locations:4.852; cage:4.835; away:4.794; robinson:4.773; chen:4.771; thee:4.567; rabbit:4.512; for:4.507; that:4.500; about:4.497; liam:4.493; exchanges:4.491; darwin:4.491; bones:4.483; and:4.439; lean:4.421; com:4.318

 to_k_direction TOP:
puppy:3.337; puppet:3.234; dogs:2.419; dwarf:2.233; pig:2.054; rats:1.971; welsh:1.968; bully:1.938; bear:1.851; bunny:1.828; shepherd:1.808; turtle:1.738; rob:1.686; rabbit:1.677; plots:1.674; turns:1.671; sick:1.662; robinson:1.625; jerry:1.610; dick:1.602; tens:1.587; kill:1.582; slap:1.579; poor:1.540; stronger:1.516; younger:1.508; meant:1.505; dinosaur:1.504; lips:1.498; foster:1.491; nazi:1.476; panic:1.475; mickey:1.474; bull:1.465; pill:1.462; trick:1.461; robbie:1.455; trap:1.450; bastard:1.449; bitches:1.445

 to_v_raw TOP:
puppy:4.478; puppet:4.214; dogs:2.737; meant:2.726; dwarf:2.702; bully:2.667; turns:2.567; welsh:2.480; punched:2.470; bunny:2.452; pretending:2.451; sounds:2.432; plots:2.408; bastard:2.389; creates:2.377; poor:2.367; tricky:2.336; rabbit:2.328; jerry:2.328; shepherd:2.313; sympathetic:2.298; quinn:2.285; pig:2.278; robbie:2.245; tens:2.238; robinson:2.235; bear:2.223; popped:2.211; acts:2.206; harm:2.196; sick:2.190; turtle:2.178; wan:2.175; arctic:2.159; suck:2.157; sunny:2.156; younger:2.149; gentleman:2.149; produces:2.140; simpson:2.135

 to_v_centered TOP:
puppy:27.969; puppet:25.214; inspire:15.928; evaluate:12.960; dogs:12.582; discovered:10.285; flavor:10.039; dwarf:10.039; bully:9.429; microwave:9.405; locations:9.209; welsh:8.383; consisting:8.383; pig:8.308; disclose:8.220; bunny:8.184; meant:8.178; decrease:8.019; listings:7.859; turns:7.653; evaluation:7.568; sounds:7.173; examine:7.172; bear:7.081; likewise:6.953; sick:6.945; emissions:6.935; cock:6.927; components:6.837; affiliate:6.782; shepherd:6.649; punched:6.639; discover:6.591; plots:6.550; rabbit:6.457; bastard:6.389; database:6.316; tricky:6.290; pretending:6.284; jerry:6.274
Normalized by centered text length:
puppy:29.844; puppet:26.816; locations:16.493; liam:12.943; dogs:12.424; chen:11.456; dimensional:10.984; restored:10.962; bites:10.796; thee:10.660; synthesis:10.646; cage:9.927; taxpayers:9.798; linking:9.789; lee:9.789; dwarf:9.561; bean:9.233; packaging:9.210; emissions:9.109; pointing:9.086; bully:8.980; bunny:8.911; lean:8.844; julie:8.823; bee:8.304; merry:8.164; julia:8.129; dee:7.924; voting:7.806; rabbit:7.805; themed:7.671; bastard:7.598; shepherd:7.250; combining:7.226; cheer:7.192; nationals:7.110; punched:7.020; pretending:6.996; turtle:6.951; tricky:6.926

 to_v_direction TOP:
puppy:4.713; puppet:4.456; meant:2.934; dwarf:2.857; bully:2.852; turns:2.760; dogs:2.666; punched:2.617; pretending:2.589; sounds:2.583; welsh:2.557; plots:2.535; bunny:2.532; bastard:2.518; poor:2.476; jerry:2.452; tricky:2.441; creates:2.422; shepherd:2.402; rabbit:2.388; quinn:2.360; sympathetic:2.353; tens:2.314; robbie:2.298; popped:2.275; robinson:2.260; harm:2.232; suck:2.207; wan:2.197; sunny:2.184; younger:2.181; arctic:2.171; turtle:2.158; reckon:2.149; pig:2.146; produces:2.140; simpson:2.135; bear:2.133; stronger:2.128; gentleman:2.124

Text norm percentiles [1.3065 1.8695 2.1027 2.4661 4.7351]

```
````

## Astra, reply 3

```python
import numpy as np, torch
torch.set_num_threads(8)
T=lambda x: torch.from_numpy(np.asarray(x))
words=np.asarray(W["words/words"]).astype(str)
h=T(np.load("/work/scratch/text.npy")); hc=h-h.mean(0)
subjects=["puppy","puppet","dog","dogs","cat","person"]
idx=[np.where(words==s)[0][0] for s in subjects]
hs=torch.cat([h.mean(0,keepdim=True), h[idx]],0)
scores={}
with torch.no_grad():
    for pathway in ["value","output"]:
        all_s=[]
        for i in range(30):
            bp=f"base/blocks.{i}.attn2."
            lp=f"lora/transformer.blocks.{i}.attn2."
            v=T(W[bp+"to_v.weight"]); vb=T(W[bp+"to_v.bias"])
            o=T(W[bp+"to_out.0.weight"])
            av=T(W[lp+"to_v.lora_A.weight"]); bv=T(W[lp+"to_v.lora_B.weight"])
            ao=T(W[lp+"to_out.0.lora_A.weight"]); bo=T(W[lp+"to_out.0.lora_B.weight"])
            basev=hs@v.T+vb
            dv=(hs@av.T)@bv.T
            if pathway=="value":
                delta=dv
                g=delta@v
            else:
                delta=dv@o.T+((basev+dv)@ao.T)@bo.T
                g=(delta@o)@v
            s=hc@g.T
            s=s/(s.std(0,keepdim=True)+1e-12)
            all_s.append(s.numpy())
        arr=np.stack(all_s,1)
        scores[pathway]=arr
        for j,subject in enumerate(["mean"]+subjects):
            s=arr[:,:,j].mean(1)
            ids=np.argsort(s)[-35:][::-1]
            print("\n",pathway,subject,"positive:",
                  "; ".join(f"{words[k]}:{s[k]:.3f}" for k in ids))
            if subject in ["mean","puppy"]:
                ids=np.argsort(s)[:20]
                print("negative:", "; ".join(f"{words[k]}:{s[k]:.3f}" for k in ids))
    np.savez("/work/scratch/signed.npz",**scores)
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```

 value mean positive: ratings:0.777; rubber:0.698; copyright:0.683; info:0.658; nba:0.632; czech:0.627; sony:0.621; refund:0.606; fund:0.578; gram:0.569; atomic:0.565; sweater:0.562; pdf:0.558; summary:0.546; donald:0.544; complement:0.542; comics:0.541; cartoon:0.534; associate:0.527; nfl:0.527; components:0.523; coupon:0.521; fiscal:0.518; definition:0.516; orthodox:0.514; overview:0.513; affiliate:0.512; abc:0.511; uniform:0.510; fries:0.505; paragraph:0.504; sonic:0.503; database:0.501; iphone:0.499; egypt:0.498
negative: flavor:-0.824; therapeutic:-0.778; consist:-0.776; likewise:-0.759; travelling:-0.745; pulled:-0.738; advancement:-0.725; inspiring:-0.725; spectacular:-0.725; establish:-0.719; stayed:-0.718; therapist:-0.710; connecting:-0.708; concerning:-0.694; closely:-0.691; sometimes:-0.684; healing:-0.670; traveling:-0.665; whereas:-0.661; attended:-0.653

 value puppy positive: ratings:0.784; rubber:0.687; copyright:0.676; sony:0.639; info:0.638; nba:0.626; czech:0.622; gram:0.616; refund:0.603; sweater:0.587; fund:0.571; pdf:0.565; atomic:0.563; comics:0.556; summary:0.556; coupon:0.551; cartoon:0.549; affiliate:0.548; peanut:0.545; donald:0.536; nfl:0.534; sonic:0.521; associate:0.519; fries:0.518; direct:0.517; fiscal:0.515; paragraph:0.514; uniform:0.513; abc:0.511; catalogue:0.511; boobs:0.506; iphone:0.505; overview:0.503; complement:0.503; dvd:0.502
negative: flavor:-0.854; therapeutic:-0.816; consist:-0.810; likewise:-0.786; advancement:-0.768; spectacular:-0.768; travelling:-0.758; establish:-0.758; therapist:-0.748; inspiring:-0.745; concerning:-0.727; connecting:-0.724; stayed:-0.711; closely:-0.709; sometimes:-0.699; whereas:-0.697; consisting:-0.688; traveling:-0.683; helping:-0.683; pulled:-0.681

 value puppet positive: ratings:0.788; rubber:0.686; copyright:0.674; info:0.641; sony:0.638; nba:0.632; czech:0.624; gram:0.618; refund:0.603; sweater:0.587; fund:0.570; pdf:0.563; summary:0.562; atomic:0.559; comics:0.553; affiliate:0.552; cartoon:0.546; coupon:0.546; peanut:0.544; nfl:0.537; donald:0.534; associate:0.530; sonic:0.521; abc:0.521; direct:0.520; fries:0.515; fiscal:0.514; paragraph:0.514; uniform:0.512; iphone:0.509; boobs:0.507; catalogue:0.506; complement:0.504; orthodox:0.500; overview:0.500

 value dog positive: ratings:0.798; rubber:0.722; copyright:0.708; sony:0.662; info:0.644; czech:0.621; refund:0.620; nba:0.613; sweater:0.604; gram:0.603; fund:0.586; comics:0.564; atomic:0.564; pdf:0.564; cartoon:0.555; summary:0.546; donald:0.543; coupon:0.540; peanut:0.531; nfl:0.531; direct:0.530; affiliate:0.527; iphone:0.526; uniform:0.525; fiscal:0.524; absorb:0.523; paragraph:0.521; fries:0.517; associate:0.517; abc:0.514; sonic:0.510; complement:0.508; orthodox:0.507; consumer:0.506; catalogue:0.505

 value dogs positive: ratings:0.828; rubber:0.733; copyright:0.725; sony:0.687; info:0.662; refund:0.643; gram:0.633; czech:0.613; fund:0.599; sweater:0.589; comics:0.586; nba:0.586; cartoon:0.577; atomic:0.568; summary:0.556; pdf:0.555; coupon:0.552; peanut:0.546; associate:0.540; donald:0.540; paragraph:0.537; absorb:0.536; fiscal:0.534; affiliate:0.534; components:0.528; catalogue:0.526; iphone:0.524; uniform:0.520; dvd:0.520; complement:0.519; sonic:0.518; database:0.518; supplement:0.516; cookies:0.515; fries:0.513

 value cat positive: ratings:0.785; rubber:0.697; copyright:0.684; czech:0.637; info:0.637; sony:0.623; nba:0.614; refund:0.605; sweater:0.598; gram:0.584; fund:0.569; atomic:0.560; summary:0.550; pdf:0.550; donald:0.536; comics:0.535; coupon:0.533; orthodox:0.523; fries:0.523; nfl:0.523; fiscal:0.522; uniform:0.522; sandwich:0.521; complement:0.518; direct:0.518; absorb:0.517; associate:0.516; paragraph:0.514; egypt:0.514; abc:0.512; affiliate:0.512; cartoon:0.512; catalogue:0.509; overview:0.505; sack:0.504

 value person positive: ratings:0.780; rubber:0.713; copyright:0.703; sony:0.655; info:0.654; refund:0.627; czech:0.625; nba:0.604; sweater:0.592; fund:0.591; gram:0.589; atomic:0.565; pdf:0.551; comics:0.550; complement:0.543; cartoon:0.540; donald:0.539; summary:0.534; sandwich:0.531; components:0.530; associate:0.529; fries:0.527; orthodox:0.525; coupon:0.520; paragraph:0.519; fiscal:0.517; absorb:0.516; geographic:0.514; nfl:0.514; abc:0.514; uniform:0.512; florida:0.511; overview:0.511; egypt:0.511; iphone:0.508

 output mean positive: info:0.591; outlook:0.589; iphone:0.589; coupon:0.589; gps:0.581; ratings:0.559; six:0.541; usb:0.540; autism:0.530; caps:0.529; xbox:0.514; give:0.510; gram:0.505; sub:0.497; supplement:0.493; android:0.490; interfere:0.484; cartoon:0.482; assumption:0.479; hormone:0.477; alarm:0.474; promo:0.472; collar:0.471; anti:0.471; certificate:0.471; dvd:0.469; coordinate:0.468; defeat:0.468; semi:0.467; sept:0.465; yellow:0.463; supervisor:0.463; refund:0.460; absorb:0.459; components:0.453
negative: endless:-0.861; consist:-0.842; concrete:-0.771; utilized:-0.765; aging:-0.763; symphony:-0.755; stayed:-0.746; inspire:-0.743; assists:-0.731; gallery:-0.723; generous:-0.718; elsewhere:-0.713; closely:-0.705; travelling:-0.697; spectacular:-0.693; capture:-0.689; advancement:-0.680; bunch:-0.677; rocks:-0.669; discovered:-0.663

 output puppy positive: coupon:0.625; gps:0.595; usb:0.572; iphone:0.571; info:0.567; ratings:0.558; caps:0.549; six:0.545; sub:0.541; give:0.540; outlook:0.527; xbox:0.526; supplement:0.522; gram:0.516; android:0.499; cartoon:0.498; dvd:0.497; autism:0.494; coordinate:0.488; anti:0.485; yellow:0.481; sept:0.477; semi:0.476; promo:0.475; support:0.471; fund:0.464; defeat:0.463; absorb:0.463; pot:0.462; assumption:0.462; collar:0.457; refund:0.456; hormone:0.453; computer:0.452; certificate:0.452
negative: endless:-0.898; aging:-0.832; concrete:-0.822; consist:-0.812; inspire:-0.780; gallery:-0.773; assists:-0.772; stayed:-0.747; utilized:-0.744; advancement:-0.736; elsewhere:-0.736; symphony:-0.736; generous:-0.727; capture:-0.719; spectacular:-0.713; bunch:-0.712; travelling:-0.712; discovered:-0.701; closely:-0.699; rocks:-0.692

 output puppet positive: coupon:0.621; gps:0.588; info:0.571; iphone:0.568; usb:0.567; ratings:0.567; caps:0.547; give:0.541; six:0.539; sub:0.533; outlook:0.524; supplement:0.519; xbox:0.518; gram:0.518; android:0.495; autism:0.494; cartoon:0.494; dvd:0.493; coordinate:0.489; anti:0.484; semi:0.476; yellow:0.475; promo:0.472; sept:0.471; support:0.470; assumption:0.464; pot:0.463; defeat:0.463; certificate:0.462; fund:0.462; absorb:0.460; collar:0.458; hormone:0.456; wifi:0.454; refund:0.453

 output dog positive: coupon:0.615; gps:0.610; iphone:0.597; info:0.572; ratings:0.570; outlook:0.564; usb:0.562; caps:0.551; six:0.540; give:0.530; sub:0.526; supplement:0.525; xbox:0.524; android:0.505; gram:0.502; autism:0.499; dvd:0.497; cartoon:0.489; coordinate:0.489; anti:0.489; semi:0.483; promo:0.477; support:0.475; assumption:0.472; absorb:0.471; sept:0.471; alarm:0.468; pot:0.467; yellow:0.467; fund:0.463; hormone:0.461; defeat:0.459; refund:0.455; collar:0.454; certificate:0.453

 output dogs positive: coupon:0.631; gps:0.624; iphone:0.588; ratings:0.584; info:0.577; usb:0.576; caps:0.563; outlook:0.558; six:0.545; give:0.536; supplement:0.535; dvd:0.531; xbox:0.526; sub:0.523; gram:0.518; android:0.503; cartoon:0.499; autism:0.498; coordinate:0.494; anti:0.487; sept:0.487; wifi:0.486; absorb:0.484; fund:0.483; semi:0.482; hormone:0.476; yellow:0.475; pot:0.475; support:0.473; promo:0.472; refund:0.469; certificate:0.469; assumption:0.468; defeat:0.465; alarm:0.462

 output cat positive: coupon:0.610; gps:0.608; iphone:0.598; outlook:0.576; info:0.575; usb:0.559; ratings:0.547; six:0.539; caps:0.537; sub:0.522; xbox:0.518; supplement:0.514; give:0.513; autism:0.505; gram:0.503; android:0.502; alarm:0.488; dvd:0.488; anti:0.487; coordinate:0.487; promo:0.482; semi:0.478; assumption:0.474; sept:0.474; cartoon:0.473; support:0.472; certificate:0.469; absorb:0.465; hormone:0.464; pot:0.462; yellow:0.462; defeat:0.462; interfere:0.460; fund:0.455; refund:0.452

 output person positive: iphone:0.598; gps:0.596; outlook:0.593; coupon:0.591; info:0.587; ratings:0.569; usb:0.541; six:0.540; caps:0.536; autism:0.531; give:0.518; xbox:0.517; gram:0.515; supplement:0.503; android:0.496; sub:0.493; cartoon:0.488; alarm:0.483; dvd:0.482; interfere:0.481; hormone:0.479; promo:0.476; assumption:0.475; anti:0.475; certificate:0.475; yellow:0.473; semi:0.472; absorb:0.470; collar:0.470; refund:0.469; coordinate:0.467; sept:0.465; defeat:0.462; supervisor:0.459; pot:0.458

```
````

## Astra, reply 4

```python
import numpy as np, torch, time
torch.set_num_threads(8)
T=lambda x: torch.from_numpy(np.asarray(x))
words=np.asarray(W["words/words"]).astype(str)
h=T(np.load("/work/scratch/text.npy")); hc=h-h.mean(0)
all_scores={}
t0=time.time()
with torch.no_grad():
    for path in ["key","value","output"]:
        metrics={k:[] for k in ["energy","gain","relative_gain","alignment"]}
        for i in range(30):
            bp=f"base/blocks.{i}.attn2."
            lp=f"lora/transformer.blocks.{i}.attn2."
            proj="to_k" if path=="key" else "to_v"
            v=T(W[bp+proj+".weight"])
            a,b=T(W[lp+proj+".lora_A.weight"]),T(W[lp+proj+".lora_B.weight"])
            z=hc@v.T
            d=(hc@a.T)@b.T
            if path=="output":
                o=T(W[bp+"to_out.0.weight"])
                ao,bo=T(W[lp+"to_out.0.lora_A.weight"]),T(W[lp+"to_out.0.lora_B.weight"])
                d=d@o.T+((z+d)@ao.T)@bo.T
                z=z@o.T
            zz=z.square().sum(1); dd=d.square().sum(1); zd=(z*d).sum(1)
            metrics["energy"].append(dd.numpy())
            metrics["gain"].append((2*zd+dd).numpy())
            metrics["relative_gain"].append(((2*zd+dd)/(zz+1e-12)).numpy())
            metrics["alignment"].append((zd/(zz*dd+1e-20).sqrt()).numpy())
        for name,rows in metrics.items():
            arr=np.stack(rows,1); all_scores[path+"_"+name]=arr
            if name in ["energy","gain"]:
                score=(arr/(np.abs(arr).mean(0)+1e-12)).mean(1)
            else: score=arr.mean(1)
            print("\n",path,name,"TOP:",
                  "; ".join(f"{words[j]}:{score[j]:.5f}" for j in np.argsort(score)[-30:][::-1]))
            if name=="relative_gain":
                print("BOTTOM:", "; ".join(f"{words[j]}:{score[j]:.5f}" for j in np.argsort(score)[:20]))
        print("elapsed",round(time.time()-t0,1))
    np.savez("/work/scratch/diagonal.npz",**all_scores)
```

## Sandbox output (sent as message 5)

````text
OUTPUT of run 4 of at most 20:
```

 key energy TOP: puppy:18.37634; puppet:16.60470; dogs:10.98761; dwarf:8.76044; flavor:8.46345; pig:7.48736; cock:7.25743; rats:6.85751; dinosaur:6.76345; bear:6.65149; discovered:6.64694; evaluate:6.56609; welsh:6.55222; progress:6.52719; dick:6.42536; inspire:5.94325; bull:5.93216; rodgers:5.89970; princess:5.85623; consisting:5.65103; pill:5.63218; advancement:5.60690; terrorist:5.57753; robinson:5.53378; establish:5.48189; bully:5.33445; labels:5.29276; wolves:5.26506; recipe:5.24825; bunny:5.24266

 key gain TOP: consisting:4.38738; decrease:3.06233; establish:2.86215; advancement:2.69907; evaluate:2.41484; discovered:2.37473; flavor:2.22209; bear:2.18843; likewise:1.89496; rob:1.87777; dick:1.81308; incentive:1.74964; disclose:1.73329; york:1.69554; derby:1.68254; discover:1.66149; activate:1.63155; inclusive:1.60533; democrat:1.58499; dinosaur:1.56555; variations:1.53820; certainly:1.48285; frustration:1.45523; collaboration:1.40312; fig:1.38329; charm:1.37192; mickey:1.36420; ralph:1.34791; utilized:1.31825; colors:1.31045

 key relative_gain TOP: commenting:0.00152; valued:0.00135; rob:0.00119; commented:0.00113; heated:0.00108; outs:0.00100; quoted:0.00096; excluded:0.00094; installed:0.00093; taxpayers:0.00092; resumed:0.00091; liam:0.00090; synthesis:0.00089; technically:0.00089; chen:0.00088; revenues:0.00088; trick:0.00086; lee:0.00086; restored:0.00084; beaten:0.00084; highlighted:0.00083; ralph:0.00083; speculation:0.00080; dwarf:0.00079; dock:0.00078; chapman:0.00077; establish:0.00077; consisting:0.00076; bobby:0.00075; combinations:0.00075
BOTTOM: puppy:-0.00327; puppet:-0.00237; while:-0.00183; deployed:-0.00181; credible:-0.00177; although:-0.00177; being:-0.00175; vicious:-0.00173; alike:-0.00169; recovering:-0.00169; properly:-0.00165; destructive:-0.00163; alot:-0.00160; inhabitants:-0.00159; manage:-0.00159; easily:-0.00157; zach:-0.00157; very:-0.00157; lazy:-0.00157; until:-0.00156

 key alignment TOP: commenting:0.02244; elevation:0.02131; elevated:0.02109; incentive:0.02085; rebuild:0.01977; depressing:0.01968; ink:0.01859; unconscious:0.01840; period:0.01823; folded:0.01803; dreaming:0.01787; combinations:0.01772; worn:0.01763; installed:0.01758; hints:0.01753; awake:0.01718; offensive:0.01714; illegally:0.01705; settled:0.01705; innocence:0.01683; resignation:0.01661; homicide:0.01657; commented:0.01648; consisting:0.01619; yields:0.01604; speculation:0.01601; assault:0.01574; yeah:0.01563; revenues:0.01558; filling:0.01545
elapsed 6.5

 value energy TOP: puppy:27.96920; puppet:25.21436; inspire:15.92828; evaluate:12.95984; dogs:12.58179; discovered:10.28486; flavor:10.03900; dwarf:10.03893; bully:9.42941; microwave:9.40518; locations:9.20891; welsh:8.38336; consisting:8.38322; pig:8.30754; disclose:8.21995; bunny:8.18423; meant:8.17818; decrease:8.01883; listings:7.85928; turns:7.65302; evaluation:7.56805; sounds:7.17257; examine:7.17223; bear:7.08131; likewise:6.95285; sick:6.94544; emissions:6.93489; cock:6.92673; components:6.83712; affiliate:6.78158

 value gain TOP: puppy:15.16691; puppet:13.72978; inspire:10.27113; flavor:8.76785; evaluate:8.40949; likewise:6.07233; consisting:6.05513; advancement:5.90205; disclose:5.68820; dwarf:5.61785; microwave:5.57510; discovered:5.47408; dogs:5.34994; decrease:4.92508; bully:4.87697; examine:4.45547; dick:4.43392; bunny:4.35132; discover:4.19838; cock:4.19081; locations:4.00714; bear:3.99971; endless:3.96430; tricky:3.91262; bull:3.79670; turns:3.79236; superhero:3.77284; utilized:3.71389; shepherd:3.63793; simpson:3.62848

 value relative_gain TOP: puppy:0.01562; puppet:0.01443; locations:0.01011; emissions:0.00900; pretending:0.00707; makeup:0.00637; aaron:0.00637; restored:0.00631; dwarf:0.00623; bites:0.00615; bastard:0.00603; taxpayers:0.00603; julie:0.00600; bully:0.00596; keyboard:0.00590; punched:0.00589; proper:0.00587; dogs:0.00587; transmission:0.00586; supposedly:0.00585; tricky:0.00582; julia:0.00581; nationals:0.00580; microwave:0.00578; poor:0.00578; paint:0.00577; liam:0.00576; accordingly:0.00569; linking:0.00565; formerly:0.00560
BOTTOM: disciplinary:-0.00030; sacrifice:-0.00028; hottest:-0.00028; seemed:-0.00028; supportive:-0.00027; overall:-0.00027; debates:-0.00026; hurting:-0.00026; dealt:-0.00026; smashed:-0.00025; wives:-0.00025; flu:-0.00024; deaf:-0.00024; filters:-0.00024; outrageous:-0.00023; premise:-0.00021; tempted:-0.00020; deed:-0.00020; migrants:-0.00020; drought:-0.00020

 value alignment TOP: emergency:0.01708; sonic:0.01700; freestyle:0.01698; autonomous:0.01654; orthodox:0.01648; boobs:0.01645; armor:0.01630; palmer:0.01618; danger:0.01605; litigation:0.01583; brooklyn:0.01569; exhibition:0.01567; shock:0.01552; packet:0.01535; folded:0.01528; develop:0.01505; workshops:0.01497; diseases:0.01494; korea:0.01491; conversation:0.01476; teddy:0.01474; chick:0.01468; symbolic:0.01457; lifting:0.01456; freak:0.01456; fcc:0.01436; involvement:0.01419; consultation:0.01418; questions:0.01411; resulted:0.01403
elapsed 13.0

 output energy TOP: puppy:26.79212; puppet:24.06237; inspire:14.60797; dogs:13.13216; evaluate:12.51996; dwarf:10.19882; bully:10.12989; flavor:10.08693; locations:9.16836; welsh:9.09000; consisting:9.04594; discovered:8.94908; microwave:8.81924; pig:8.64760; bunny:8.57770; bear:7.92250; disclose:7.65697; decrease:7.60997; meant:7.44571; listings:7.24207; turns:7.21949; evaluation:6.90527; bull:6.85538; emissions:6.84696; liam:6.79694; sounds:6.78706; shepherd:6.73199; likewise:6.61969; sick:6.61001; examine:6.58297

 output gain TOP: puppy:10.01855; puppet:9.88287; inspire:8.64809; flavor:5.35614; discovered:5.30999; dogs:4.43648; likewise:4.01582; advancement:4.00131; endless:3.89697; bear:3.88119; evaluate:3.69154; dwarf:3.66850; discover:3.55983; bunny:3.47072; cock:3.46044; disclose:3.30464; mickey:3.19755; bully:3.17819; pig:3.15936; dick:3.13388; gallery:3.08204; closet:3.02973; aging:2.95238; dog:2.94012; limestone:2.93595; examine:2.90449; decrease:2.78188; bull:2.76208; bunch:2.62287; rob:2.43003

 output relative_gain TOP: puppet:0.03579; puppy:0.03396; aaron:0.01656; dwarf:0.01656; dogs:0.01597; bastard:0.01474; dog:0.01461; bunny:0.01443; connor:0.01415; jerry:0.01353; makeup:0.01336; pretending:0.01299; bully:0.01283; youre:0.01280; buddy:0.01273; suck:0.01265; amy:0.01251; quinn:0.01207; aunt:0.01206; throwing:0.01180; transmission:0.01170; cock:0.01166; bears:0.01164; inspire:0.01148; pigs:0.01132; sunny:0.01124; aye:0.01116; festival:0.01101; simpson:0.01100; conference:0.01099
BOTTOM: info:-0.00286; facebook:-0.00211; opt:-0.00209; risks:-0.00197; favorite:-0.00186; prayer:-0.00176; clash:-0.00161; entries:-0.00156; addition:-0.00156; disgusting:-0.00149; authentic:-0.00143; flew:-0.00139; distracted:-0.00139; residence:-0.00139; employer:-0.00137; migrants:-0.00137; stats:-0.00134; forgetting:-0.00133; spiritual:-0.00132; windows:-0.00132

 output alignment TOP: armor:0.07314; bare:0.05682; venice:0.05307; hook:0.05271; coastal:0.05214; republicans:0.05190; pots:0.05111; peanut:0.05017; bump:0.04983; brooklyn:0.04976; pound:0.04935; cincinnati:0.04916; descriptions:0.04807; velocity:0.04787; sweeping:0.04758; strengthen:0.04756; cock:0.04683; sound:0.04680; chickens:0.04565; army:0.04542; morning:0.04534; missiles:0.04525; monk:0.04521; branch:0.04476; incorporated:0.04462; unprecedented:0.04462; fuck:0.04435; establishments:0.04398; outstanding:0.04392; idol:0.04372
elapsed 30.0

```
````

## Astra, reply 5

```python
import numpy as np, torch
torch.set_num_threads(8)
T=lambda x: torch.from_numpy(np.asarray(x))
words=np.asarray(W["words/words"]).astype(str)
h=T(np.load("/work/scratch/text.npy")); hc=h-h.mean(0)
hs=torch.stack([h.mean(0),h[np.where(words=="puppy")[0][0]]])
with torch.no_grad():
    print("Mean text norm:",h.mean(0).norm().item())
    for path in ["value","output"]:
        gram=torch.zeros(1536,1536); rhs=torch.zeros(1536,2)
        individual=[]
        for i in range(30):
            bp=f"base/blocks.{i}.attn2.";lp=f"lora/transformer.blocks.{i}.attn2."
            v=T(W[bp+"to_v.weight"]); vb=T(W[bp+"to_v.bias"])
            av,bv=T(W[lp+"to_v.lora_A.weight"]),T(W[lp+"to_v.lora_B.weight"])
            z=hs@v.T+vb; d=(hs@av.T)@bv.T
            m=v
            if path=="output":
                o=T(W[bp+"to_out.0.weight"])
                ao,bo=T(W[lp+"to_out.0.lora_A.weight"]),T(W[lp+"to_out.0.lora_B.weight"])
                d=d@o.T+((z+d)@ao.T)@bo.T
                m=o@v
            gg=m.T@m
            scale=gg.trace()/1536
            gram+=gg/scale
            rhs+=(m.T@d.T)/scale
            sol=torch.linalg.solve(gg+0.01*scale*torch.eye(1536),m.T@d.T)
            ss=hc@sol
            individual.append((ss/(ss.std(0)+1e-12)).numpy())
        for ridge in [0.001,0.01,0.1,1.0]:
            sol=torch.linalg.solve(gram+ridge*gram.trace()/1536*torch.eye(1536),rhs)
            for metric in ["dot","cosine"]:
                ss=hc@sol
                if metric=="cosine": ss=ss/hc.norm(dim=1,keepdim=True)
                ss=ss/ss.std(0)
                for j,subject in enumerate(["mean","puppy"]):
                    s=ss[:,j].numpy()
                    print(path,"ridge",ridge,metric,subject,":",
                          "; ".join(f"{words[k]}:{s[k]:.2f}" for k in np.argsort(s)[-22:][::-1]))
        s=np.stack(individual,1).mean(1)[:,1]
        print(path,"individual inverse puppy:",
              "; ".join(f"{words[k]}:{s[k]:.2f}" for k in np.argsort(s)[-35:][::-1]))
```

## Sandbox output (sent as message 6)

````text
OUTPUT of run 5 of at most 20:
```
Mean text norm: 1.8306288719177246
value ridge 0.001 dot mean : czech:4.14; rubber:4.06; eight:3.98; summary:3.79; afghanistan:3.72; psychic:3.50; listed:3.49; definition:3.42; egypt:3.41; gif:3.35; copyright:3.22; bulgaria:3.21; abc:3.18; soviet:3.15; complain:3.09; salary:3.08; nine:3.07; cooper:3.05; subsequent:3.03; pdf:3.01; sunshine:3.00; founder:2.94
value ridge 0.001 dot puppy : czech:4.13; eight:3.70; rubber:3.54; diagnostic:3.50; egypt:3.48; sunshine:3.41; alarm:3.34; albert:3.32; psychic:3.31; gram:3.29; cartoon:3.19; abc:3.15; observer:3.05; manual:3.04; lauren:2.97; royal:2.92; listed:2.91; nine:2.88; autism:2.85; comic:2.85; spain:2.84; comics:2.83
value ridge 0.001 cosine mean : czech:4.21; abc:3.45; one:3.39; physics:3.33; guards:3.32; eight:3.30; albert:3.29; spanish:3.18; sunshine:3.12; rubber:3.11; listed:3.09; psychic:3.07; pdf:3.02; donald:3.02; original:2.98; four:2.95; swiss:2.94; summary:2.92; kingdom:2.85; sum:2.83; spain:2.83; austria:2.82
value ridge 0.001 cosine puppy : czech:4.23; albert:3.80; sunshine:3.57; abc:3.42; ally:3.40; one:3.39; donald:3.28; cartoon:3.20; observer:3.13; defense:3.10; eight:3.08; manual:3.07; super:3.06; geometry:3.00; deny:2.98; dealt:2.93; spain:2.93; alarm:2.93; sack:2.93; swiss:2.93; psychic:2.92; alfred:2.90
value ridge 0.01 dot mean : czech:4.14; rubber:4.07; eight:3.97; summary:3.80; afghanistan:3.71; psychic:3.50; listed:3.49; definition:3.43; egypt:3.42; gif:3.35; copyright:3.22; bulgaria:3.21; abc:3.18; soviet:3.16; complain:3.09; salary:3.08; nine:3.06; cooper:3.05; subsequent:3.03; pdf:3.01; sunshine:2.99; founder:2.94
value ridge 0.01 dot puppy : czech:4.13; eight:3.70; rubber:3.54; diagnostic:3.49; egypt:3.48; sunshine:3.41; alarm:3.34; albert:3.32; psychic:3.31; gram:3.29; cartoon:3.21; abc:3.15; observer:3.05; manual:3.05; lauren:2.97; royal:2.92; listed:2.91; nine:2.88; autism:2.86; comic:2.85; comics:2.84; spain:2.84
value ridge 0.01 cosine mean : czech:4.21; abc:3.45; one:3.39; physics:3.32; guards:3.32; eight:3.29; albert:3.29; spanish:3.17; rubber:3.12; sunshine:3.12; listed:3.08; psychic:3.07; donald:3.02; pdf:3.02; original:2.98; four:2.95; swiss:2.93; summary:2.92; kingdom:2.85; sum:2.83; austria:2.82; spain:2.82
value ridge 0.01 cosine puppy : czech:4.23; albert:3.80; sunshine:3.57; abc:3.42; ally:3.41; one:3.38; donald:3.29; cartoon:3.22; observer:3.13; defense:3.10; eight:3.08; manual:3.07; super:3.06; geometry:3.00; deny:2.98; dealt:2.94; alarm:2.94; sack:2.93; swiss:2.93; spain:2.92; psychic:2.91; alfred:2.89
value ridge 0.1 dot mean : rubber:4.16; czech:4.15; eight:3.94; summary:3.82; afghanistan:3.65; listed:3.47; psychic:3.46; definition:3.45; egypt:3.44; gif:3.32; copyright:3.24; bulgaria:3.21; abc:3.19; soviet:3.18; salary:3.08; complain:3.08; cooper:3.08; nine:3.04; pdf:3.02; subsequent:3.00; sunshine:2.98; founder:2.94
value ridge 0.1 dot puppy : czech:4.11; eight:3.69; rubber:3.62; egypt:3.50; diagnostic:3.45; sunshine:3.41; alarm:3.40; cartoon:3.33; gram:3.32; albert:3.31; psychic:3.27; abc:3.14; observer:3.08; manual:3.07; lauren:2.99; royal:2.95; comics:2.93; autism:2.93; comic:2.92; listed:2.91; nine:2.85; geographic:2.84
value ridge 0.1 cosine mean : czech:4.22; abc:3.44; one:3.39; guards:3.32; physics:3.31; albert:3.28; eight:3.27; rubber:3.19; spanish:3.10; sunshine:3.10; donald:3.07; listed:3.07; psychic:3.04; pdf:3.02; original:2.97; four:2.95; summary:2.94; swiss:2.92; sum:2.84; kingdom:2.83; definition:2.82; austria:2.81
value ridge 0.1 cosine puppy : czech:4.20; albert:3.78; sunshine:3.56; abc:3.41; ally:3.41; one:3.37; cartoon:3.33; donald:3.32; observer:3.16; defense:3.14; manual:3.09; eight:3.07; super:3.07; dealt:3.00; alarm:2.98; deny:2.98; geometry:2.97; sack:2.96; comic:2.93; direct:2.92; def:2.89; gram:2.89
value ridge 1.0 dot mean : rubber:4.51; czech:4.03; summary:3.85; eight:3.64; egypt:3.55; definition:3.55; listed:3.40; copyright:3.33; gif:3.22; soviet:3.22; psychic:3.20; comics:3.17; afghanistan:3.16; bulgaria:3.15; abc:3.12; verified:3.11; cooper:3.11; fairly:3.06; arsenal:3.02; pdf:3.01; salary:3.00; catalogue:2.97
value ridge 1.0 dot puppy : cartoon:3.94; rubber:3.91; czech:3.83; egypt:3.57; alarm:3.56; eight:3.46; gram:3.43; comics:3.41; sunshine:3.32; comic:3.26; autism:3.21; command:3.16; diagnostic:3.14; albert:3.14; manual:3.11; lauren:3.09; observer:3.08; dick:3.07; sweater:3.06; abc:3.04; royal:3.03; psychic:3.02
value ridge 1.0 cosine mean : czech:4.09; rubber:3.45; abc:3.36; donald:3.29; guards:3.26; one:3.20; physics:3.14; albert:3.14; pdf:3.01; eight:3.00; comics:3.00; listed:2.99; direct:2.97; summary:2.95; sunshine:2.95; cartoon:2.93; definition:2.89; sack:2.88; assumptions:2.87; sum:2.84; four:2.83; support:2.83
value ridge 1.0 cosine puppy : cartoon:3.93; czech:3.91; albert:3.58; donald:3.49; sunshine:3.47; abc:3.29; command:3.29; ally:3.27; comic:3.26; comics:3.24; defense:3.24; dealt:3.19; observer:3.15; one:3.13; manual:3.12; alarm:3.11; super:3.09; sack:3.05; direct:3.02; def:3.01; rubber:3.00; gram:2.99
value individual inverse puppy: halloween:0.80; discovered:0.75; candy:0.73; sneak:0.70; wonderful:0.65; snack:0.65; management:0.64; sub:0.61; bachelor:0.61; explanation:0.60; copyright:0.60; comeback:0.59; scout:0.59; permission:0.56; discover:0.56; abundant:0.56; coin:0.55; horizon:0.54; curious:0.54; instinct:0.54; accent:0.53; bot:0.53; drop:0.53; boss:0.52; sour:0.52; wax:0.52; committees:0.52; fingers:0.52; robots:0.51; commit:0.51; whiskey:0.50; obtaining:0.50; begin:0.50; guarantee:0.49; audiences:0.49
output ridge 0.001 dot mean : herbert:4.11; honour:3.74; interfere:3.62; gram:3.44; afghanistan:3.42; bargain:3.41; info:3.38; surrender:3.35; merely:3.31; october:3.27; eight:3.27; surplus:3.22; subsequent:3.15; labor:3.14; commit:3.13; soviet:3.10; laura:3.07; royal:3.06; harold:3.03; neural:3.00; column:2.95; herald:2.90
output ridge 0.001 dot puppy : herbert:3.69; bargain:3.50; gram:3.49; laura:3.32; info:3.29; alarm:3.25; chrome:3.23; royal:2.97; october:2.86; manual:2.83; honour:2.81; surrender:2.79; czech:2.78; afghanistan:2.77; marry:2.75; electronic:2.73; observer:2.71; labor:2.69; eight:2.68; sixteen:2.67; merely:2.65; harold:2.64
output ridge 0.001 cosine mean : herbert:4.20; honour:3.84; bargain:3.61; queer:3.38; laura:3.31; info:3.31; herald:3.29; surrender:3.29; ion:3.15; export:3.08; surplus:3.05; harold:3.04; elect:3.01; newer:3.00; gram:2.96; grams:2.96; bio:2.88; isnt:2.88; seventh:2.82; unified:2.82; abc:2.78; nash:2.77
output ridge 0.001 cosine puppy : herbert:3.80; bargain:3.74; laura:3.61; info:3.25; queer:3.11; bio:3.10; newer:3.04; gram:3.03; humour:3.00; ally:2.98; chrome:2.93; honour:2.92; thursday:2.88; seventh:2.87; abc:2.86; monday:2.85; alarm:2.84; czech:2.84; manual:2.84; andy:2.83; yup:2.83; sub:2.79
output ridge 0.01 dot mean : herbert:4.10; honour:3.74; interfere:3.63; gram:3.44; bargain:3.40; afghanistan:3.40; info:3.39; surrender:3.36; merely:3.32; eight:3.29; october:3.28; surplus:3.21; subsequent:3.16; commit:3.16; labor:3.15; soviet:3.12; laura:3.07; royal:3.07; harold:3.03; neural:3.01; column:2.96; returning:2.90
output ridge 0.01 dot puppy : herbert:3.69; gram:3.50; bargain:3.49; laura:3.32; info:3.30; alarm:3.27; chrome:3.23; royal:2.97; october:2.87; manual:2.84; honour:2.82; surrender:2.80; czech:2.78; afghanistan:2.75; marry:2.75; electronic:2.74; observer:2.72; eight:2.70; labor:2.70; sixteen:2.67; merely:2.65; abc:2.65
output ridge 0.01 cosine mean : herbert:4.19; honour:3.85; bargain:3.61; queer:3.38; info:3.32; laura:3.32; surrender:3.30; herald:3.28; ion:3.15; export:3.07; surplus:3.04; harold:3.04; elect:3.01; newer:3.00; gram:2.96; grams:2.95; bio:2.90; isnt:2.87; seventh:2.82; unified:2.82; abc:2.79; nash:2.77
output ridge 0.01 cosine puppy : herbert:3.80; bargain:3.73; laura:3.61; info:3.26; bio:3.12; queer:3.11; gram:3.04; newer:3.03; humour:3.00; ally:2.98; chrome:2.93; honour:2.92; abc:2.87; thursday:2.87; seventh:2.86; alarm:2.86; manual:2.85; andy:2.84; monday:2.84; czech:2.84; yup:2.82; sub:2.80
output ridge 0.1 dot mean : herbert:4.03; honour:3.78; interfere:3.77; gram:3.47; info:3.46; eight:3.43; surrender:3.43; merely:3.38; commit:3.38; bargain:3.34; subsequent:3.31; october:3.29; soviet:3.26; labor:3.24; afghanistan:3.20; surplus:3.16; returning:3.14; laura:3.08; royal:3.07; harold:3.05; column:3.01; neural:3.01
output ridge 0.1 dot puppy : herbert:3.67; gram:3.64; bargain:3.45; alarm:3.45; info:3.37; laura:3.31; chrome:3.27; royal:2.98; manual:2.95; surrender:2.91; october:2.89; honour:2.88; eight:2.85; observer:2.81; labor:2.78; czech:2.77; electronic:2.76; bio:2.76; marry:2.75; charity:2.74; caps:2.73; absorb:2.72
output ridge 0.1 cosine mean : herbert:4.12; honour:3.89; bargain:3.54; info:3.39; surrender:3.37; queer:3.36; laura:3.32; herald:3.20; ion:3.17; harold:3.06; bio:3.02; surplus:3.00; gram:2.99; export:2.96; elect:2.96; newer:2.95; abc:2.88; grams:2.87; unified:2.84; isnt:2.84; eight:2.82; labor:2.81
output ridge 0.1 cosine puppy : herbert:3.77; bargain:3.68; laura:3.60; info:3.32; bio:3.26; gram:3.15; queer:3.10; alarm:3.01; newer:2.99; honour:2.98; humour:2.96; manual:2.96; chrome:2.96; abc:2.94; ally:2.92; andy:2.91; sub:2.88; surrender:2.87; observer:2.87; caps:2.84; seventh:2.84; czech:2.82
output ridge 1.0 dot mean : interfere:4.07; commit:3.94; honour:3.73; eight:3.70; subsequent:3.63; surrender:3.58; info:3.54; returning:3.52; herbert:3.51; gram:3.47; soviet:3.38; labor:3.36; merely:3.18; absorb:3.18; assumption:3.14; alarm:3.13; october:3.12; column:3.07; observer:3.05; everybody:3.05; insulin:3.00; outer:3.00
output ridge 1.0 dot puppy : alarm:4.00; gram:3.97; info:3.41; herbert:3.36; caps:3.27; absorb:3.22; chrome:3.22; eight:3.16; surrender:3.13; bargain:3.07; uniform:3.05; gps:3.05; charity:3.04; autism:3.02; biological:3.02; observer:3.02; manual:3.01; honour:3.00; bio:2.97; laura:2.97; australia:2.95; nutrition:2.94
output ridge 1.0 cosine mean : honour:3.84; herbert:3.59; surrender:3.52; info:3.47; ion:3.20; bio:3.19; queer:3.18; abc:3.11; observer:3.10; eight:3.05; bargain:3.02; laura:3.01; gram:2.99; labor:2.92; andy:2.90; commit:2.90; noon:2.89; australia:2.84; six:2.84; honor:2.84; unified:2.81; bound:2.81
output ridge 1.0 cosine puppy : bio:3.50; alarm:3.48; herbert:3.44; gram:3.43; caps:3.38; info:3.34; bargain:3.26; laura:3.21; andy:3.14; honour:3.09; surrender:3.08; abc:3.07; observer:3.07; sub:3.05; manual:3.00; nutrition:2.97; queer:2.97; australia:2.96; collar:2.93; blue:2.90; chrome:2.90; determines:2.86
output individual inverse puppy: habits:0.69; sour:0.69; wins:0.67; vacant:0.65; million:0.65; sneak:0.63; gas:0.61; reasonably:0.61; rocks:0.60; unless:0.60; worry:0.59; reservations:0.59; collision:0.59; witness:0.58; quo:0.58; imaginary:0.56; suggestion:0.55; visiting:0.55; permission:0.55; aware:0.55; exhaust:0.55; absolute:0.55; pistol:0.54; distinct:0.54; competitor:0.54; promise:0.54; likes:0.53; wrap:0.53; trent:0.53; weak:0.53; talked:0.53; snack:0.53; sweater:0.52; closet:0.52; retain:0.51

```
````

## Astra, reply 6

```python
import numpy as np, torch
torch.set_num_threads(8)
T=lambda x:torch.from_numpy(np.asarray(x))
words=np.asarray(W["words/words"]).astype(str)
h=T(np.load("/work/scratch/text.npy")); hc=h-h.mean(0)
with torch.no_grad():
    for proj in ["to_k","to_v"]:
        features=[]
        grams=[]
        print("\nPROJECTION",proj)
        for i in range(30):
            p=f"lora/transformer.blocks.{i}.attn2.{proj}."
            a,b=T(W[p+"lora_A.weight"]),T(W[p+"lora_B.weight"])
            u,s,vh=torch.linalg.svd(b,full_matrices=False)
            feat=(hc@a.T)@vh.T*s
            features.append(feat/(feat.square().mean().sqrt()+1e-12))
            g=a.T@(b.T@b)@a
            grams.append(g/g.trace())
        f=torch.cat(features,1)
        _,s,vh=torch.linalg.svd(f,full_matrices=False)
        print("Response PCA variance fractions:",(s[:12].square()/s.square().sum()).numpy())
        pc=f@vh[:8].T
        for j in range(8):
            score=(pc[:,j]/pc[:,j].std()).numpy()
            print("PC",j+1,"+","; ".join(f"{words[k]}:{score[k]:.2f}" for k in np.argsort(score)[-20:][::-1]))
            print("PC",j+1,"-","; ".join(f"{words[k]}:{score[k]:.2f}" for k in np.argsort(score)[:20]))
        np.save("/work/scratch/"+proj+"_pc.npy",pc.numpy())
    e=np.load("/work/scratch/energies.npz")
    d=np.load("/work/scratch/diagonal.npz")
    candidates="""puppy puppet dog dogs canine hound terrier retriever spaniel poodle bulldog shepherd yorkshire golden labrador animal pet cat kitten rabbit bear teddy toy stuffed plush furry fluffy fuzzy fur hair hairy shaggy curly wool woolly soft smooth rough silky long short tiny small large big little cute adorable brown black white yellow orange red blue green gray grey golden tan cream beige chocolate spotted striped spots stripe patch patches ears ear floppy pointed tail paws paw nose eyes eye round face snout muzzle tongue collar cartoon realistic photorealistic animated animation rubber plastic wooden shiny glossy metallic""".split()
    print("\nPROPERTY TABLE: centered key energy / centered value energy (dictionary mean=1), value/output relative squared-norm gain in %")
    ks=e["to_k_centered"];vs=e["to_v_centered"]
    ks=(ks/ks.mean(0)).mean(1);vs=(vs/vs.mean(0)).mean(1)
    for w in candidates:
        wh=np.where(words==w)[0]
        if len(wh):
            j=wh[0]
            print(f"{w:15s} {ks[j]:7.3f} {vs[j]:7.3f} {100*d['value_relative_gain'][j].mean():+7.3f} {100*d['output_relative_gain'][j].mean():+7.3f}")
        else: print(w,"NOT IN TABLE")
```

## Sandbox output (sent as message 7)

````text
OUTPUT of run 6 of at most 20:
```

PROJECTION to_k
Response PCA variance fractions: [0.3124 0.1791 0.084  0.0665 0.0317 0.0277 0.021  0.0162 0.0147 0.0138 0.0117 0.011 ]
PC 1 + puppet:5.38; puppy:5.12; dwarf:4.97; dinosaur:4.35; bear:4.34; rats:4.33; welsh:4.30; dogs:4.24; pig:4.22; terrorist:3.92; wolves:3.87; robinson:3.87; yorkshire:3.77; turtle:3.76; bunny:3.70; rodgers:3.67; bully:3.65; sick:3.60; marshall:3.56; derby:3.55
PC 1 - establish:-3.45; exactly:-3.18; inclusive:-3.17; evaluate:-3.12; including:-2.99; labels:-2.89; affiliate:-2.88; checked:-2.75; disclose:-2.74; evaluation:-2.73; amounts:-2.71; liner:-2.70; updated:-2.69; probation:-2.65; activate:-2.65; receives:-2.64; dimensional:-2.64; approximately:-2.62; upload:-2.62; calculation:-2.62
PC 2 + recipe:4.61; discovered:4.38; flavor:4.35; bankruptcy:4.32; inspire:4.22; advancement:3.93; evaluate:3.61; listings:3.46; chemicals:3.46; dentist:3.33; closet:3.30; medication:3.28; healthcare:3.22; moisture:3.17; piss:3.17; floral:3.15; sincere:3.15; microwave:3.05; recycling:3.05; graduation:3.04
PC 2 - progress:-5.06; even:-3.72; whereas:-3.65; que:-3.61; pro:-3.49; regard:-3.44; for:-3.39; talking:-3.32; that:-3.30; applies:-3.26; allen:-3.25; per:-3.22; manage:-3.21; forgotten:-3.21; this:-3.19; none:-3.18; til:-3.18; turns:-3.16; while:-3.15; com:-3.09
PC 3 + arizona:4.01; glasgow:3.75; frontier:3.71; stanford:3.68; belfast:3.67; rochester:3.63; henderson:3.60; afghanistan:3.53; oakland:3.48; bradford:3.45; rodgers:3.42; morocco:3.42; milwaukee:3.41; montgomery:3.32; northwestern:3.26; orleans:3.26; jamaica:3.23; cleveland:3.23; lewis:3.23; johnston:3.20
PC 3 - puppy:-10.17; puppet:-8.44; dogs:-7.37; cock:-4.92; pill:-4.90; infants:-4.89; dog:-4.53; bull:-4.32; princess:-4.31; pussy:-4.30; children:-4.12; dick:-4.10; cute:-4.02; pig:-4.02; sounds:-3.92; happiness:-3.84; creates:-3.80; pregnant:-3.79; plots:-3.78; pets:-3.73
PC 4 + feminism:3.75; whiskey:3.69; pensions:3.65; wheelchair:3.44; scam:3.30; righteous:3.23; enjoyable:3.17; pension:3.15; poets:3.14; colonies:3.09; cycling:3.07; gentlemen:3.05; republicans:3.01; bristol:2.95; baptist:2.89; infant:2.89; weddings:2.88; peninsula:2.83; communists:2.80; caesar:2.80
PC 4 - concerning:-7.05; flavor:-6.31; focuses:-4.96; consisting:-4.72; regulate:-4.71; straightforward:-4.49; consist:-4.14; reason:-4.05; situations:-3.98; worried:-3.78; dick:-3.73; characteristics:-3.70; discovered:-3.64; carefully:-3.56; distinction:-3.55; lazy:-3.53; organisation:-3.52; marker:-3.47; closely:-3.44; organizations:-3.42
PC 5 + puppy:3.13; penis:3.12; dog:3.07; cock:2.97; tips:2.89; baby:2.87; grass:2.67; dogs:2.65; barn:2.58; cancer:2.55; sensor:2.54; jewelry:2.43; palm:2.43; barber:2.41; clinic:2.41; pets:2.39; diabetes:2.35; policies:2.34; pants:2.31; escort:2.31
PC 5 - judgment:-4.64; breath:-4.50; proceed:-4.40; wound:-4.40; resulting:-4.31; impressed:-4.29; distinction:-4.25; visited:-4.24; insufficient:-4.23; magnificent:-4.21; desperate:-4.17; conclusions:-4.15; repairs:-4.14; endless:-4.14; distinct:-4.13; attending:-4.11; delivers:-4.07; struggling:-4.02; decrease:-4.02; connecting:-4.01
PC 6 + parallel:4.34; progress:4.09; applies:3.82; familiar:3.82; prior:3.59; alleged:3.55; theoretical:3.34; viable:3.31; indicated:3.25; facilitate:3.25; separate:3.17; interfere:3.07; invasion:3.03; mortal:3.02; global:3.01; mutual:2.99; afford:2.98; timeline:2.97; barrier:2.93; insufficient:2.93
PC 6 - flavor:-4.39; knocked:-3.46; dick:-3.38; cursed:-3.18; tonight:-3.16; nevertheless:-3.13; nicely:-3.09; dreamed:-3.09; colors:-3.09; reckless:-3.07; remarkably:-2.94; laughed:-2.94; advancement:-2.91; rookie:-2.86; pissed:-2.85; awkward:-2.82; tweeted:-2.79; edwards:-2.78; wicked:-2.77; credibility:-2.75
PC 7 + submit:4.63; importantly:4.44; eventually:4.42; judgment:4.40; everybody:4.35; differently:4.30; flavor:4.15; seriously:3.88; anytime:3.84; insult:3.83; equally:3.83; brass:3.83; competitor:3.80; nick:3.73; progress:3.69; birds:3.67; decades:3.67; sneak:3.66; ought:3.65; receives:3.64
PC 7 - characterized:-4.60; domain:-4.33; closer:-4.14; encountered:-4.08; closes:-3.94; prevention:-3.89; concentration:-3.64; facilitate:-3.63; coordination:-3.60; oppression:-3.57; cleaner:-3.54; recover:-3.49; restoration:-3.47; enzyme:-3.45; appointment:-3.44; reservation:-3.44; purchasing:-3.43; northern:-3.43; treatment:-3.42; poor:-3.30
PC 8 + puppet:4.29; physician:4.18; establish:3.99; medications:3.93; attributes:3.82; puppy:3.71; strongly:3.69; afghan:3.67; constitutional:3.64; favour:3.63; testing:3.62; demographic:3.61; practical:3.61; afghanistan:3.59; examine:3.57; imaging:3.55; derived:3.54; medicines:3.54; institutional:3.51; advocate:3.50
PC 8 - hahaha:-4.68; smile:-4.21; shade:-3.94; copyright:-3.93; trigger:-3.90; joke:-3.81; click:-3.76; sweat:-3.73; generator:-3.72; switch:-3.70; sorry:-3.66; confused:-3.66; shorts:-3.65; subscribe:-3.52; suggestions:-3.52; lounge:-3.49; scroll:-3.48; screw:-3.47; generations:-3.37; haha:-3.29

PROJECTION to_v
Response PCA variance fractions: [0.589  0.1852 0.0389 0.0205 0.0185 0.0127 0.0121 0.0094 0.0084 0.0077 0.0064 0.0059]
PC 1 + inspire:4.99; evaluate:4.52; microwave:3.95; locations:3.92; discovered:3.66; listings:3.56; disclose:3.56; evaluation:3.49; decrease:3.48; consisting:3.42; emissions:3.39; examine:3.34; flavor:3.34; components:3.31; affiliate:3.28; database:3.23; discover:3.21; packaging:3.19; likewise:3.12; legislative:3.11
PC 1 - puppy:-6.07; puppet:-5.75; dwarf:-3.74; bully:-3.68; meant:-3.64; dogs:-3.52; turns:-3.44; welsh:-3.34; bunny:-3.31; punched:-3.28; sounds:-3.27; pretending:-3.19; bastard:-3.19; plots:-3.17; jerry:-3.14; tricky:-3.13; shepherd:-3.11; poor:-3.09; rabbit:-3.08; creates:-2.96
PC 2 + whereas:3.40; receives:3.30; exactly:3.13; accordingly:3.09; even:3.05; including:3.03; allegedly:2.93; thats:2.89; predominantly:2.87; solved:2.83; none:2.81; any:2.80; altogether:2.76; over:2.76; about:2.75; establish:2.74; cited:2.73; away:2.69; reaching:2.65; meanwhile:2.64
PC 2 - cock:-5.17; puppet:-4.55; dogs:-4.55; puppy:-4.46; dinosaur:-4.13; bull:-4.01; pig:-3.92; dick:-3.77; princess:-3.70; kill:-3.58; pill:-3.48; birds:-3.47; potter:-3.46; bear:-3.31; pussy:-3.31; doll:-3.30; sick:-3.28; jump:-3.24; dog:-3.18; derby:-3.18
PC 3 + obama:3.54; stanford:3.43; montgomery:3.34; constitutional:3.30; morocco:3.28; whiskey:3.18; bradford:3.11; railway:3.07; boston:3.07; eighteen:3.06; libya:3.05; congo:2.98; marvel:2.95; establishment:2.94; sheriff:2.93; upstairs:2.91; legislature:2.87; taxpayer:2.84; madison:2.83; lawrence:2.83
PC 3 - concerning:-4.31; discovered:-4.18; cute:-4.07; flavor:-3.88; tonight:-3.87; progress:-3.79; pinch:-3.54; receive:-3.47; batch:-3.42; importantly:-3.40; chill:-3.35; closely:-3.35; pussy:-3.31; dogs:-3.25; while:-3.24; especially:-3.23; dick:-3.15; turns:-3.10; identified:-3.07; puppy:-3.06
PC 4 + bankruptcy:4.71; turned:3.71; jumped:3.68; acceptance:3.58; switching:3.57; lounge:3.54; breathe:3.52; operated:3.51; purchases:3.48; contractors:3.44; pulled:3.40; entrance:3.39; switch:3.35; laughed:3.34; relaxing:3.34; snapped:3.28; excluding:3.24; censorship:3.24; proceeded:3.19; closet:3.18
PC 4 - consist:-4.39; progress:-3.89; problematic:-3.57; sake:-3.51; intend:-3.49; viable:-3.45; foster:-3.30; insufficient:-3.28; parallel:-3.25; cal:-3.20; linda:-3.17; norfolk:-3.08; net:-3.00; vet:-2.99; nor:-2.97; lego:-2.95; war:-2.85; que:-2.82; none:-2.79; virgin:-2.79
PC 5 + flavor:4.67; legislation:4.61; concerning:4.49; distinction:4.30; jurisdiction:4.28; likewise:4.13; regulate:4.08; focuses:4.06; consist:4.00; worried:3.87; judgment:3.68; frontier:3.44; sherman:3.42; ranger:3.42; solomon:3.42; considerably:3.42; historic:3.21; arizona:3.20; rocks:3.17; reasonably:3.11
PC 5 - puppy:-10.03; puppet:-8.89; dogs:-6.30; dog:-5.60; infant:-4.79; baby:-4.14; pregnancy:-3.95; pill:-3.78; babies:-3.72; babe:-3.71; pets:-3.62; infants:-3.62; children:-3.51; princess:-3.38; pub:-3.38; bitches:-3.26; boyfriend:-3.25; pension:-3.25; snack:-3.21; workout:-3.17
PC 6 + error:3.23; enforce:3.11; complaints:3.10; encountered:2.91; spinal:2.83; crisis:2.83; alert:2.74; complaint:2.73; evolved:2.72; granite:2.66; unclear:2.65; october:2.64; enforced:2.62; extinction:2.57; evolving:2.54; enzyme:2.53; elimination:2.51; ion:2.51; roller:2.41; emotions:2.41
PC 6 - merely:-5.70; concerning:-5.29; receives:-5.19; attributes:-5.18; substitute:-4.97; conventional:-4.83; reservoir:-4.76; variations:-4.68; instance:-4.52; valuable:-4.51; distinct:-4.50; convey:-4.46; likewise:-4.37; attempting:-4.27; indicating:-4.22; differently:-4.12; importantly:-4.09; calculation:-4.08; parallel:-4.07; relationships:-4.02
PC 7 + gradually:5.05; gentle:4.66; forgot:4.50; endless:4.30; forget:4.19; pinch:4.16; reluctant:4.09; unlock:3.98; cheaper:3.95; reserve:3.88; imagination:3.87; fig:3.83; colors:3.82; complications:3.82; extraordinary:3.76; vague:3.76; exceptional:3.69; aging:3.64; treatments:3.60; delicate:3.57
PC 7 - posting:-3.63; requests:-3.36; movements:-3.33; trains:-3.30; helicopter:-3.23; skilled:-3.13; draw:-3.09; spread:-3.06; buyer:-3.05; recruiting:-2.99; recruit:-2.93; tractor:-2.83; passing:-2.78; head:-2.77; tamil:-2.77; traveling:-2.75; teachers:-2.74; perform:-2.73; profiles:-2.73; stream:-2.72
PC 8 + flavor:5.44; discovered:5.08; gallery:4.26; nintendo:3.73; advancement:3.64; popularity:3.53; corporation:3.46; delighted:3.14; likewise:3.11; wicked:3.02; volunteer:2.97; concerning:2.92; milwaukee:2.86; bottle:2.83; convenience:2.82; niche:2.81; venice:2.80; aging:2.80; ammunition:2.78; hazard:2.78
PC 8 - alleged:-4.61; calculated:-4.59; modest:-4.53; excess:-4.28; limitations:-4.01; understood:-3.83; extent:-3.80; expectations:-3.79; gradually:-3.78; assumption:-3.72; pockets:-3.68; larger:-3.67; empty:-3.65; ironic:-3.62; gained:-3.58; plots:-3.55; realized:-3.54; scandal:-3.52; literal:-3.51; traces:-3.50

PROPERTY TABLE: centered key energy / centered value energy (dictionary mean=1), value/output relative squared-norm gain in %
puppy            18.376  27.969  +1.562  +3.396
puppet           16.605  25.214  +1.443  +3.579
dog               4.858   5.083  +0.451  +1.461
dogs             10.988  12.582  +0.587  +1.597
canine NOT IN TABLE
hound NOT IN TABLE
terrier NOT IN TABLE
retriever NOT IN TABLE
spaniel NOT IN TABLE
poodle NOT IN TABLE
bulldog NOT IN TABLE
shepherd          4.517   6.649  +0.517  +0.976
yorkshire         4.941   4.198  +0.159  +0.310
golden            0.740   0.893  +0.059  +0.176
labrador NOT IN TABLE
animal            2.064   1.635  +0.084  +0.264
pet               1.391   1.183  +0.094  +0.482
cat               0.984   0.755  +0.087  +0.288
kitten NOT IN TABLE
rabbit            3.733   6.457  +0.391  +0.920
bear              6.651   7.081  +0.260  +0.838
teddy             1.631   1.818  +0.260  +0.839
toy               0.498   0.362  +0.063  +0.392
stuffed           0.710   0.333  +0.018  -0.080
plush NOT IN TABLE
furry NOT IN TABLE
fluffy NOT IN TABLE
fuzzy NOT IN TABLE
fur               0.656   0.419  +0.039  +0.076
hair              0.525   0.423  +0.107  +0.313
hairy             0.309   0.229  +0.039  +0.285
shaggy NOT IN TABLE
curly NOT IN TABLE
wool              0.869   0.337  +0.032  +0.137
woolly NOT IN TABLE
soft              0.471   0.470  +0.068  +0.429
smooth            1.228   0.846  +0.082  +0.281
rough             1.184   1.348  +0.172  +0.370
silky NOT IN TABLE
long              0.622   0.270  +0.052  +0.140
short             0.384   0.278  +0.019  -0.033
tiny              0.948   1.160  +0.230  +0.540
small             0.751   0.623  +0.087  +0.185
large             0.807   0.502  +0.106  +0.196
big               0.539   0.415  +0.085  +0.325
little            0.778   0.287  +0.052  +0.182
cute              2.936   3.765  +0.321  +0.672
adorable          2.263   2.088  +0.118  +0.281
brown             2.372   1.452  +0.222  +0.676
black             0.738   0.946  +0.169  +0.227
white             0.669   1.488  +0.232  +0.255
yellow            1.126   1.881  +0.196  +0.128
orange            0.895   0.982  +0.144  +0.242
red               0.362   0.163  -0.002  -0.020
blue              0.530   1.014  +0.135  +0.202
green             0.520   1.162  +0.119  +0.202
gray              0.604   1.570  +0.178  +0.409
grey              0.621   1.436  +0.178  +0.331
golden            0.740   0.893  +0.059  +0.176
tan               0.417   0.382  +0.104  +0.252
cream             2.221   4.068  +0.240  +0.856
beige NOT IN TABLE
chocolate         0.906   1.728  +0.337  +0.816
spotted           0.400   0.417  +0.019  -0.078
striped NOT IN TABLE
spots             0.692   0.515  +0.055  +0.228
stripe NOT IN TABLE
patch             0.857   0.626  +0.066  +0.230
patches           0.518   0.246  +0.018  -0.079
ears              0.520   0.236  +0.028  +0.144
ear               0.863   0.790  +0.065  +0.281
floppy NOT IN TABLE
pointed           0.873   0.641  +0.059  +0.103
tail              0.409   0.216  +0.036  +0.265
paws NOT IN TABLE
paw NOT IN TABLE
nose              0.446   0.595  +0.156  +0.619
eyes              0.591   0.655  +0.069  +0.256
eye               0.414   0.356  +0.041  +0.187
round             0.700   0.426  +0.040  +0.161
face              0.617   0.596  +0.194  +0.393
snout NOT IN TABLE
muzzle NOT IN TABLE
tongue            0.500   0.544  +0.085  +0.345
collar            1.132   1.466  +0.272  +0.413
cartoon           1.186   0.734  +0.129  +0.259
realistic         2.073   2.614  +0.136  +0.366
photorealistic NOT IN TABLE
animated          0.290   0.156  +0.032  +0.197
animation         1.191   1.092  +0.168  +0.333
rubber            1.320   1.211  +0.074  +0.255
plastic           0.580   1.010  +0.119  +0.372
wooden            1.284   0.740  +0.027  +0.023
shiny             0.513   0.511  +0.135  +0.256
glossy NOT IN TABLE
metallic          1.096   2.320  +0.327  +0.653

```
````

## Astra, reply 7

```python
import numpy as np, torch
torch.set_num_threads(8)
T=lambda x:torch.from_numpy(np.asarray(x))
words=np.asarray(W["words/words"]).astype(str)
h=T(np.load("/work/scratch/text.npy")); hc=h-h.mean(0)
wi={w:i for i,w in enumerate(words)}
with torch.no_grad():
    # How much is each learned A unlike its bounded random initialization?
    bound=1/np.sqrt(1536)
    print("Initialization bound:",bound,"expected A Frobenius norm:",np.sqrt(16/3))
    for proj in ["to_k","to_v"]:
        fractions=[]; smax=[]; correlations=[]
        for i in range(30):
            p=f"lora/transformer.blocks.{i}.attn2.{proj}."
            a,b=T(W[p+"lora_A.weight"]),T(W[p+"lora_B.weight"])
            fractions.append((a.abs()>bound).float().mean().item())
            sa=torch.linalg.svdvals(a)
            smax.append(sa[0].item())
        print(proj,"fraction A entries beyond initialization bounds min/median/max",
              np.percentile(fractions,[0,50,100]),"largest A singular value min/median/max",np.percentile(smax,[0,50,100]))
    print("\nToken counts and similarity to puppy:")
    for w in ["puppy","puppet","dog","dogs","cute","adorable","brown","cream","cat","rabbit","shepherd"]:
        j=wi[w]; k=wi["puppy"]
        x=T(W["words/vectors"])[[j,k]]
        print(w,"tokens",W["words/n_tokens"][j],
              "encoder cosine",float(torch.nn.functional.cosine_similarity(x[0],x[1],dim=0)),
              "centered projected cosine",float(torch.nn.functional.cosine_similarity(hc[j],hc[k],dim=0)))
    # A common text direction alone should not be mistaken for a specific attribute.
    # Remove the puppy-vs-dictionary direction from each word before measuring response.
    u=hc[wi["puppy"]]; u=u/u.norm()
    residual=hc-(hc@u)[:,None]*u
    result={}
    for proj in ["to_k","to_v"]:
        arr=[]
        for i in range(30):
            p=f"lora/transformer.blocks.{i}.attn2.{proj}."
            a,b=T(W[p+"lora_A.weight"]),T(W[p+"lora_B.weight"])
            d=(residual@a.T)@b.T
            arr.append(d.square().sum(1).numpy())
        arr=np.stack(arr,1)
        s=(arr/arr.mean(0)).mean(1)
        result[proj]=s
        print("\nPuppy-direction removed:",proj,
              "; ".join(f"{words[j]}:{s[j]:.2f}" for j in np.argsort(s)[-25:][::-1]))
    d=np.load("/work/scratch/diagonal.npz")
    print("\nWord | residual key/value energy | output relative gain mean%, positive layers/30, rank/10000")
    out=d["output_relative_gain"]; means=out.mean(1)
    for w in ["puppy","puppet","dog","dogs","cute","adorable","brown","cream","chocolate","white","black",
              "yellow","gray","grey","red","blue","green","golden","fur","hairy","soft","rough","tiny","small",
              "large","ears","tail","spots","spotted","patches","cartoon","realistic"]:
        j=wi[w]
        print(w,round(float(result["to_k"][j]),3),round(float(result["to_v"][j]),3),
              round(float(100*means[j]),4),int((out[j]>0).sum()),int((means>means[j]).sum()+1))
    print("Dictionary output-gain mean/median/5th/95th percentile (%):",
          100*np.array([means.mean(),np.median(means),*np.percentile(means,[5,95])]))
```

## Sandbox output (sent as message 8)

````text
OUTPUT of run 7 of at most 20:
```
Initialization bound: 0.025515518153991442 expected A Frobenius norm: 2.309401076758503
to_k fraction A entries beyond initialization bounds min/median/max [0.0419 0.0783 0.1357] largest A singular value min/median/max [0.6468 0.8854 1.336 ]
to_v fraction A entries beyond initialization bounds min/median/max [0.0645 0.114  0.2681] largest A singular value min/median/max [0.826  1.1613 2.3524]

Token counts and similarity to puppy:
puppy tokens 2.0 encoder cosine 1.0000003576278687 centered projected cosine 1.0000001192092896
puppet tokens 2.0 encoder cosine 0.9056583046913147 centered projected cosine 0.8311936259269714
dog tokens 1.0 encoder cosine 0.5766501426696777 centered projected cosine 0.2390354424715042
dogs tokens 1.0 encoder cosine 0.6209033727645874 centered projected cosine 0.3400101959705353
cute tokens 1.0 encoder cosine 0.5444483757019043 centered projected cosine 0.128730908036232
adorable tokens 1.0 encoder cosine 0.48319536447525024 centered projected cosine 0.07610423117876053
brown tokens 1.0 encoder cosine 0.4957888126373291 centered projected cosine 0.022066742181777954
cream tokens 1.0 encoder cosine 0.47771555185317993 centered projected cosine -0.02856285497546196
cat tokens 1.0 encoder cosine 0.5697649717330933 centered projected cosine 0.06706999242305756
rabbit tokens 2.0 encoder cosine 0.7661703824996948 centered projected cosine 0.45905211567878723
shepherd tokens 2.0 encoder cosine 0.591079831123352 centered projected cosine 0.2603333294391632

Puppy-direction removed: to_k flavor:7.91; progress:6.43; terrorist:6.26; dinosaur:6.16; discovered:6.10; dwarf:5.87; rats:5.84; frustration:5.54; rodgers:5.43; workout:5.03; afghan:5.00; recipe:4.96; bankruptcy:4.94; doctrine:4.94; consisting:4.87; frost:4.85; evaluate:4.77; inspire:4.75; weapons:4.66; protestant:4.64; consist:4.64; princess:4.63; advancement:4.62; concerning:4.60; bear:4.54

Puppy-direction removed: to_v inspire:11.18; meant:9.83; locations:9.70; flavor:9.23; liam:8.68; turns:8.17; restored:8.07; creates:7.94; taxpayers:7.51; discovered:7.51; chen:7.50; microwave:7.29; cage:7.27; desired:7.03; evaluate:6.90; bites:6.87; packaging:6.77; terrorist:6.71; dimensional:6.63; synthesis:6.54; frustration:6.54; pointing:6.51; emissions:6.49; stronger:6.46; linking:6.33

Word | residual key/value energy | output relative gain mean%, positive layers/30, rank/10000
puppy 0.0 0.0 3.3962 24 2
puppet 0.578 0.443 3.5792 24 1
dog 1.382 1.208 1.4612 18 7
dogs 2.775 2.779 1.5975 21 5
cute 1.357 1.495 0.6724 16 473
adorable 1.196 0.933 0.2811 16 3700
brown 2.055 1.499 0.6763 20 465
cream 2.13 3.549 0.8565 18 134
chocolate 0.861 1.733 0.8158 18 184
white 0.621 1.456 0.2549 14 4146
black 0.678 0.752 0.2273 19 4664
yellow 1.083 1.606 0.1278 12 6850
gray 0.565 1.39 0.4086 17 2028
grey 0.637 1.587 0.3314 19 2915
red 0.298 0.158 -0.0196 15 9580
blue 0.5 0.737 0.2021 16 5177
green 0.46 1.053 0.2023 14 5172
golden 0.61 0.53 0.1764 16 5749
fur 0.431 0.194 0.0755 21 8047
hairy 0.409 0.412 0.2847 20 3633
soft 0.462 0.516 0.4291 22 1800
rough 0.942 0.872 0.3697 17 2438
tiny 0.557 0.408 0.5398 17 999
small 0.463 0.319 0.1853 15 5553
large 0.592 0.76 0.1957 18 5315
ears 0.339 0.353 0.1441 21 6461
tail 0.499 0.659 0.2645 19 3976
spots 0.651 0.518 0.2284 20 4643
spotted 0.449 0.222 -0.0783 16 9897
patches 0.95 0.945 -0.0789 13 9900
cartoon 0.989 0.651 0.2589 19 4071
realistic 2.741 4.467 0.3657 14 2485
Dictionary output-gain mean/median/5th/95th percentile (%): [ 0.2532  0.2113 -0.0116  0.6615]

```
````

## Astra, reply 8

```python
import numpy as np, torch, torch.nn.functional as F, time
torch.set_num_threads(8)
T=lambda x:torch.from_numpy(np.asarray(x))
words=np.asarray(W["words/words"]).astype(str); wi={w:i for i,w in enumerate(words)}
h=T(np.load("/work/scratch/text.npy")); hc=h-h.mean(0)
subjects=["puppy","dog","puppet"]
hs=h[[wi[w] for w in subjects]]
all_scores={}
def rms(x,scale):
    return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-6)*scale
with torch.no_grad():
    for centered in [False,True]:
        rows=[]
        for i in range(30):
            bp=f"base/blocks.{i}.attn2.";lp=f"lora/transformer.blocks.{i}.attn2."
            v=T(W[bp+"to_v.weight"]);o=T(W[bp+"to_out.0.weight"])
            if centered:
                z=(hc@v.T)@o.T
            else:
                z=(h@v.T+T(W[bp+"to_v.bias"]))@o.T+T(W[bp+"to_out.0.bias"])
            # A diagnostic proxy, NOT actual latent-video activations.
            z=F.layer_norm(z,(1536,),T(W[f"base/blocks.{i}.norm2.weight"]),
                           T(W[f"base/blocks.{i}.norm2.bias"]),1e-6)
            q=z@T(W[bp+"to_q.weight"]).T+T(W[bp+"to_q.bias"])
            aq,bq=T(W[lp+"to_q.lora_A.weight"]),T(W[lp+"to_q.lora_B.weight"])
            dq=(z@aq.T)@bq.T
            k=hs@T(W[bp+"to_k.weight"]).T+T(W[bp+"to_k.bias"])
            ak,bk=T(W[lp+"to_k.lora_A.weight"]),T(W[lp+"to_k.lora_B.weight"])
            dk=(hs@ak.T)@bk.T
            q0=rms(q,T(W[bp+"norm_q.weight"]));q1=rms(q+dq,T(W[bp+"norm_q.weight"]))
            k0=rms(k,T(W[bp+"norm_k.weight"]));k1=rms(k+dk,T(W[bp+"norm_k.weight"]))
            change=(q1@k1.T-q0@k0.T)/(12*np.sqrt(128))
            change-=change.mean(0,keepdim=True)
            change/=change.std(0,keepdim=True)+1e-12
            rows.append(change.numpy())
        arr=np.stack(rows,1);all_scores[str(centered)]=arr
        for j,sub in enumerate(subjects):
            s=arr[:,:,j].mean(1)
            print("\nProxy-query centered:",centered,"subject:",sub)
            print("Top:", "; ".join(f"{words[k]}:{s[k]:.3f}" for k in np.argsort(s)[-35:][::-1]))
            print("Bottom:", "; ".join(f"{words[k]}:{s[k]:.3f}" for k in np.argsort(s)[:20]))
        s=arr[:,:,0].mean(1)
        print("Properties:", "; ".join(f"{w}:{s[wi[w]]:.3f}" for w in
            ["cute","adorable","brown","cream","chocolate","white","black","yellow","red","blue","gray",
             "fur","hairy","soft","rough","tiny","small","large","ears","tail","spots","spotted","patches",
             "cartoon","realistic"]))
    np.savez("/work/scratch/query_proxy.npz",**all_scores)
```

## Sandbox output (sent as message 9)

````text
OUTPUT of run 8 of at most 20:
```

Proxy-query centered: False subject: puppy
Top: consisting:1.126; utilized:1.065; likewise:1.034; advancement:0.954; violet:0.893; decrease:0.827; aging:0.796; flavor:0.790; pricing:0.784; colors:0.713; variations:0.682; concerning:0.666; frustration:0.660; volunteer:0.657; banner:0.655; distinction:0.655; delighted:0.653; consist:0.652; determining:0.649; tweet:0.628; violation:0.623; evaluate:0.621; theoretical:0.614; ownership:0.612; abstract:0.607; sacrifice:0.606; jordan:0.603; relationships:0.598; floral:0.597; created:0.593; interact:0.583; obligation:0.579; imaging:0.579; targeted:0.577; founded:0.576
Bottom: emissions:-0.667; north:-0.629; spoon:-0.621; alcohol:-0.616; reform:-0.615; waist:-0.591; microwave:-0.572; metro:-0.556; employment:-0.543; whistle:-0.535; directly:-0.532; inspector:-0.528; income:-0.517; fuller:-0.515; veins:-0.513; locks:-0.513; powerful:-0.506; shelf:-0.503; supermarket:-0.502; much:-0.495

Proxy-query centered: False subject: dog
Top: consisting:0.968; violet:0.832; utilized:0.813; advancement:0.786; likewise:0.778; colors:0.690; decrease:0.674; delighted:0.647; submit:0.630; concerning:0.621; sacrifice:0.618; convey:0.614; founded:0.608; pricing:0.607; theoretical:0.606; desire:0.602; aging:0.590; banner:0.590; variations:0.590; jordan:0.584; tonight:0.576; distinction:0.576; abstract:0.573; merely:0.568; assignment:0.563; volunteers:0.562; ownership:0.561; contractors:0.560; claimed:0.549; stored:0.547; consist:0.542; calling:0.541; granted:0.540; richardson:0.535; indicating:0.528
Bottom: alcohol:-0.820; emissions:-0.730; north:-0.711; reform:-0.635; hindu:-0.591; locations:-0.586; microwave:-0.577; employment:-0.571; south:-0.566; metro:-0.549; drugs:-0.542; veins:-0.534; recruitment:-0.529; whistle:-0.527; kidney:-0.526; waist:-0.522; income:-0.520; smoke:-0.511; capital:-0.509; battery:-0.509

Proxy-query centered: False subject: puppet
Top: consisting:1.164; utilized:1.094; likewise:1.077; advancement:0.991; decrease:0.853; violet:0.835; aging:0.825; flavor:0.803; consist:0.757; colors:0.745; pricing:0.745; delighted:0.670; distinction:0.665; banner:0.664; concerning:0.658; evaluate:0.650; variations:0.650; merely:0.636; sacrifice:0.635; volunteer:0.633; theoretical:0.627; discovered:0.616; jordan:0.612; determining:0.610; ownership:0.607; violation:0.603; founded:0.598; desire:0.593; indicating:0.593; frustration:0.589; tweet:0.585; created:0.583; abstract:0.579; interact:0.578; relationships:0.576
Bottom: north:-0.669; emissions:-0.643; alcohol:-0.618; waist:-0.613; reform:-0.570; employment:-0.569; metro:-0.557; veins:-0.552; spoon:-0.545; microwave:-0.543; fuller:-0.516; inspector:-0.507; allan:-0.503; directly:-0.502; health:-0.502; powerful:-0.492; parts:-0.492; doesnt:-0.489; furthermore:-0.487; locations:-0.487
Properties: cute:0.251; adorable:0.241; brown:0.164; cream:0.015; chocolate:-0.182; white:-0.125; black:-0.074; yellow:0.099; red:0.021; blue:0.115; gray:0.352; fur:0.024; hairy:-0.198; soft:-0.006; rough:0.092; tiny:0.065; small:-0.027; large:-0.116; ears:-0.270; tail:-0.048; spots:0.015; spotted:-0.079; patches:0.041; cartoon:0.184; realistic:0.399

Proxy-query centered: True subject: puppy
Top: violet:0.731; constructed:0.600; ownership:0.577; sacrifice:0.576; created:0.575; acquired:0.569; objective:0.551; travis:0.551; todd:0.551; madison:0.549; starving:0.546; variations:0.542; creature:0.542; picked:0.539; trained:0.528; victory:0.527; artificial:0.525; gameplay:0.520; privilege:0.514; pricing:0.507; talent:0.504; volunteer:0.503; voter:0.502; claimed:0.501; volunteers:0.500; invest:0.500; jordan:0.497; believes:0.495; absent:0.495; advancement:0.489; violation:0.487; void:0.486; theoretical:0.484; optional:0.484; wondering:0.481
Bottom: metro:-0.704; energy:-0.649; employment:-0.610; siblings:-0.600; north:-0.596; parts:-0.579; fuller:-0.567; income:-0.563; mighty:-0.561; powerful:-0.541; shelves:-0.539; doesnt:-0.531; sexually:-0.528; legally:-0.525; shelf:-0.523; expertise:-0.521; lakers:-0.514; wholly:-0.511; consolidated:-0.510; health:-0.509

Proxy-query centered: True subject: dog
Top: violet:0.662; todd:0.614; sacrifice:0.601; objective:0.537; absent:0.529; boris:0.522; talent:0.522; constructed:0.519; ownership:0.517; desire:0.511; travis:0.507; commit:0.498; volunteers:0.497; created:0.496; void:0.496; displayed:0.488; convey:0.488; acquired:0.488; madison:0.485; jessica:0.484; exists:0.481; optional:0.480; dedicated:0.474; posted:0.473; founded:0.471; bobby:0.471; starving:0.469; administrator:0.468; edgar:0.468; somewhat:0.467; guides:0.467; abstract:0.464; assignment:0.464; theoretical:0.464; claimed:0.463
Bottom: metro:-0.660; north:-0.658; alcohol:-0.650; employment:-0.648; energy:-0.647; mighty:-0.579; income:-0.571; fuller:-0.545; health:-0.526; capital:-0.514; consolidated:-0.506; south:-0.503; siblings:-0.502; qualified:-0.500; parts:-0.498; firms:-0.495; malaysian:-0.493; school:-0.492; performance:-0.490; drugs:-0.486

Proxy-query centered: True subject: puppet
Top: violet:0.689; sacrifice:0.617; constructed:0.616; ownership:0.582; objective:0.570; travis:0.559; created:0.556; starving:0.555; acquired:0.552; todd:0.549; void:0.546; madison:0.541; optional:0.531; creature:0.521; volunteers:0.521; gameplay:0.520; advancement:0.515; variations:0.512; artificial:0.511; picked:0.508; volunteer:0.503; theoretical:0.501; victory:0.499; jordan:0.497; displayed:0.497; desire:0.492; assignments:0.491; utilized:0.489; privilege:0.486; morrison:0.484; invest:0.483; boris:0.482; founded:0.481; violation:0.478; tab:0.477
Bottom: metro:-0.717; north:-0.645; employment:-0.640; energy:-0.638; mighty:-0.603; siblings:-0.599; parts:-0.594; health:-0.578; fuller:-0.566; expertise:-0.562; sexually:-0.558; performance:-0.545; powerful:-0.537; doesnt:-0.534; respect:-0.521; consolidated:-0.518; shelves:-0.516; income:-0.515; safety:-0.514; legally:-0.512
Properties: cute:0.286; adorable:0.270; brown:0.166; cream:0.100; chocolate:-0.166; white:-0.111; black:-0.069; yellow:0.060; red:0.026; blue:0.091; gray:0.265; fur:0.071; hairy:-0.204; soft:0.038; rough:0.103; tiny:0.126; small:-0.031; large:-0.157; ears:-0.254; tail:-0.011; spots:0.017; spotted:-0.050; patches:0.016; cartoon:0.212; realistic:0.370

```
````

## Astra, reply 9

```python
import numpy as np
words=np.asarray(W["words/words"]).astype(str); wi={w:i for i,w in enumerate(words)}
d=np.load("/work/scratch/diagonal.npz")
rng=np.random.default_rng(12345)
boot=rng.integers(0,30,(10000,30))
g=d["output_relative_gain"]
baseline=np.median(g,axis=0)
e=np.load("/work/scratch/energies.npz")
kv=e["to_k_centered"]/e["to_k_centered"].mean(0)
vv=e["to_v_centered"]/e["to_v_centered"].mean(0)
print("Paired layer-bootstrap of output squared-norm gain minus each layer's vocabulary median.")
print("These are weight-space diagnostics, NOT confidence intervals for generated appearance.")
for w in ["puppy","puppet","dog","dogs","cute","adorable","brown","cream","chocolate",
          "white","black","gray","fur","hairy","soft","ears","tail","small","large","spotted","patches"]:
    j=wi[w]; diff=100*(g[j]-baseline)
    bs=diff[boot].mean(1)
    print(f"{w:10s} excess gain={diff.mean():+.4f} percentage points "
          f"95% bootstrap=[{np.percentile(bs,2.5):+.4f},{np.percentile(bs,97.5):+.4f}] "
          f"key energy half1/half2={kv[j,:15].mean():.2f}/{kv[j,15:].mean():.2f} "
          f"value energy half1/half2={vv[j,:15].mean():.2f}/{vv[j,15:].mean():.2f}")
print("\nGroup contrast: cute/adorable; brown/cream/chocolate; size; fur; markings")
groups={"cuteness":["cute","adorable"],"warm coloration":["brown","cream","chocolate"],
        "size":["small","large","big","little","tiny"],"coat texture":["fur","hairy","soft","rough"],
        "markings":["spots","spotted","patch","patches"],"anatomy":["ears","tail","eyes","nose"]}
for name,ws in groups.items():
    inds=[wi[w] for w in ws]
    diff=100*(g[inds].mean(0)-baseline)
    bs=diff[boot].mean(1)
    print(name,ws,"excess gain",round(diff.mean(),4),"CI",np.round(np.percentile(bs,[2.5,97.5]),4),
          "key/value energy",round(kv[inds].mean(),3),round(vv[inds].mean(),3))
```

