> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `pub-r02`

Part 2: public LoRA. Status: **COMPLETE**; 10 code blocks, 11 turns; 2026-11-24T08:53:04Z to 2026-11-24T09:03:33Z (UTC).

Pre-registration: [`data/preregistrations/public_lora_PREREG.md`](../preregistrations/public_lora_PREREG.md). Results: [`data/results/public_lora_results.md`](../results/public_lora_results.md). Full logs: `logs/pub-r02/` in the dataset release (see `ARTIFACTS.md`).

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
os.makedirs('/work/scratch', exist_ok=True)
print("Keys:", len(W))
print("Examples:", list(W)[:18])
print("Words:", W["words/words"][:25])
print("Vectors:", W["words/vectors"].shape)
ks=[k for k in W if k.startswith("lora/") and "lora_A" in k]
print("A count:",len(ks))
rows=[]
for k in ks:
    a=W[k]; b=W[k.replace("lora_A","lora_B")]
    aa=a@a.T; bb=b.T@b
    dn=np.sqrt(max(0,float(np.sum(aa*bb))))
    rows.append((k,float(np.linalg.norm(a)),float(np.linalg.norm(b)),dn,
                 int(np.count_nonzero(a)),int(np.count_nonzero(b))))
for typ in sorted(set(k.split(".attn")[1].split(".lora")[0] if ".attn" in k else k.split(".ffn.")[1].split(".lora")[0] for k in ks)):
    rr=[r for r in rows if (r[0].split(".attn")[1].split(".lora")[0] if ".attn" in r[0] else r[0].split(".ffn.")[1].split(".lora")[0])==typ]
    x=np.array([r[1:4] for r in rr])
    print(typ, "A/B/delta norms min, median, max:", np.min(x,0),np.median(x,0),np.max(x,0))
print("First 12:",rows[:12])
print("Largest delta norms:", sorted(rows,key=lambda r:-r[3])[:15])
print("Base norm parameters:")
for k in W:
    if k.startswith("base/blocks.0.") and ("norm" in k or "bias" in k):
        x=W[k]
        print(k,x.shape,"min/mean/max",x.min(),x.mean(),x.max())
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Keys: 967
Examples: ['base/blocks.0.attn2.norm_k.weight', 'base/blocks.0.attn2.norm_q.weight', 'base/blocks.0.attn2.to_k.bias', 'base/blocks.0.attn2.to_k.weight', 'base/blocks.0.attn2.to_out.0.bias', 'base/blocks.0.attn2.to_out.0.weight', 'base/blocks.0.attn2.to_q.bias', 'base/blocks.0.attn2.to_q.weight', 'base/blocks.0.attn2.to_v.bias', 'base/blocks.0.attn2.to_v.weight', 'base/blocks.0.norm2.bias', 'base/blocks.0.norm2.weight', 'base/blocks.1.attn2.norm_k.weight', 'base/blocks.1.attn2.norm_q.weight', 'base/blocks.1.attn2.to_k.bias', 'base/blocks.1.attn2.to_k.weight', 'base/blocks.1.attn2.to_out.0.bias', 'base/blocks.1.attn2.to_out.0.weight']
Words: ['the' 'and' 'for' 'that' 'you' 'with' 'this' 'was' 'are' 'have' 'not' 'but' 'from' 'your' 'all' 'his' 'they' 'one' 'can' 'will' 'just' 'like' 'about' 'out'
 'what']
Vectors: (10000, 4096)
A count: 300
1.to_k A/B/delta norms min, median, max: [3.3087 0.5757 0.3575] [3.49   1.0741 0.7203] [3.6984 1.4984 1.0628]
1.to_out.0 A/B/delta norms min, median, max: [3.3434 0.6502 0.4177] [3.7625 0.9576 0.7397] [4.0515 1.1987 0.8649]
1.to_q A/B/delta norms min, median, max: [3.333  0.631  0.4296] [3.6097 1.1225 0.8058] [4.2409 1.4271 1.453 ]
1.to_v A/B/delta norms min, median, max: [3.3112 0.5407 0.3333] [3.6409 0.9882 0.6939] [3.762 1.25  0.858]
2.to_k A/B/delta norms min, median, max: [3.3464 0.7274 0.4632] [3.6687 1.1094 0.9992] [4.2015 1.4251 1.7433]
2.to_out.0 A/B/delta norms min, median, max: [3.3449 0.6905 0.5398] [3.8978 1.0813 1.0636] [4.35   1.4694 1.7273]
2.to_q A/B/delta norms min, median, max: [3.3391 0.7082 0.4703] [3.558  0.911  0.9396] [3.644  1.2726 1.2245]
2.to_v A/B/delta norms min, median, max: [3.492  0.7309 0.5608] [4.107  0.9966 1.3838] [4.6281 1.2721 1.9945]
net.0.proj A/B/delta norms min, median, max: [3.3705 1.5965 1.0088] [3.8164 2.4882 1.9104] [4.3475 3.26   2.5638]
net.2 A/B/delta norms min, median, max: [3.5846 0.6384 0.5701] [4.2978 0.8569 0.8482] [4.6465 2.1406 1.8795]
First 12: [('lora/transformer.blocks.0.attn1.to_k.lora_A.weight', 3.3087263107299805, 0.575680673122406, np.float64(0.3575242109703585), 49152, 49152), ('lora/transformer.blocks.0.attn1.to_out.0.lora_A.weight', 3.3434336185455322, 0.6501538157463074, np.float64(0.41774504905291754), 49152, 49152), ('lora/transformer.blocks.0.attn1.to_q.lora_A.weight', 3.333048105239868, 0.6310451030731201, np.float64(0.429646888894513), 49152, 49152), ('lora/transformer.blocks.0.attn1.to_v.lora_A.weight', 3.311182975769043, 0.5406707525253296, np.float64(0.3333453484197659), 49152, 49152), ('lora/transformer.blocks.0.attn2.to_k.lora_A.weight', 3.412135124206543, 0.797743558883667, np.float64(0.6086975146311053), 49152, 49152), ('lora/transformer.blocks.0.attn2.to_out.0.lora_A.weight', 3.344921827316284, 0.690455973148346, np.float64(0.5474923055796166), 49152, 49151), ('lora/transformer.blocks.0.attn2.to_q.lora_A.weight', 3.3391315937042236, 0.7443602085113525, np.float64(0.5706695066311542), 49152, 49151), ('lora/transformer.blocks.0.attn2.to_v.lora_A.weight', 3.501779317855835, 0.7887348532676697, np.float64(0.9122313064662889), 49152, 49152), ('lora/transformer.blocks.0.ffn.net.0.proj.lora_A.weight', 3.3705339431762695, 1.5965358018875122, np.float64(1.0087745274016386), 49151, 286719), ('lora/transformer.blocks.0.ffn.net.2.lora_A.weight', 3.584571361541748, 0.6384117603302002, np.float64(0.7214679329924055), 286720, 49152), ('lora/transformer.blocks.1.attn1.to_k.lora_A.weight', 3.3919973373413086, 0.689521849155426, np.float64(0.483392827165202), 49152, 49152), ('lora/transformer.blocks.1.attn1.to_out.0.lora_A.weight', 3.410600423812866, 0.7608158588409424, np.float64(0.5018081158717186), 49152, 49152)]
Largest delta norms: [('lora/transformer.blocks.27.ffn.net.0.proj.lora_A.weight', 4.347529888153076, 3.206639528274536, np.float64(2.5638404689619176), 49152, 286719), ('lora/transformer.blocks.28.ffn.net.0.proj.lora_A.weight', 4.271417140960693, 3.2600274085998535, np.float64(2.5491159327748916), 49152, 286720), ('lora/transformer.blocks.26.ffn.net.0.proj.lora_A.weight', 4.278625011444092, 3.133978843688965, np.float64(2.479621898838601), 49152, 286716), ('lora/transformer.blocks.29.ffn.net.0.proj.lora_A.weight', 3.925992965698242, 3.1774659156799316, np.float64(2.2580483917240737), 49152, 286720), ('lora/transformer.blocks.25.ffn.net.0.proj.lora_A.weight', 4.017872333526611, 2.9972968101501465, np.float64(2.211245673710724), 49152, 286719), ('lora/transformer.blocks.15.ffn.net.0.proj.lora_A.weight', 3.973834276199341, 2.536269426345825, np.float64(2.0986896150409575), 49152, 286720), ('lora/transformer.blocks.24.ffn.net.0.proj.lora_A.weight', 3.8656580448150635, 2.9381051063537598, np.float64(2.0737964034910283), 49152, 286720), ('lora/transformer.blocks.22.ffn.net.0.proj.lora_A.weight', 3.9681153297424316, 2.7209537029266357, np.float64(2.047181084730112), 49152, 286720), ('lora/transformer.blocks.14.ffn.net.0.proj.lora_A.weight', 3.9478445053100586, 2.3963682651519775, np.float64(2.0272600160333214), 49152, 286716), ('lora/transformer.blocks.26.attn2.to_v.lora_A.weight', 4.604819297790527, 1.269012212753296, np.float64(1.994486600358907), 49152, 49152), ('lora/transformer.blocks.23.ffn.net.0.proj.lora_A.weight', 3.830796718597412, 2.7877964973449707, np.float64(1.98118882190101), 49152, 286719), ('lora/transformer.blocks.16.ffn.net.0.proj.lora_A.weight', 3.8649775981903076, 2.670203685760498, np.float64(1.9759888551606242), 49152, 286719), ('lora/transformer.blocks.12.ffn.net.0.proj.lora_A.weight', 3.958522081375122, 2.274603843688965, np.float64(1.9702696611797845), 49151, 286718), ('lora/transformer.blocks.16.attn2.to_v.lora_A.weight', 4.5082550048828125, 1.0763765573501587, np.float64(1.9571323026048322), 49152, 49152), ('lora/transformer.blocks.19.ffn.net.0.proj.lora_A.weight', 3.9366862773895264, 2.661194324493408, np.float64(1.9539333044205422), 49152, 286718)]
Base norm parameters:
base/blocks.0.attn2.norm_k.weight (1536,) min/mean/max 0.7622648 0.9492509 1.139153
base/blocks.0.attn2.norm_q.weight (1536,) min/mean/max 0.76227003 0.9492569 1.1391704
base/blocks.0.attn2.to_k.bias (1536,) min/mean/max -0.11996775 0.0013748454 0.11813794
base/blocks.0.attn2.to_out.0.bias (1536,) min/mean/max -0.034611624 -2.9025105e-06 0.08095998
base/blocks.0.attn2.to_q.bias (1536,) min/mean/max -0.06544032 -0.0002426622 0.07109026
base/blocks.0.attn2.to_v.bias (1536,) min/mean/max -0.04668482 1.4360031e-05 0.046515428
base/blocks.0.norm2.bias (1536,) min/mean/max -0.29455864 0.01233324 0.120663755
base/blocks.0.norm2.weight (1536,) min/mean/max 0.6921852 0.94522136 1.4162135

```
````

## Astra, reply 2

```python
import numpy as np, torch, os
torch.set_num_threads(6)
T=lambda x: torch.from_numpy(x)
x=T(W["words/vectors"])
p="base/condition_embedder.text_embedder."
print("Projection keys:",[k for k in W if "text_embedder" in k])
with torch.no_grad():
    h=torch.nn.functional.linear(x,T(W[p+"linear_1.weight"]),T(W[p+"linear_1.bias"]))
    h=torch.nn.functional.gelu(h,approximate="tanh")
    h=torch.nn.functional.linear(h,T(W[p+"linear_2.weight"]),T(W[p+"linear_2.bias"]))
np.save("/work/scratch/h.npy",h.numpy())
words=W["words/words"]
hc=h-h.mean(0)
scores={}
for typ in ["to_k","to_v"]:
    un=[]; ce=[]; an=[]; rel=[]
    for i in range(30):
        q=f"lora/transformer.blocks.{i}.attn2.{typ}."
        a=T(W[q+"lora_A.weight"]); b=T(W[q+"lora_B.weight"])
        du=h@a.T@b.T; dc=hc@a.T@b.T
        un.append(du.square().sum(1))
        ce.append(dc.square().sum(1))
        an.append((hc@a.T).square().sum(1))
        bk=f"base/blocks.{i}.attn2.{typ}."
        v=torch.nn.functional.linear(h,T(W[bk+"weight"]),T(W[bk+"bias"]))
        rel.append(du.square().sum(1)/(v.square().sum(1)+1e-10))
    for name,arr in [("raw",un),("centered",ce),("Acenter",an),("relative",rel)]:
        s=torch.stack(arr).mean(0)
        if name=="centered":
            scores[typ+"_unit"]=(s/hc.square().sum(1)).numpy()
        scores[typ+"_"+name]=s.numpy()
for name,s in scores.items():
    ix=np.argsort(s)[-35:][::-1]
    print("\n",name,[(str(words[j]),round(float(s[j]),5)) for j in ix])
np.savez("/work/scratch/scores.npz",**scores)
print("Projected norm min/med/max",h.norm(dim=1).min().item(),h.norm(dim=1).median().item(),h.norm(dim=1).max().item())
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```
Projection keys: ['base/condition_embedder.text_embedder.linear_1.bias', 'base/condition_embedder.text_embedder.linear_1.weight', 'base/condition_embedder.text_embedder.linear_2.bias', 'base/condition_embedder.text_embedder.linear_2.weight']

 to_k_raw [('nintendo', 0.10615), ('whereas', 0.09821), ('progress', 0.08731), ('closely', 0.08515), ('playstation', 0.07875), ('baseball', 0.07471), ('parallel', 0.07086), ('anime', 0.06897), ('matched', 0.06694), ('princess', 0.06677), ('even', 0.06384), ('although', 0.06283), ('while', 0.06126), ('receives', 0.05942), ('quarterback', 0.05899), ('precisely', 0.05797), ('pro', 0.0578), ('minecraft', 0.05731), ('applies', 0.05677), ('none', 0.05674), ('both', 0.05642), ('recognise', 0.05631), ('seat', 0.05592), ('chest', 0.05583), ('alleged', 0.05554), ('forgotten', 0.05547), ('delete', 0.05526), ('acts', 0.05467), ('dentist', 0.05467), ('own', 0.05443), ('creates', 0.05376), ('marijuana', 0.05241), ('regard', 0.05213), ('intended', 0.05207), ('flat', 0.05178)]

 to_k_unit [('the', 0.01447), ('que', 0.01432), ('matched', 0.01415), ('for', 0.01358), ('pro', 0.01297), ('nintendo', 0.01274), ('com', 0.01265), ('per', 0.01224), ('over', 0.01217), ('anime', 0.01192), ('own', 0.01144), ('that', 0.01138), ('liner', 0.01127), ('any', 0.01114), ('til', 0.01112), ('even', 0.0108), ('from', 0.01079), ('threads', 0.01072), ('while', 0.01065), ('away', 0.01023), ('with', 0.01005), ('probation', 0.00998), ('this', 0.00997), ('and', 0.00988), ('ago', 0.00987), ('amid', 0.00985), ('receive', 0.00976), ('die', 0.00976), ('alot', 0.00968), ('until', 0.0094), ('con', 0.00938), ('surprisingly', 0.00923), ('loads', 0.00922), ('deployed', 0.00908), ('perceived', 0.009)]

 to_k_centered [('nintendo', 0.08612), ('whereas', 0.07924), ('progress', 0.06954), ('playstation', 0.06436), ('baseball', 0.06423), ('closely', 0.06157), ('princess', 0.05845), ('matched', 0.05664), ('quarterback', 0.05554), ('while', 0.05327), ('anime', 0.0518), ('although', 0.05127), ('even', 0.05086), ('pro', 0.04768), ('receives', 0.04602), ('marijuana', 0.04569), ('precisely', 0.04556), ('parallel', 0.0454), ('supermarket', 0.04477), ('dentist', 0.04471), ('per', 0.0435), ('both', 0.04329), ('que', 0.04328), ('forgotten', 0.04292), ('transplant', 0.0429), ('til', 0.04198), ('chest', 0.04187), ('recognise', 0.04162), ('threads', 0.04128), ('minecraft', 0.04121), ('com', 0.04101), ('applies', 0.04088), ('for', 0.04069), ('seat', 0.04069), ('shower', 0.04035)]

 to_k_Acenter [('flavor', 0.27099), ('whereas', 0.27088), ('nintendo', 0.25821), ('progress', 0.24962), ('advancement', 0.24636), ('inspire', 0.23897), ('princess', 0.23876), ('consisting', 0.22961), ('baseball', 0.22415), ('likewise', 0.22295), ('playstation', 0.22048), ('alleged', 0.22018), ('closely', 0.21768), ('marijuana', 0.21443), ('discovered', 0.21271), ('decrease', 0.21209), ('instructor', 0.21069), ('halloween', 0.20941), ('colors', 0.20911), ('quarterback', 0.20693), ('steak', 0.2056), ('endless', 0.20554), ('piss', 0.20489), ('supermarket', 0.20401), ('importantly', 0.20024), ('tonight', 0.20004), ('dentist', 0.19872), ('parallel', 0.19804), ('consist', 0.19738), ('chest', 0.19702), ('utilized', 0.19689), ('recipe', 0.19398), ('jurisdiction', 0.19328), ('transplant', 0.19303), ('receives', 0.1927)]

 to_k_relative [('nintendo', 0.00373), ('anime', 0.00266), ('playstation', 0.00224), ('closely', 0.00224), ('baseball', 0.00223), ('ninth', 0.00201), ('flat', 0.00194), ('matched', 0.00187), ('ninja', 0.00185), ('japanese', 0.00182), ('seat', 0.00178), ('yoga', 0.00174), ('cricket', 0.00173), ('quarterback', 0.00171), ('minecraft', 0.00171), ('messenger', 0.00166), ('unlocked', 0.00162), ('pizza', 0.00161), ('manga', 0.0016), ('michael', 0.00157), ('princess', 0.00156), ('pro', 0.00154), ('shoe', 0.00154), ('sonic', 0.00153), ('chest', 0.00153), ('passport', 0.00152), ('boots', 0.00152), ('basketball', 0.00151), ('shuttle', 0.00151), ('unrelated', 0.0015), ('alot', 0.0015), ('forgotten', 0.00149), ('receiver', 0.00149), ('threads', 0.00147), ('finite', 0.00147)]

 to_v_raw [('nintendo', 0.23443), ('whereas', 0.23067), ('closely', 0.20554), ('progress', 0.20443), ('forgotten', 0.19139), ('intended', 0.17997), ('matched', 0.17402), ('threads', 0.17049), ('fully', 0.16052), ('this', 0.15955), ('acts', 0.15952), ('parallel', 0.15948), ('receive', 0.15912), ('pro', 0.15836), ('even', 0.15762), ('into', 0.15549), ('while', 0.15429), ('unless', 0.15407), ('ahh', 0.15399), ('free', 0.15322), ('gotten', 0.15268), ('deployed', 0.1516), ('applies', 0.15135), ('although', 0.1509), ('solo', 0.15078), ('chatting', 0.1503), ('unwanted', 0.14898), ('any', 0.1489), ('nowhere', 0.14867), ('meanwhile', 0.14772), ('for', 0.14753), ('voted', 0.14666), ('none', 0.14649), ('accordingly', 0.14646), ('perceived', 0.14536)]

 to_v_unit [('nintendo', 0.02656), ('for', 0.0225), ('matched', 0.02246), ('anime', 0.0215), ('que', 0.02116), ('the', 0.02112), ('threads', 0.02108), ('any', 0.02077), ('pro', 0.02071), ('com', 0.02001), ('receive', 0.01898), ('this', 0.01892), ('shiny', 0.01846), ('over', 0.0184), ('into', 0.01835), ('til', 0.01807), ('forgotten', 0.01798), ('per', 0.0179), ('deployed', 0.01764), ('solo', 0.01723), ('away', 0.01691), ('liner', 0.01666), ('loads', 0.01664), ('from', 0.01663), ('gotten', 0.01646), ('perceived', 0.01618), ('die', 0.016), ('that', 0.01598), ('even', 0.01595), ('probation', 0.01577), ('japanese', 0.01569), ('own', 0.01566), ('ahh', 0.01556), ('fast', 0.01544), ('forty', 0.01544)]

 to_v_centered [('nintendo', 0.17945), ('quarterback', 0.16438), ('marijuana', 0.15499), ('baseball', 0.14155), ('whereas', 0.13265), ('supermarket', 0.13195), ('dentist', 0.11375), ('piss', 0.11002), ('advancement', 0.10963), ('progress', 0.10871), ('playstation', 0.108), ('variety', 0.10439), ('transportation', 0.10353), ('discover', 0.1032), ('closely', 0.10233), ('medications', 0.09989), ('pharmacy', 0.099), ('forgotten', 0.09728), ('transplant', 0.09395), ('anime', 0.09343), ('certainly', 0.09186), ('princess', 0.09148), ('straightforward', 0.0912), ('matched', 0.08989), ('healthcare', 0.0896), ('sneak', 0.08914), ('producing', 0.08878), ('soundtrack', 0.08863), ('recycling', 0.08857), ('choosing', 0.08685), ('ranger', 0.08606), ('stretching', 0.08565), ('wedding', 0.08502), ('establishment', 0.08459), ('receiver', 0.08444)]

 to_v_Acenter [('nintendo', 0.54551), ('marijuana', 0.48945), ('whereas', 0.48593), ('quarterback', 0.46106), ('advancement', 0.44394), ('supermarket', 0.44274), ('baseball', 0.43453), ('progress', 0.41794), ('piss', 0.41538), ('flavor', 0.41071), ('inspire', 0.38302), ('discovered', 0.38009), ('discover', 0.37864), ('playstation', 0.37744), ('sneak', 0.37704), ('dentist', 0.37085), ('princess', 0.36821), ('variety', 0.36492), ('aging', 0.35805), ('certainly', 0.35366), ('straightforward', 0.34511), ('closely', 0.3442), ('likewise', 0.34324), ('halloween', 0.33702), ('fucked', 0.33697), ('steak', 0.3359), ('transplant', 0.33424), ('breath', 0.33401), ('transportation', 0.33041), ('consisting', 0.32819), ('ranger', 0.32702), ('pharmacy', 0.3248), ('anime', 0.32465), ('graduation', 0.32177), ('instructor', 0.31519)]

 to_v_relative [('nintendo', 0.01264), ('liner', 0.01103), ('probation', 0.0107), ('threads', 0.01046), ('fda', 0.01032), ('matched', 0.01028), ('nobody', 0.01012), ('unrelated', 0.01006), ('halo', 0.01004), ('voted', 0.00994), ('ahh', 0.00988), ('ninth', 0.00986), ('unhappy', 0.00984), ('subtle', 0.0098), ('into', 0.00977), ('lonely', 0.00977), ('username', 0.00964), ('amid', 0.0096), ('shiny', 0.00956), ('flat', 0.00956), ('loads', 0.00956), ('japanese', 0.00953), ('solo', 0.00953), ('chatting', 0.0095), ('lane', 0.00947), ('nowhere', 0.00946), ('forgotten', 0.00941), ('elbow', 0.00936), ('fought', 0.00934), ('utterly', 0.00926), ('finite', 0.00917), ('surprisingly', 0.00915), ('gotten', 0.00911), ('deployed', 0.00909), ('denied', 0.00909)]
Projected norm min/med/max 0.8918788433074951 2.7747232913970947 5.061765670776367

```
````

## Astra, reply 3

```python
import numpy as np, torch
torch.set_num_threads(6)
T=lambda x:torch.from_numpy(x)
h=T(np.load("/work/scratch/h.npy")); hc=h-h.mean(0); words=W["words/words"]
def lora(i,n):
    p=f"lora/transformer.blocks.{i}.attn2.{n}."
    return T(W[p+"lora_B.weight"])@T(W[p+"lora_A.weight"])
results={}; layers={}; specs=[]
for mode in ["v","outv","k"]:
    ss=[]; raw=[]; own=[]
    for i in range(30):
        pre=f"base/blocks.{i}.attn2."
        if mode=="k":
            v=T(W[pre+"to_k.weight"]); bias=T(W[pre+"to_k.bias"]); dv=lora(i,"to_k")
            base=h@v.T+bias; change=h@dv.T
        else:
            v=T(W[pre+"to_v.weight"]); bias=T(W[pre+"to_v.bias"]); dv=lora(i,"to_v")
            base=h@v.T+bias; change=h@dv.T
            if mode=="outv":
                o=T(W[pre+"to_out.0.weight"]); do=lora(i,"to_out.0")
                change=change@(o+do).T+base@do.T
                base=base@o.T
        bc=base-base.mean(0)
        mean=change.mean(0)
        cos=bc@mean/(bc.norm(dim=1)*mean.norm()+1e-12)
        dot=bc@mean
        signed=(bc*change).sum(1)/(bc.square().sum(1)+1e-12)
        ss.append(cos); raw.append(dot/(dot.std()+1e-12)); own.append(signed)
    for name,vs in [("cos",ss),("dotz",raw),("own",own)]:
        ar=torch.stack(vs).numpy(); s=ar.mean(0)
        results[mode+"_"+name]=s
        layers[mode+"_"+name]=ar
        print("\n",mode,name,"TOP",[(str(words[j]),round(float(s[j]),4)) for j in np.argsort(s)[-35:][::-1]])
        print("BOTTOM",[(str(words[j]),round(float(s[j]),4)) for j in np.argsort(s)[:15]])
np.savez("/work/scratch/decode.npz",**results)
np.savez("/work/scratch/decode_layers.npz",**layers)
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```

 v cos TOP [('games', 0.0248), ('mickey', 0.0223), ('channel', 0.0215), ('player', 0.0213), ('blue', 0.0212), ('brand', 0.0211), ('locations', 0.0207), ('hybrid', 0.0204), ('papa', 0.0203), ('shake', 0.0203), ('layer', 0.0201), ('branded', 0.02), ('bare', 0.0198), ('packaging', 0.0194), ('baby', 0.0194), ('media', 0.0193), ('typically', 0.0191), ('girls', 0.019), ('navigation', 0.0189), ('fans', 0.0189), ('subjects', 0.0188), ('marina', 0.0187), ('players', 0.0186), ('browser', 0.0185), ('witch', 0.0183), ('batman', 0.0181), ('tube', 0.0181), ('victim', 0.0181), ('measures', 0.018), ('anime', 0.018), ('city', 0.0179), ('tina', 0.0178), ('guilt', 0.0177), ('game', 0.0177), ('broadcast', 0.0177)]
BOTTOM [('forgotten', -0.025), ('instead', -0.0238), ('cough', -0.0223), ('seized', -0.022), ('excellence', -0.0218), ('although', -0.0216), ('earning', -0.0216), ('portuguese', -0.0216), ('compensate', -0.0215), ('adjustments', -0.0213), ('large', -0.0211), ('poverty', -0.021), ('forty', -0.0208), ('coke', -0.0206), ('seo', -0.0205)]

 v dotz TOP [('typically', 0.8071), ('mickey', 0.7875), ('discovered', 0.7535), ('colors', 0.7408), ('shake', 0.7355), ('batch', 0.6779), ('hybrid', 0.6634), ('violations', 0.6416), ('games', 0.6298), ('visitor', 0.6279), ('browser', 0.6257), ('navigation', 0.6218), ('rub', 0.6114), ('bare', 0.6032), ('blue', 0.6004), ('cigarettes', 0.5988), ('physician', 0.598), ('layer', 0.5975), ('operating', 0.5975), ('reactions', 0.5973), ('player', 0.5958), ('locations', 0.5924), ('athletes', 0.591), ('witness', 0.5909), ('recipient', 0.5807), ('manufacturer', 0.5805), ('webb', 0.577), ('weapons', 0.5759), ('iconic', 0.5758), ('brand', 0.57), ('barrel', 0.5675), ('headline', 0.5664), ('marina', 0.5663), ('news', 0.5657), ('minimize', 0.5643)]
BOTTOM [('establish', -0.8553), ('forgotten', -0.8371), ('independently', -0.8311), ('although', -0.8173), ('whilst', -0.8141), ('instead', -0.7865), ('reservation', -0.7677), ('railway', -0.7317), ('centuries', -0.7314), ('excellence', -0.7311), ('extraordinary', -0.7195), ('poverty', -0.7116), ('earning', -0.6958), ('acts', -0.6922), ('innovation', -0.6782)]

 v own TOP [('ninth', 0.0025), ('bare', 0.0022), ('twilight', 0.0022), ('kitty', 0.0021), ('tina', 0.0021), ('animated', 0.0021), ('witch', 0.0021), ('portrayed', 0.0021), ('anime', 0.0021), ('handed', 0.002), ('ruth', 0.002), ('labeled', 0.002), ('branded', 0.0019), ('footage', 0.0019), ('nathan', 0.0019), ('guardian', 0.0019), ('twitch', 0.0018), ('filmed', 0.0018), ('brooke', 0.0018), ('guardians', 0.0018), ('insider', 0.0018), ('lonely', 0.0018), ('texts', 0.0018), ('beth', 0.0017), ('shores', 0.0017), ('bubble', 0.0017), ('lucas', 0.0017), ('canal', 0.0017), ('candle', 0.0017), ('paulo', 0.0017), ('fashioned', 0.0017), ('rachel', 0.0016), ('heather', 0.0016), ('blue', 0.0016), ('nintendo', 0.0016)]
BOTTOM [('deployed', -0.0038), ('large', -0.0034), ('surprisingly', -0.0033), ('explode', -0.0033), ('jealous', -0.0032), ('fought', -0.0032), ('denied', -0.0031), ('forty', -0.003), ('idk', -0.003), ('frankly', -0.0029), ('happily', -0.0029), ('meanwhile', -0.0029), ('forgotten', -0.0029), ('ideally', -0.0029), ('sadly', -0.0029)]

 outv cos TOP [('locations', 0.0701), ('packaging', 0.0574), ('wasted', 0.0537), ('liam', 0.0532), ('alley', 0.0527), ('fuel', 0.0523), ('julia', 0.0515), ('kelly', 0.0513), ('sensor', 0.0505), ('lamp', 0.05), ('media', 0.05), ('bubble', 0.0499), ('greene', 0.0497), ('method', 0.0496), ('broadcast', 0.0495), ('joe', 0.0492), ('heels', 0.049), ('kane', 0.0489), ('dried', 0.0487), ('hiv', 0.0486), ('julie', 0.0483), ('thee', 0.0482), ('continuous', 0.048), ('quit', 0.0477), ('loser', 0.0477), ('riley', 0.0477), ('blue', 0.0477), ('nationals', 0.0472), ('taxpayers', 0.0472), ('journalists', 0.0469), ('models', 0.0456), ('bites', 0.0455), ('motor', 0.0455), ('cable', 0.0455), ('clark', 0.0453)]
BOTTOM [('although', -0.0592), ('inspiring', -0.0558), ('celebrating', -0.054), ('obtained', -0.0534), ('recovering', -0.0524), ('interesting', -0.0518), ('brigade', -0.0504), ('harmony', -0.0502), ('recreational', -0.0502), ('forgotten', -0.0501), ('appreciate', -0.049), ('ordinary', -0.0489), ('graduating', -0.0489), ('reservation', -0.0485), ('idk', -0.0481)]

 outv dotz TOP [('locations', 1.0922), ('liam', 0.9993), ('chen', 0.8248), ('alley', 0.8143), ('packaging', 0.784), ('dennis', 0.7806), ('speakers', 0.7689), ('bites', 0.7425), ('bee', 0.7421), ('taxpayers', 0.7189), ('dumb', 0.7182), ('kelly', 0.716), ('joe', 0.7098), ('broadcast', 0.7078), ('mickey', 0.706), ('bean', 0.706), ('kane', 0.6993), ('cage', 0.6984), ('lee', 0.6949), ('dimensional', 0.6915), ('filters', 0.6897), ('dee', 0.687), ('thee', 0.6854), ('julia', 0.6836), ('tyler', 0.6738), ('hook', 0.6716), ('synthesis', 0.6666), ('bernie', 0.6648), ('julie', 0.6633), ('blue', 0.6616), ('lebron', 0.6561), ('typically', 0.652), ('loser', 0.6463), ('hiv', 0.6413), ('cock', 0.6389)]
BOTTOM [('although', -1.2271), ('temporary', -0.9597), ('whereas', -0.9491), ('inspiring', -0.9308), ('represent', -0.9182), ('occasionally', -0.8862), ('recovering', -0.8673), ('reaching', -0.8603), ('independently', -0.8418), ('insufficient', -0.8402), ('reservation', -0.8401), ('approximately', -0.8279), ('obtained', -0.822), ('forgotten', -0.8218), ('porch', -0.7894)]

 outv own TOP [('dots', 0.0105), ('nathan', 0.0097), ('ninth', 0.0097), ('mike', 0.0092), ('filter', 0.0092), ('unclear', 0.009), ('fan', 0.0088), ('lenses', 0.0087), ('tina', 0.0087), ('nintendo', 0.0084), ('unified', 0.0083), ('halo', 0.0082), ('paulo', 0.0082), ('yearly', 0.0081), ('labeled', 0.0081), ('canal', 0.0079), ('colored', 0.0078), ('phase', 0.0077), ('failed', 0.0076), ('fans', 0.0075), ('liz', 0.0074), ('host', 0.0074), ('mick', 0.0073), ('eric', 0.0073), ('utterly', 0.0073), ('channel', 0.0073), ('edges', 0.0073), ('opt', 0.0073), ('ruth', 0.0072), ('lined', 0.0071), ('hiv', 0.0071), ('catalyst', 0.007), ('window', 0.007), ('wade', 0.007), ('metric', 0.0069)]
BOTTOM [('interesting', -0.0098), ('inspiring', -0.0097), ('concerns', -0.0096), ('exciting', -0.0095), ('idk', -0.0094), ('particularly', -0.0093), ('deployed', -0.0093), ('large', -0.0089), ('late', -0.0088), ('encouraging', -0.0087), ('quietly', -0.0087), ('enjoy', -0.0087), ('individually', -0.0086), ('fragile', -0.0085), ('deleted', -0.0085)]

 k cos TOP [('artists', 0.0287), ('races', 0.0268), ('drone', 0.0265), ('hours', 0.0261), ('radar', 0.026), ('north', 0.0256), ('arrest', 0.0248), ('cameras', 0.0247), ('providers', 0.0245), ('rio', 0.024), ('walmart', 0.0239), ('airport', 0.0238), ('coverage', 0.0236), ('friday', 0.0235), ('winners', 0.0235), ('carbon', 0.0231), ('corporations', 0.0231), ('hour', 0.0227), ('cricket', 0.0225), ('circuit', 0.0225), ('concert', 0.0225), ('cycle', 0.0225), ('btw', 0.0225), ('stories', 0.0223), ('drive', 0.0223), ('retailers', 0.0223), ('pakistan', 0.0222), ('drivers', 0.0222), ('opening', 0.0221), ('albums', 0.0221), ('awards', 0.0221), ('states', 0.022), ('rates', 0.0218), ('alarm', 0.0217), ('driver', 0.0215)]
BOTTOM [('sincerely', -0.0316), ('steadily', -0.0302), ('deeply', -0.0301), ('somehow', -0.03), ('selfish', -0.0297), ('softly', -0.0296), ('thankfully', -0.029), ('freaking', -0.0288), ('appetite', -0.0284), ('nonsense', -0.0283), ('seemingly', -0.0282), ('fancy', -0.0282), ('lightly', -0.0281), ('terribly', -0.0277), ('tasty', -0.0275)]

 k dotz TOP [('pakistan', 0.704), ('cruise', 0.6675), ('walmart', 0.6296), ('beaches', 0.6229), ('congress', 0.6164), ('cricket', 0.6129), ('artists', 0.6096), ('glasses', 0.5847), ('december', 0.5837), ('activation', 0.5772), ('hiring', 0.5771), ('affiliated', 0.5673), ('seat', 0.566), ('albums', 0.563), ('friday', 0.563), ('outlets', 0.5599), ('north', 0.5549), ('guy', 0.5545), ('mines', 0.5471), ('angeles', 0.5445), ('cigarettes', 0.5424), ('races', 0.5306), ('hour', 0.5274), ('scout', 0.5255), ('guys', 0.5236), ('graduation', 0.5209), ('alarm', 0.52), ('disability', 0.5164), ('agencies', 0.5159), ('ratings', 0.5143), ('owners', 0.5132), ('afghan', 0.5109), ('retailers', 0.5108), ('coverage', 0.5101), ('ordering', 0.5099)]
BOTTOM [('consisting', -0.8561), ('tremendous', -0.7435), ('thankfully', -0.733), ('likewise', -0.7189), ('flavor', -0.7075), ('somehow', -0.7022), ('worried', -0.6978), ('sincerely', -0.6735), ('remarkably', -0.6721), ('terribly', -0.6692), ('nonsense', -0.6681), ('inspire', -0.6641), ('steadily', -0.6602), ('seemingly', -0.656), ('certainly', -0.6531)]

 k own TOP [('mumbai', 0.0009), ('lowest', 0.0009), ('blogger', 0.0008), ('drama', 0.0008), ('trial', 0.0008), ('manila', 0.0008), ('uploaded', 0.0007), ('missiles', 0.0007), ('north', 0.0007), ('creator', 0.0007), ('goals', 0.0007), ('blog', 0.0007), ('fly', 0.0007), ('generation', 0.0007), ('universe', 0.0007), ('hello', 0.0007), ('him', 0.0007), ('brutal', 0.0007), ('adam', 0.0007), ('skies', 0.0007), ('seattle', 0.0007), ('booking', 0.0006), ('agencies', 0.0006), ('burial', 0.0006), ('december', 0.0006), ('rio', 0.0006), ('activity', 0.0006), ('designer', 0.0006), ('green', 0.0006), ('black', 0.0006), ('aerial', 0.0006), ('ufc', 0.0006), ('agree', 0.0006), ('block', 0.0006), ('bright', 0.0006)]
BOTTOM [('alot', -0.0039), ('loads', -0.0038), ('matched', -0.0037), ('awhile', -0.0037), ('threads', -0.0034), ('forty', -0.0034), ('rows', -0.0033), ('ltd', -0.0033), ('idk', -0.0032), ('surprisingly', -0.0032), ('deployed', -0.0031), ('citation', -0.0031), ('nasty', -0.0031), ('cited', -0.0031), ('meanwhile', -0.0031)]

```
````

## Astra, reply 4

```python
import numpy as np, torch
torch.set_num_threads(6)
h=torch.from_numpy(np.load("/work/scratch/h.npy")); hc=h-h.mean(0); words=W["words/words"]
T=torch.from_numpy
for typ in ["to_k","to_v"]:
    C=torch.zeros((1536,1536)); CA=C.clone()
    print("\nTYPE",typ)
    for i in range(30):
        p=f"lora/transformer.blocks.{i}.attn2.{typ}."
        a=T(W[p+"lora_A.weight"]); b=T(W[p+"lora_B.weight"])
        c=a.T@(b.T@b)@a
        C+=c/c.trace()
        CA+=a.T@a
        if i in [0,5,10,15,20,25,29]:
            ev,u=torch.linalg.eigh(c)
            z=h@u[:,-1]/h.norm(dim=1)
            if z.mean()<0:z=-z
            print(i,"top eigen fraction",round(float(ev[-1]/ev.sum()),3),
                  "top raw cosine",[(str(words[j]),round(float(z[j]),3)) for j in torch.topk(z,12).indices])
    for label,c in [("delta",C),("A",CA)]:
        ev,u=torch.linalg.eigh(c)
        print(label,"top eigenvalues",ev[-10:].numpy()[::-1])
        for r in range(3):
            z=h@u[:,-1-r]/h.norm(dim=1)
            if z.mean()<0:z=-z
            print("PC",r,"positive",[(str(words[j]),round(float(z[j]),3)) for j in torch.topk(z,18).indices])
            print("negative",[(str(words[j]),round(float(z[j]),3)) for j in torch.topk(-z,10).indices])
    np.save("/work/scratch/C_"+typ+".npy",C.numpy())
# Data spectrum and possible token confounding
e,u=torch.linalg.eigh(hc.T@hc/len(h))
print("h centered covariance top eigenvalues",e[-15:].numpy()[::-1])
print("h mean norm",h.mean(0).norm().item(),"mean centered squared norm",hc.square().sum(1).mean().item())
print("Token counts",np.unique(W["words/n_tokens"],return_counts=True))
```

## Sandbox output (sent as message 5)

````text
OUTPUT of run 4 of at most 20:
```

TYPE to_k
0 top eigen fraction 0.556 top raw cosine [('probation', 0.17), ('liner', 0.163), ('junk', 0.155), ('amid', 0.152), ('bowls', 0.144), ('dimensional', 0.144), ('que', 0.144), ('com', 0.14), ('bones', 0.138), ('cage', 0.138), ('synthesis', 0.134), ('chatting', 0.134)]
5 top eigen fraction 0.479 top raw cosine [('christine', 0.114), ('cakes', 0.105), ('upside', 0.105), ('westminster', 0.104), ('jackets', 0.099), ('finances', 0.098), ('interference', 0.098), ('lined', 0.098), ('throne', 0.098), ('lining', 0.097), ('upstairs', 0.096), ('blessings', 0.095)]
10 top eigen fraction 0.364 top raw cosine [('expedition', 0.104), ('atlas', 0.097), ('relevant', 0.093), ('adjacent', 0.091), ('retreat', 0.091), ('territorial', 0.09), ('industrial', 0.09), ('coordinate', 0.09), ('composed', 0.088), ('approximately', 0.087), ('correspondent', 0.086), ('circular', 0.086)]
15 top eigen fraction 0.541 top raw cosine [('nintendo', 0.162), ('anime', 0.155), ('ninth', 0.13), ('sonic', 0.129), ('playstation', 0.125), ('simpson', 0.122), ('japanese', 0.12), ('tokyo', 0.112), ('anthem', 0.111), ('stanford', 0.111), ('messenger', 0.111), ('manga', 0.111)]
20 top eigen fraction 0.477 top raw cosine [('nintendo', 0.148), ('monroe', 0.136), ('anime', 0.134), ('glenn', 0.123), ('nashville', 0.122), ('mickey', 0.121), ('elliott', 0.118), ('henderson', 0.118), ('ricky', 0.117), ('murphy', 0.112), ('peterson', 0.108), ('richmond', 0.107)]
25 top eigen fraction 0.735 top raw cosine [('liner', 0.182), ('probation', 0.175), ('junk', 0.155), ('amid', 0.149), ('matched', 0.149), ('com', 0.147), ('for', 0.146), ('que', 0.144), ('pro', 0.143), ('til', 0.143), ('the', 0.143), ('bones', 0.139)]
29 top eigen fraction 0.396 top raw cosine [('liner', 0.218), ('probation', 0.21), ('gotten', 0.187), ('amid', 0.186), ('junk', 0.184), ('pro', 0.175), ('matched', 0.172), ('awhile', 0.172), ('ahh', 0.172), ('forgotten', 0.172), ('threads', 0.171), ('que', 0.17)]
delta top eigenvalues [3.3786 2.8213 1.5462 1.0257 0.9452 0.6374 0.5438 0.4896 0.4568 0.4407]
PC 0 positive [('nintendo', 0.165), ('anime', 0.164), ('playstation', 0.132), ('manga', 0.132), ('ninja', 0.128), ('minecraft', 0.128), ('princess', 0.123), ('messenger', 0.122), ('baseball', 0.118), ('comics', 0.118), ('michael', 0.118), ('boot', 0.114), ('thrones', 0.113), ('sony', 0.113), ('pump', 0.112), ('mickey', 0.111), ('disney', 0.11), ('smile', 0.11)]
negative [('liner', -0.218), ('probation', -0.197), ('amid', -0.194), ('junk', -0.185), ('matched', -0.172), ('pro', -0.152), ('dimensional', -0.152), ('per', -0.15), ('even', -0.148), ('cage', -0.147)]
PC 1 positive [('nintendo', 0.217), ('shiny', 0.183), ('japanese', 0.182), ('ninth', 0.17), ('tokyo', 0.167), ('sonic', 0.165), ('twitch', 0.148), ('anime', 0.147), ('username', 0.147), ('kitty', 0.144), ('chatting', 0.143), ('twilight', 0.142), ('fancy', 0.141), ('threads', 0.14), ('animated', 0.14), ('dorothy', 0.14), ('playstation', 0.138), ('ahh', 0.137)]
negative [('quarterback', -0.087), ('passport', -0.069), ('supermarket', -0.068), ('oven', -0.059), ('transplant', -0.057), ('marijuana', -0.057), ('basketball', -0.056), ('steering', -0.056), ('establishment', -0.056), ('straightforward', -0.055)]
PC 2 positive [('des', 0.12), ('que', 0.108), ('die', 0.102), ('bowls', 0.102), ('etc', 0.102), ('exchanges', 0.101), ('due', 0.1), ('tokyo', 0.1), ('simpson', 0.095), ('that', 0.093), ('foremost', 0.092), ('son', 0.092), ('although', 0.091), ('del', 0.091), ('pour', 0.089), ('for', 0.089), ('over', 0.089), ('und', 0.088)]
negative [('weights', -0.077), ('coffee', -0.076), ('extension', -0.073), ('inflation', -0.073), ('blind', -0.072), ('covers', -0.071), ('savings', -0.071), ('lining', -0.069), ('unlocked', -0.069), ('nationals', -0.068)]
A top eigenvalues [12.9052 10.5228  7.0531  5.6033  4.457   3.9202  3.4325  3.0576  2.6526  2.4735]
PC 0 positive [('baseball', 0.137), ('messenger', 0.126), ('pizza', 0.122), ('minecraft', 0.118), ('princess', 0.115), ('seat', 0.115), ('shoe', 0.115), ('ninja', 0.115), ('science', 0.111), ('boots', 0.11), ('medicine', 0.109), ('vagina', 0.109), ('singer', 0.108), ('jewelry', 0.107), ('soundtrack', 0.107), ('michael', 0.107), ('manga', 0.106), ('pump', 0.106)]
negative [('liner', -0.227), ('probation', -0.208), ('matched', -0.196), ('amid', -0.195), ('junk', -0.185), ('pro', -0.17), ('que', -0.166), ('for', -0.164), ('com', -0.162), ('threads', -0.158)]
PC 1 positive [('nintendo', 0.246), ('shiny', 0.181), ('anime', 0.179), ('japanese', 0.179), ('ninth', 0.179), ('sonic', 0.16), ('twitch', 0.158), ('kitty', 0.157), ('playstation', 0.156), ('twilight', 0.144), ('tokyo', 0.143), ('animated', 0.137), ('dorothy', 0.135), ('witch', 0.133), ('fancy', 0.128), ('unlocked', 0.128), ('username', 0.125), ('naive', 0.123)]
negative [('quarterback', -0.054), ('piss', -0.045), ('territorial', -0.044), ('oven', -0.044), ('straightforward', -0.043), ('transplant', -0.043), ('throughout', -0.043), ('supermarket', -0.043), ('hostile', -0.042), ('temperature', -0.039)]
PC 2 positive [('tokyo', 0.141), ('des', 0.129), ('que', 0.124), ('sonic', 0.122), ('nintendo', 0.118), ('japanese', 0.117), ('due', 0.116), ('simpson', 0.115), ('although', 0.114), ('done', 0.114), ('die', 0.113), ('del', 0.112), ('exchanges', 0.11), ('etc', 0.109), ('forgotten', 0.107), ('that', 0.106), ('son', 0.106), ('into', 0.105)]
negative [('passport', -0.062), ('weights', -0.061), ('extension', -0.058), ('sleeve', -0.056), ('blind', -0.053), ('savings', -0.05), ('lining', -0.048), ('chest', -0.047), ('fitted', -0.047), ('restrictions', -0.047)]

TYPE to_v
0 top eigen fraction 0.913 top raw cosine [('fda', 0.218), ('dimensional', 0.213), ('liner', 0.21), ('chen', 0.202), ('junk', 0.192), ('lane', 0.191), ('amid', 0.189), ('matthew', 0.189), ('sharply', 0.188), ('jenny', 0.187), ('liam', 0.186), ('cage', 0.185)]
5 top eigen fraction 0.665 top raw cosine [('curtain', 0.223), ('wardrobe', 0.204), ('window', 0.188), ('fries', 0.186), ('locks', 0.18), ('edges', 0.177), ('dull', 0.172), ('dressed', 0.172), ('lined', 0.162), ('covered', 0.162), ('velvet', 0.161), ('baron', 0.16)]
10 top eigen fraction 0.477 top raw cosine [('nintendo', 0.234), ('kitty', 0.217), ('japanese', 0.189), ('shiny', 0.188), ('sonic', 0.187), ('mickey', 0.181), ('nicole', 0.179), ('anime', 0.175), ('dorothy', 0.172), ('playstation', 0.17), ('elliott', 0.167), ('tokyo', 0.167)]
15 top eigen fraction 0.67 top raw cosine [('slept', 0.171), ('placing', 0.168), ('flats', 0.165), ('stops', 0.164), ('exempt', 0.161), ('bones', 0.16), ('remarks', 0.16), ('liner', 0.16), ('portraits', 0.158), ('covering', 0.157), ('hostile', 0.156), ('better', 0.156)]
20 top eigen fraction 0.691 top raw cosine [('liner', 0.377), ('probation', 0.357), ('junk', 0.33), ('amid', 0.328), ('bowls', 0.313), ('cage', 0.311), ('bones', 0.31), ('dimensional', 0.31), ('synthesis', 0.297), ('fda', 0.295), ('liam', 0.279), ('exchanges', 0.278)]
25 top eigen fraction 0.747 top raw cosine [('seat', 0.11), ('pizza', 0.102), ('princess', 0.101), ('shoe', 0.099), ('baseball', 0.099), ('shirt', 0.098), ('samsung', 0.096), ('sandwich', 0.096), ('cycling', 0.095), ('billboard', 0.094), ('nike', 0.094), ('quarterback', 0.093)]
29 top eigen fraction 0.475 top raw cosine [('boxing', 0.154), ('cycling', 0.153), ('awaiting', 0.151), ('seniors', 0.149), ('cooking', 0.149), ('cognitive', 0.148), ('weights', 0.147), ('lonely', 0.146), ('lining', 0.146), ('storage', 0.145), ('lowered', 0.145), ('simplicity', 0.144)]
delta top eigenvalues [7.3528 3.2949 2.1357 1.4372 0.9201 0.8049 0.6434 0.6282 0.5628 0.4839]
PC 0 positive [('nintendo', 0.199), ('shiny', 0.198), ('username', 0.19), ('japanese', 0.187), ('ninth', 0.184), ('fda', 0.179), ('fancy', 0.178), ('twilight', 0.177), ('nobody', 0.176), ('kitty', 0.175), ('twitch', 0.175), ('liner', 0.175), ('halo', 0.174), ('lane', 0.174), ('ahh', 0.173), ('alice', 0.172), ('chatting', 0.171), ('threads', 0.17)]
negative [('quarterback', -0.08), ('marijuana', -0.073), ('supermarket', -0.061), ('discover', -0.06), ('transportation', -0.059), ('medications', -0.059), ('advancement', -0.056), ('variety', -0.055), ('baseball', -0.054), ('pharmacy', -0.053)]
PC 1 positive [('nintendo', 0.161), ('anime', 0.161), ('ninja', 0.125), ('princess', 0.122), ('playstation', 0.117), ('minecraft', 0.116), ('baseball', 0.115), ('mickey', 0.112), ('sony', 0.112), ('toyota', 0.111), ('boot', 0.111), ('kitty', 0.108), ('lego', 0.108), ('accountant', 0.106), ('messenger', 0.106), ('disney', 0.106), ('seat', 0.105), ('cart', 0.104)]
negative [('liner', -0.212), ('probation', -0.208), ('junk', -0.185), ('amid', -0.183), ('matched', -0.168), ('cage', -0.153), ('per', -0.153), ('bones', -0.15), ('over', -0.146), ('for', -0.146)]
PC 2 positive [('chen', 0.33), ('synthesis', 0.322), ('dimensional', 0.321), ('liam', 0.312), ('liner', 0.312), ('pointing', 0.303), ('junk', 0.301), ('lean', 0.298), ('bean', 0.297), ('bones', 0.295), ('cage', 0.294), ('bowls', 0.292), ('bites', 0.292), ('wishing', 0.289), ('amid', 0.289), ('dumb', 0.288), ('lee', 0.288), ('threatening', 0.28)]
negative [('flavor', -0.016), ('consist', -0.015), ('consisting', -0.015), ('discovered', -0.011), ('likewise', -0.009), ('inspire', -0.005), ('utilized', 0.012), ('advancement', 0.013), ('certainly', 0.015), ('concerning', 0.017)]
A top eigenvalues [37.1459 24.2611 16.3334 11.2509  7.494   6.2746  5.1085  4.6697  4.4514  3.9923]
PC 0 positive [('nintendo', 0.193), ('shiny', 0.18), ('japanese', 0.177), ('username', 0.174), ('ninth', 0.171), ('nobody', 0.165), ('twitch', 0.164), ('lonely', 0.16), ('kitty', 0.159), ('ahh', 0.157), ('twilight', 0.156), ('fancy', 0.156), ('stubborn', 0.155), ('alice', 0.155), ('animated', 0.155), ('tokyo', 0.155), ('halo', 0.154), ('larry', 0.153)]
negative [('quarterback', -0.091), ('marijuana', -0.085), ('supermarket', -0.076), ('medications', -0.066), ('transportation', -0.065), ('variety', -0.064), ('pharmacy', -0.062), ('baseball', -0.062), ('basketball', -0.059), ('healthcare', -0.058)]
PC 1 positive [('liner', 0.316), ('probation', 0.287), ('junk', 0.281), ('amid', 0.278), ('dimensional', 0.25), ('bones', 0.247), ('cage', 0.246), ('synthesis', 0.234), ('matched', 0.231), ('bowls', 0.229), ('fda', 0.223), ('for', 0.212), ('over', 0.211), ('que', 0.21), ('threatening', 0.208), ('per', 0.208), ('chen', 0.206), ('exchanges', 0.205)]
negative [('nintendo', -0.131), ('anime', -0.126), ('ninja', -0.098), ('princess', -0.093), ('baseball', -0.092), ('playstation', -0.091), ('minecraft', -0.089), ('mickey', -0.089), ('sony', -0.089), ('shipping', -0.084)]
PC 2 positive [('pointing', 0.303), ('liam', 0.294), ('bites', 0.288), ('wishing', 0.287), ('chen', 0.285), ('synthesis', 0.284), ('bowls', 0.274), ('linking', 0.274), ('bean', 0.274), ('appearing', 0.271), ('dimensional', 0.27), ('taxpayers', 0.269), ('wont', 0.266), ('restored', 0.265), ('voting', 0.263), ('encouragement', 0.262), ('combining', 0.262), ('lean', 0.26)]
negative [('inspire', -0.02), ('discovered', -0.018), ('consisting', -0.017), ('flavor', -0.012), ('likewise', -0.011), ('consist', -0.008), ('certainly', 0.001), ('insult', 0.002), ('piss', 0.003), ('advancement', 0.01)]
h centered covariance top eigenvalues [0.3918 0.2299 0.1236 0.1006 0.0787 0.0695 0.0593 0.0538 0.0522 0.0467 0.0436 0.0434 0.0399 0.0381 0.0365]
h mean norm 1.8306288719177246 mean centered squared norm 5.166646957397461
Token counts (array([1., 2., 3., 4., 5.], dtype=float32), array([6118, 3622,  249,   10,    1]))

```
````

## Astra, reply 5

```python
import numpy as np, torch
torch.set_num_threads(6); T=torch.from_numpy
h=T(np.load("/work/scratch/h.npy")); hc=h-h.mean(0); words=W["words/words"]
cov=hc.T@hc/len(h)
e,u=torch.linalg.eigh(cov)
for drop in [0,1,3,10,30]:
    hr=hc if drop==0 else hc-(hc@u[:,-drop:])@u[:,-drop:].T
    for typ in ["to_k","to_v"]:
        c=T(np.load("/work/scratch/C_"+typ+".npy"))
        s=((hr@c)*hr).sum(1)/hr.square().sum(1)
        print("Residual",drop,typ,[(str(words[j]),round(float(s[j]),4)) for j in torch.topk(s,25).indices])
# Decode change into effective input directions with ridge pseudoinverse.
res={}
for typ in ["to_v","to_k","outv"]:
    ds={r:[] for r in [0.01,0.1,1.0]}
    for i in range(30):
        p=f"base/blocks.{i}.attn2."
        n="to_k" if typ=="to_k" else "to_v"
        v=T(W[p+n+".weight"]); b=T(W[p+n+".bias"])
        lp=f"lora/transformer.blocks.{i}.attn2.{n}."
        dv=T(W[lp+"lora_B.weight"])@T(W[lp+"lora_A.weight"])
        meanchange=dv@h.mean(0)
        if typ=="outv":
            o=T(W[p+"to_out.0.weight"])
            lp=f"lora/transformer.blocks.{i}.attn2.to_out.0."
            do=T(W[lp+"lora_B.weight"])@T(W[lp+"lora_A.weight"])
            meanchange=(o+do)@meanchange+do@(v@h.mean(0)+b)
            v=o@v
        gram=v.T@v
        ev,uv=torch.linalg.eigh(gram)
        rhs=uv.T@(v.T@meanchange)
        for r in ds:
            d=uv@(rhs/(ev.clamp_min(0)+r*ev.mean()))
            ds[r].append(d)
    for r,dd in ds.items():
        dd=torch.stack(dd)
        z=(hc@dd.T)/(hc.norm(dim=1)[:,None]*dd.norm(dim=1)[None,:]+1e-12)
        s=z.mean(1).numpy()
        res[f"{typ}_{r}"]=s
        print("\nRIDGE",typ,r,"TOP",[(str(words[j]),round(float(s[j]),4)) for j in np.argsort(s)[-25:][::-1]])
        print("BOTTOM",[(str(words[j]),round(float(s[j]),4)) for j in np.argsort(s)[:10]])
np.savez("/work/scratch/ridge.npz",**res)
```

## Sandbox output (sent as message 6)

````text
OUTPUT of run 5 of at most 20:
```
Residual 0 to_k [('nintendo', 0.2654), ('que', 0.2564), ('anime', 0.2526), ('the', 0.245), ('for', 0.2413), ('matched', 0.231), ('pro', 0.2309), ('over', 0.2228), ('com', 0.2195), ('per', 0.218), ('that', 0.2053), ('liner', 0.2051), ('even', 0.1998), ('til', 0.199), ('own', 0.1947), ('any', 0.1897), ('amid', 0.1846), ('from', 0.1826), ('probation', 0.1809), ('while', 0.178), ('away', 0.1776), ('die', 0.1758), ('and', 0.1738), ('ago', 0.1734), ('with', 0.1731)]
Residual 0 to_v [('nintendo', 0.3419), ('anime', 0.2903), ('for', 0.2689), ('matched', 0.2607), ('any', 0.2547), ('threads', 0.2537), ('que', 0.2534), ('the', 0.2514), ('shiny', 0.2497), ('pro', 0.2487), ('com', 0.241), ('receive', 0.2327), ('this', 0.2322), ('into', 0.2317), ('over', 0.2213), ('til', 0.2188), ('per', 0.2153), ('kitty', 0.2146), ('deployed', 0.211), ('forgotten', 0.2098), ('solo', 0.2089), ('japanese', 0.2069), ('liner', 0.206), ('away', 0.2052), ('probation', 0.2017)]
Residual 1 to_k [('nintendo', 0.2806), ('anime', 0.2519), ('que', 0.2428), ('the', 0.2401), ('for', 0.2282), ('matched', 0.2223), ('pro', 0.2184), ('over', 0.2084), ('com', 0.2056), ('per', 0.2042), ('liner', 0.2032), ('although', 0.1982), ('whereas', 0.1932), ('even', 0.1876), ('own', 0.1875), ('that', 0.1872), ('til', 0.1851), ('any', 0.1789), ('amid', 0.1758), ('away', 0.1675), ('while', 0.1665), ('from', 0.165), ('probation', 0.1633), ('die', 0.1613), ('shiny', 0.1612)]
Residual 1 to_v [('nintendo', 0.3456), ('anime', 0.2904), ('shiny', 0.2453), ('for', 0.2417), ('matched', 0.2393), ('whereas', 0.2361), ('closely', 0.2348), ('any', 0.2308), ('the', 0.2255), ('que', 0.2231), ('threads', 0.2224), ('receive', 0.2219), ('pro', 0.2218), ('kitty', 0.2212), ('although', 0.2155), ('com', 0.2144), ('into', 0.2118), ('this', 0.2076), ('solo', 0.1947), ('over', 0.1946), ('ninth', 0.1946), ('per', 0.1921), ('fast', 0.1915), ('til', 0.1912), ('japanese', 0.1908)]
Residual 3 to_k [('nintendo', 0.2707), ('anime', 0.2569), ('the', 0.2314), ('que', 0.2274), ('for', 0.2201), ('pro', 0.2191), ('per', 0.2126), ('com', 0.2064), ('over', 0.1939), ('til', 0.188), ('own', 0.1844), ('flat', 0.1815), ('liner', 0.18), ('matched', 0.18), ('even', 0.1767), ('away', 0.1732), ('ago', 0.172), ('whereas', 0.1707), ('any', 0.1695), ('that', 0.166), ('although', 0.1653), ('closely', 0.1647), ('solo', 0.163), ('from', 0.1628), ('fast', 0.1618)]
Residual 3 to_v [('nintendo', 0.3368), ('anime', 0.3015), ('shiny', 0.2495), ('closely', 0.2462), ('for', 0.2372), ('solo', 0.2304), ('any', 0.2277), ('pro', 0.2261), ('the', 0.2216), ('fast', 0.2213), ('com', 0.2202), ('into', 0.2143), ('que', 0.2134), ('whereas', 0.2104), ('receive', 0.2068), ('this', 0.2068), ('kitty', 0.2054), ('per', 0.205), ('matched', 0.199), ('til', 0.1987), ('away', 0.1969), ('flat', 0.1967), ('threads', 0.1946), ('ninth', 0.1937), ('japanese', 0.1909)]
Residual 10 to_k [('anime', 0.2552), ('nintendo', 0.2502), ('shiny', 0.1755), ('liner', 0.1494), ('chocolate', 0.1347), ('playstation', 0.132), ('flat', 0.1313), ('ninth', 0.1286), ('amid', 0.1237), ('whereas', 0.1158), ('probation', 0.1156), ('japanese', 0.1137), ('sonic', 0.1117), ('junk', 0.1077), ('closely', 0.1039), ('matched', 0.0976), ('providence', 0.0964), ('que', 0.0957), ('per', 0.0954), ('flats', 0.0935), ('kitty', 0.0933), ('pro', 0.0919), ('portrait', 0.0918), ('bones', 0.0905), ('tournaments', 0.09)]
Residual 10 to_v [('nintendo', 0.3156), ('anime', 0.3036), ('shiny', 0.2693), ('ninth', 0.1744), ('kitty', 0.1718), ('playstation', 0.1582), ('japanese', 0.1512), ('closely', 0.1477), ('flat', 0.1448), ('twilight', 0.1427), ('liner', 0.1387), ('dorothy', 0.1355), ('whereas', 0.1343), ('connections', 0.1306), ('studios', 0.1249), ('junk', 0.1232), ('theres', 0.123), ('chocolate', 0.1225), ('probation', 0.1207), ('sonic', 0.1184), ('proved', 0.1179), ('say', 0.1178), ('quarterback', 0.1173), ('amid', 0.1134), ('shark', 0.112)]
Residual 30 to_k [('anime', 0.3059), ('nintendo', 0.2413), ('shiny', 0.1718), ('liner', 0.1632), ('japanese', 0.1509), ('amid', 0.1486), ('playstation', 0.1373), ('ninth', 0.135), ('probation', 0.1331), ('junk', 0.1327), ('chocolate', 0.1233), ('sonic', 0.1173), ('cage', 0.1117), ('bones', 0.1099), ('synthesis', 0.1084), ('dimensional', 0.1078), ('tokyo', 0.1052), ('alot', 0.102), ('kitty', 0.0998), ('zombies', 0.0948), ('dorothy', 0.094), ('liam', 0.0922), ('taxpayers', 0.0891), ('lee', 0.0891), ('chen', 0.0891)]
Residual 30 to_v [('anime', 0.3914), ('nintendo', 0.301), ('shiny', 0.2456), ('japanese', 0.2223), ('ninth', 0.1791), ('junk', 0.1777), ('cage', 0.169), ('playstation', 0.1611), ('liner', 0.1586), ('synthesis', 0.1519), ('liam', 0.1498), ('kitty', 0.1486), ('thee', 0.1472), ('amid', 0.1434), ('dimensional', 0.138), ('chen', 0.1379), ('dorothy', 0.1366), ('bones', 0.1341), ('probation', 0.1334), ('sonic', 0.1264), ('closely', 0.1209), ('twilight', 0.1206), ('chocolate', 0.1174), ('lee', 0.116), ('shark', 0.116)]

RIDGE to_v 0.01 TOP [('birthday', 0.0155), ('electrical', 0.015), ('vague', 0.0145), ('fascinating', 0.0145), ('voltage', 0.0143), ('ever', 0.0141), ('instantly', 0.0139), ('ought', 0.0138), ('findings', 0.0136), ('abbey', 0.0136), ('packaging', 0.0134), ('volunteers', 0.0134), ('thoroughly', 0.0131), ('divine', 0.013), ('initially', 0.013), ('vegetables', 0.0129), ('quick', 0.0128), ('buck', 0.0128), ('diplomatic', 0.0128), ('ingredients', 0.0128), ('decade', 0.0127), ('rats', 0.0124), ('potter', 0.0123), ('stomach', 0.0122), ('deadline', 0.012)]
BOTTOM [('boundary', -0.0177), ('portuguese', -0.0167), ('border', -0.0159), ('grip', -0.015), ('arrangements', -0.0148), ('greater', -0.014), ('assure', -0.0135), ('maple', -0.0133), ('earning', -0.0132), ('preparation', -0.013)]

RIDGE to_v 0.1 TOP [('voltage', 0.0171), ('electrical', 0.0156), ('choose', 0.0153), ('pieces', 0.0149), ('volunteers', 0.0146), ('cigarettes', 0.0143), ('potter', 0.0143), ('vague', 0.014), ('buck', 0.0139), ('willing', 0.0137), ('thoroughly', 0.0136), ('findings', 0.0136), ('weigh', 0.0134), ('birthday', 0.0133), ('fascinating', 0.0132), ('fees', 0.0132), ('procedure', 0.013), ('features', 0.013), ('packaging', 0.0127), ('diplomatic', 0.0126), ('traders', 0.0124), ('who', 0.0123), ('vegetables', 0.0122), ('van', 0.0121), ('divine', 0.012)]
BOTTOM [('portuguese', -0.0171), ('earning', -0.017), ('boundary', -0.0169), ('jesus', -0.0156), ('seized', -0.015), ('arrangements', -0.0147), ('self', -0.0145), ('sail', -0.014), ('midfielder', -0.0139), ('border', -0.0138)]

RIDGE to_v 1.0 TOP [('athletes', 0.0156), ('games', 0.0155), ('cigarettes', 0.0154), ('browns', 0.015), ('bare', 0.0149), ('voltage', 0.0148), ('fees', 0.0138), ('guilt', 0.0137), ('preparing', 0.0136), ('pieces', 0.0136), ('merge', 0.0136), ('mickey', 0.0135), ('potter', 0.0135), ('layer', 0.0135), ('speaker', 0.0134), ('violations', 0.0133), ('subjects', 0.0132), ('volunteers', 0.0132), ('features', 0.0131), ('typically', 0.0131), ('navigation', 0.0129), ('tina', 0.0129), ('raymond', 0.0129), ('proud', 0.0127), ('shake', 0.0127)]
BOTTOM [('earning', -0.0203), ('seized', -0.0179), ('portuguese', -0.0176), ('self', -0.0172), ('poverty', -0.0165), ('seo', -0.0162), ('jesus', -0.0158), ('ceo', -0.0157), ('cough', -0.0153), ('ace', -0.0144)]

RIDGE to_k 0.01 TOP [('reading', 0.017), ('recent', 0.017), ('lied', 0.0154), ('squad', 0.0151), ('liberal', 0.0151), ('reunion', 0.015), ('latest', 0.0149), ('revolution', 0.0146), ('learned', 0.0146), ('arrested', 0.0144), ('estimates', 0.0143), ('college', 0.0141), ('react', 0.0141), ('auction', 0.014), ('word', 0.014), ('automated', 0.0139), ('australian', 0.0137), ('listed', 0.0135), ('example', 0.0135), ('arrest', 0.0134), ('deleted', 0.0133), ('elected', 0.0133), ('trend', 0.0132), ('predictions', 0.0131), ('related', 0.0131)]
BOTTOM [('bark', -0.018), ('shapes', -0.0169), ('fountain', -0.0161), ('simplicity', -0.0161), ('tasty', -0.0159), ('striking', -0.0159), ('finishes', -0.0158), ('goin', -0.0156), ('sandwiches', -0.0155), ('imagery', -0.0155)]

RIDGE to_k 0.1 TOP [('revolution', 0.0206), ('reunion', 0.0202), ('recent', 0.0186), ('estimates', 0.0182), ('liberal', 0.0179), ('reviewed', 0.0168), ('latest', 0.0164), ('reveals', 0.0161), ('squad', 0.0157), ('premiere', 0.0157), ('auction', 0.0156), ('arrest', 0.0155), ('obligations', 0.0154), ('college', 0.0154), ('mafia', 0.0153), ('leave', 0.0152), ('announced', 0.0151), ('predictions', 0.0151), ('arrested', 0.0151), ('friday', 0.0149), ('second', 0.0149), ('rule', 0.0147), ('expected', 0.0147), ('recently', 0.0147), ('advise', 0.0147)]
BOTTOM [('shiny', -0.0211), ('striking', -0.0184), ('sandwiches', -0.0181), ('yacht', -0.0179), ('tasty', -0.0174), ('batting', -0.0174), ('bark', -0.0166), ('shapes', -0.0164), ('shining', -0.0162), ('socks', -0.0162)]

RIDGE to_k 1.0 TOP [('artists', 0.0205), ('revolution', 0.0198), ('arrest', 0.0186), ('friday', 0.0177), ('estimates', 0.0175), ('second', 0.0175), ('graduate', 0.0173), ('liberal', 0.0173), ('cancer', 0.0173), ('reunion', 0.017), ('blue', 0.017), ('leave', 0.0169), ('skull', 0.0169), ('recently', 0.0168), ('arrested', 0.0168), ('reveals', 0.0166), ('premiere', 0.0166), ('third', 0.0163), ('adam', 0.0163), ('reviews', 0.0163), ('college', 0.0161), ('state', 0.016), ('generation', 0.0158), ('reviewed', 0.0157), ('minute', 0.0157)]
BOTTOM [('shiny', -0.0213), ('striking', -0.0206), ('somehow', -0.0203), ('attacking', -0.0201), ('tasty', -0.0195), ('catching', -0.0195), ('batting', -0.0189), ('steadily', -0.0188), ('organizing', -0.0184), ('furthermore', -0.0183)]

RIDGE outv 0.01 TOP [('steve', 0.0179), ('voluntary', 0.0179), ('technically', 0.0176), ('majors', 0.0168), ('jonathan', 0.0163), ('testimony', 0.016), ('respondents', 0.0158), ('recipients', 0.0156), ('steven', 0.0154), ('johns', 0.0154), ('similarly', 0.0153), ('nathan', 0.0152), ('features', 0.0149), ('shawn', 0.0149), ('positively', 0.0147), ('booth', 0.0146), ('thirds', 0.0144), ('maggie', 0.0144), ('technique', 0.0143), ('matthews', 0.0143), ('monsters', 0.0142), ('suck', 0.0142), ('gems', 0.0141), ('treats', 0.014), ('stamps', 0.0139)]
BOTTOM [('mounted', -0.0175), ('placed', -0.0172), ('rental', -0.017), ('balance', -0.0167), ('fixed', -0.0167), ('boundary', -0.0165), ('replacement', -0.0163), ('difference', -0.0163), ('contrast', -0.0157), ('separation', -0.0156)]

RIDGE outv 0.1 TOP [('matthews', 0.0189), ('features', 0.0161), ('marshall', 0.0154), ('volunteers', 0.015), ('thompson', 0.0144), ('similarly', 0.0143), ('games', 0.014), ('majors', 0.014), ('warning', 0.0138), ('pupil', 0.0135), ('shawn', 0.0135), ('monsters', 0.0135), ('steven', 0.0134), ('swim', 0.0134), ('hugh', 0.0133), ('athletes', 0.0133), ('shields', 0.0132), ('jonathan', 0.0131), ('johns', 0.0129), ('cigarettes', 0.0129), ('watts', 0.0127), ('marijuana', 0.0127), ('hamilton', 0.0127), ('mickey', 0.0126), ('guilt', 0.0126)]
BOTTOM [('boundary', -0.0186), ('placed', -0.0182), ('renaissance', -0.0167), ('difference', -0.0156), ('exchange', -0.0154), ('replacement', -0.0147), ('fixed', -0.0147), ('balance', -0.0147), ('border', -0.0143), ('contrast', -0.0142)]

RIDGE outv 1.0 TOP [('marshall', 0.0185), ('mickey', 0.0176), ('matthews', 0.0174), ('lebron', 0.0168), ('morgan', 0.016), ('shawn', 0.0155), ('cigarettes', 0.0154), ('murphy', 0.0152), ('athletes', 0.0151), ('thompson', 0.0146), ('hamilton', 0.0146), ('games', 0.0145), ('milton', 0.0144), ('charles', 0.0143), ('mike', 0.0143), ('capabilities', 0.0141), ('larry', 0.0141), ('persistent', 0.0141), ('barry', 0.0141), ('reactions', 0.014), ('hawk', 0.014), ('hawks', 0.0139), ('bobby', 0.0138), ('monsters', 0.0138), ('neil', 0.0137)]
BOTTOM [('earning', -0.0186), ('otherwise', -0.0183), ('car', -0.0169), ('renaissance', -0.0169), ('cough', -0.0164), ('boundary', -0.0164), ('exchange', -0.0163), ('replacement', -0.0157), ('equal', -0.0153), ('seized', -0.0153)]

```
````

## Astra, reply 6

```python
import numpy as np, torch
torch.set_num_threads(6); torch.manual_seed(41)
T=torch.from_numpy
h=T(np.load("/work/scratch/h.npy")); words=W["words/words"]
x=torch.randn(2048,1536); x=(x-x.mean(1,keepdim=True))/x.std(1,keepdim=True,unbiased=False)
def delta(i,n):
    p=f"lora/transformer.blocks.{i}.attn2.{n}."
    return T(W[p+"lora_B.weight"])@T(W[p+"lora_A.weight"])
def rms(a,g):
    return a*torch.rsqrt(a.square().mean(-1,keepdim=True)+1e-6)*g
arrs={k:[] for k in ["logit_delta","logit_base","key_change","key_gain","query_only","key_only"]}
for i in range(30):
    p=f"base/blocks.{i}."
    xx=x*T(W[p+"norm2.weight"])+T(W[p+"norm2.bias"])
    p+="attn2."
    q=xx@T(W[p+"to_q.weight"]).T+T(W[p+"to_q.bias"])
    dq=xx@delta(i,"to_q").T
    k=h@T(W[p+"to_k.weight"]).T+T(W[p+"to_k.bias"])
    dk=h@delta(i,"to_k").T
    q0=rms(q,T(W[p+"norm_q.weight"])).mean(0)
    q1=rms(q+dq,T(W[p+"norm_q.weight"])).mean(0)
    k0=rms(k,T(W[p+"norm_k.weight"])); k1=rms(k+dk,T(W[p+"norm_k.weight"]))
    scale=12*np.sqrt(128)
    arrs["logit_delta"].append((k1@q1-k0@q0)/scale)
    arrs["logit_base"].append(k0@q0/scale)
    arrs["key_only"].append((k1-k0)@q0/scale)
    arrs["query_only"].append(k0@(q1-q0)/scale)
    arrs["key_change"].append((k1-k0).square().sum(1).sqrt()/k0.norm(dim=1))
    arrs["key_gain"].append((k1-k0).mul(k0).sum(1)/k0.square().sum(1))
save={}
for name,aa in arrs.items():
    aa=torch.stack(aa).numpy(); s=aa.mean(0); save[name]=aa
    print("\n",name,"TOP",[(str(words[j]),round(float(s[j]),5)) for j in np.argsort(s)[-30:][::-1]])
    print("BOTTOM",[(str(words[j]),round(float(s[j]),5)) for j in np.argsort(s)[:15]])
np.savez("/work/scratch/queries.npz",**save)
v=W["words/vectors"]
print("Word vector norm min/median/max",np.linalg.norm(v,axis=1).min(),np.median(np.linalg.norm(v,axis=1)),np.linalg.norm(v,axis=1).max())
```

## Sandbox output (sent as message 7)

````text
OUTPUT of run 6 of at most 20:
```

 logit_delta TOP [('loved', 0.00475), ('surely', 0.00474), ('tyler', 0.00471), ('liam', 0.00466), ('chen', 0.00462), ('hostile', 0.00462), ('soon', 0.00456), ('theres', 0.00455), ('slightly', 0.00454), ('usa', 0.00449), ('offered', 0.00449), ('remained', 0.00448), ('despite', 0.00447), ('amongst', 0.00447), ('theirs', 0.00444), ('inside', 0.00443), ('contains', 0.00443), ('enjoyable', 0.00441), ('neighborhoods', 0.0044), ('doing', 0.00439), ('thats', 0.00438), ('indeed', 0.00437), ('several', 0.00437), ('precise', 0.00437), ('yet', 0.00437), ('dimensional', 0.00436), ('containing', 0.00435), ('until', 0.00434), ('matching', 0.00433), ('varied', 0.00433)]
BOTTOM [('flavor', -0.00098), ('utilized', -0.00021), ('activation', -4e-05), ('likewise', 1e-05), ('discovered', 5e-05), ('legislation', 6e-05), ('disclose', 0.00018), ('warrior', 0.00027), ('sunrise', 0.00029), ('flip', 0.00029), ('playstation', 0.00035), ('cart', 0.00038), ('ninth', 0.00039), ('regulation', 0.00039), ('frustration', 0.0004)]

 logit_base TOP [('flavor', -0.03298), ('unpleasant', -0.038), ('inconsistent', -0.04067), ('unprecedented', -0.04358), ('likewise', -0.04536), ('consisting', -0.04732), ('inspire', -0.05537), ('reluctant', -0.05636), ('distinct', -0.06002), ('depicted', -0.06222), ('concerning', -0.06684), ('generous', -0.07246), ('intention', -0.0725), ('recognise', -0.07272), ('tonight', -0.07415), ('discovered', -0.07515), ('colors', -0.07538), ('disclose', -0.0755), ('perceived', -0.07649), ('alleged', -0.07764), ('solved', -0.07891), ('milwaukee', -0.07935), ('nebraska', -0.08026), ('frederick', -0.08041), ('cited', -0.08081), ('importantly', -0.08161), ('receives', -0.08175), ('advancing', -0.08191), ('alabama', -0.08324), ('predominantly', -0.08418)]
BOTTOM [('toilet', -0.29446), ('printer', -0.29059), ('lego', -0.28884), ('wheels', -0.28808), ('killing', -0.28704), ('messenger', -0.28589), ('nuclear', -0.28582), ('rock', -0.28396), ('locker', -0.2835), ('potter', -0.28315), ('coat', -0.28272), ('poker', -0.28215), ('wars', -0.28109), ('linux', -0.28082), ('swing', -0.28043)]

 key_change TOP [('nintendo', 0.04699), ('anime', 0.04093), ('ninth', 0.03762), ('japanese', 0.03529), ('playstation', 0.03521), ('closely', 0.03411), ('baseball', 0.03408), ('ninja', 0.03342), ('minecraft', 0.0329), ('manga', 0.03264), ('princess', 0.03247), ('flat', 0.0323), ('shiny', 0.03208), ('michael', 0.03205), ('sonic', 0.03167), ('unlocked', 0.03142), ('yoga', 0.03141), ('seat', 0.03121), ('matched', 0.03119), ('tokyo', 0.03107), ('quarterback', 0.03106), ('twitch', 0.03097), ('messenger', 0.03087), ('pump', 0.03081), ('sony', 0.03041), ('halo', 0.0303), ('chest', 0.03027), ('cart', 0.03024), ('disney', 0.03016), ('lego', 0.03013)]
BOTTOM [('teaches', 0.01242), ('puppy', 0.01306), ('shells', 0.01335), ('railway', 0.01345), ('oils', 0.01359), ('gradually', 0.01362), ('germans', 0.01366), ('funded', 0.01371), ('cousins', 0.01371), ('masks', 0.01371), ('immigrants', 0.01379), ('pads', 0.01379), ('hugo', 0.0138), ('humanitarian', 0.01381), ('chiefs', 0.01388)]

 key_gain TOP [('teaches', -0.00012), ('identical', -0.00012), ('gradually', -0.00012), ('managed', -0.00012), ('pads', -0.00012), ('puppy', -0.00013), ('pissed', -0.00013), ('funded', -0.00013), ('specifically', -0.00014), ('products', -0.00014), ('shells', -0.00014), ('oils', -0.00014), ('humanitarian', -0.00014), ('listings', -0.00014), ('immigrants', -0.00014), ('survive', -0.00014), ('pains', -0.00014), ('additionally', -0.00014), ('wears', -0.00014), ('merger', -0.00014), ('professionals', -0.00014), ('phrases', -0.00014), ('distinguish', -0.00014), ('undergo', -0.00014), ('oscar', -0.00014), ('gave', -0.00015), ('pigs', -0.00015), ('warming', -0.00015), ('germans', -0.00015), ('obliged', -0.00015)]
BOTTOM [('nintendo', -0.00183), ('anime', -0.00132), ('closely', -0.00114), ('playstation', -0.00113), ('baseball', -0.00107), ('matched', -0.00101), ('ninth', -0.001), ('flat', -0.00098), ('ninja', -0.00092), ('japanese', -0.00089), ('yoga', -0.00086), ('minecraft', -0.00085), ('seat', -0.00085), ('cricket', -0.00084), ('pro', -0.00083)]

 query_only TOP [('tyler', 0.00464), ('loved', 0.00461), ('liam', 0.00455), ('matching', 0.00454), ('chen', 0.00451), ('offered', 0.00449), ('inside', 0.00447), ('despite', 0.00446), ('soon', 0.00444), ('indeed', 0.00443), ('surely', 0.0044), ('took', 0.00439), ('contains', 0.00438), ('theres', 0.00435), ('takes', 0.00433), ('slightly', 0.00433), ('outside', 0.00432), ('enjoying', 0.00431), ('yemen', 0.00431), ('doing', 0.00431), ('amongst', 0.00431), ('theirs', 0.00431), ('topic', 0.0043), ('taken', 0.00429), ('yours', 0.00429), ('oval', 0.00429), ('until', 0.00428), ('take', 0.00428), ('increase', 0.00427), ('shows', 0.00427)]
BOTTOM [('flavor', -0.00055), ('likewise', -3e-05), ('utilized', 4e-05), ('discovered', 0.00016), ('consisting', 0.00038), ('legislation', 0.00042), ('disclose', 0.0006), ('reluctant', 0.00067), ('evaluate', 0.00068), ('colors', 0.00072), ('distinction', 0.00077), ('activation', 0.00077), ('crucial', 0.0008), ('decrease', 0.00082), ('flip', 0.00082)]

 key_only TOP [('approximately', 0.00057), ('applies', 0.00052), ('remedy', 0.00047), ('piss', 0.00046), ('receives', 0.00045), ('remained', 0.00045), ('insult', 0.00045), ('probation', 0.00044), ('equally', 0.00043), ('hesitate', 0.00043), ('thoroughly', 0.00042), ('constantly', 0.00042), ('hostile', 0.00042), ('straightforward', 0.0004), ('whereas', 0.0004), ('norfolk', 0.00038), ('exactly', 0.00037), ('several', 0.00037), ('promotes', 0.00037), ('spurs', 0.00036), ('ought', 0.00036), ('reached', 0.00036), ('declining', 0.00036), ('surely', 0.00035), ('joints', 0.00035), ('rapidly', 0.00035), ('gratitude', 0.00035), ('possibly', 0.00035), ('relevant', 0.00035), ('cops', 0.00035)]
BOTTOM [('nintendo', -0.00101), ('iceland', -0.00098), ('aerial', -0.00092), ('playstation', -0.0009), ('ninth', -0.00089), ('emperor', -0.00085), ('perception', -0.00084), ('japanese', -0.00083), ('yankees', -0.00081), ('ninja', -0.0008), ('twitch', -0.0008), ('sunrise', -0.00079), ('sanchez', -0.00078), ('effect', -0.00078), ('warrior', -0.00077)]
Word vector norm min/median/max 0.9176926 3.787269 6.12593

```
````

## Astra, reply 7

```python
import numpy as np,torch
torch.set_num_threads(6);T=torch.from_numpy
h=T(np.load("/work/scratch/h.npy"));hc=h-h.mean(0);words=W["words/words"]
ev,u=torch.linalg.eigh(hc.T@hc)
hr=hc-(hc@u[:,-10:])@u[:,-10:].T
ss=[]
for typ in ["to_k","to_v"]:
    print("\n",typ)
    layers=[]
    for i in range(30):
        p=f"lora/transformer.blocks.{i}.attn2.{typ}."
        a=T(W[p+"lora_A.weight"]);b=T(W[p+"lora_B.weight"])
        d=hr@a.T@b.T
        dn=((a@a.T)*(b.T@b)).sum()
        s=d.square().sum(1)/(hr.square().sum(1)*dn)
        layers.append(s.numpy())
        print(i,[(str(words[j]),round(float(s[j]*1536),1)) for j in torch.topk(s,10).indices])
    ss.append(np.stack(layers))
np.save("/work/scratch/residual_layers.npy",np.stack(ss))
s=np.mean(np.stack(ss),axis=(0,1))*1536
groups={
"animation":"anime cartoon cartoons animation animated manga disney nintendo playstation sonic minecraft pokemon mario mickey japanese",
"appearance":"shiny glossy smooth plastic metallic metal rubber clay wooden wood furry fluffy fur hairy matte rough soft hard realistic realism photorealistic cinematic drawing illustration painting render rendered dimensional",
"shape":"round circular spherical oval square cube cubic flat thin thick fat skinny chubby muscular tall short small large tiny giant huge eyes eye head face mouth nose ears tail legs arms body",
"colors":"pink red blue yellow green purple black white orange brown gray grey golden gold silver colorful colourful bright dark pastel",
"subjects":"man woman girl boy child baby person character creature monster toy doll robot cat dog puppy kitten kitty bear rabbit bunny fox wolf panda dragon bird duck penguin frog fish shark horse car flower portrait landscape"
}
rank=np.empty(len(s),int);rank[np.argsort(-s)]=np.arange(1,len(s)+1)
lookup={str(w):i for i,w in enumerate(words)}
for label,ws in groups.items():
    print("\nGROUP",label)
    print([(w,round(float(s[lookup[w]]),2),int(rank[lookup[w]])) for w in ws.split() if w in lookup])
print("Overall median",np.median(s),"percentiles",np.percentile(s,[90,95,99,99.9]))
```

## Sandbox output (sent as message 8)

````text
OUTPUT of run 7 of at most 20:
```

 to_k
0 [('surrey', 10.9), ('boxing', 10.5), ('pass', 10.2), ('com', 10.0), ('creators', 9.9), ('waist', 9.7), ('whereas', 9.7), ('doing', 9.6), ('chip', 9.5), ('farms', 9.3)]
1 [('exchanges', 6.9), ('dee', 6.8), ('junk', 6.7), ('probation', 6.7), ('successor', 6.6), ('pointing', 6.6), ('par', 6.4), ('sunshine', 6.2), ('neighboring', 6.0), ('her', 5.8)]
2 [('blue', 14.5), ('pink', 10.0), ('clearly', 9.7), ('blonde', 9.0), ('avenue', 8.2), ('ward', 7.3), ('senators', 7.2), ('lively', 7.0), ('colorful', 6.9), ('degree', 6.6)]
3 [('queens', 11.0), ('solo', 8.7), ('queer', 8.1), ('saw', 7.7), ('uncle', 7.5), ('joan', 6.9), ('leader', 6.7), ('cheated', 6.5), ('privately', 6.4), ('subtle', 6.4)]
4 [('shorts', 22.2), ('knees', 10.1), ('rule', 9.5), ('breasts', 9.5), ('dolls', 9.0), ('underwear', 9.0), ('role', 8.9), ('penis', 8.8), ('skinny', 8.4), ('museum', 8.2)]
5 [('chocolate', 35.7), ('cakes', 13.9), ('pink', 13.8), ('coconut', 11.7), ('lining', 11.2), ('bugs', 11.1), ('cake', 11.0), ('christine', 10.9), ('pants', 10.8), ('lined', 10.8)]
6 [('riding', 21.5), ('horses', 10.7), ('rides', 10.3), ('palestine', 9.7), ('mount', 9.5), ('ranch', 9.5), ('ride', 9.2), ('bruce', 8.1), ('cruise', 7.9), ('robbed', 7.9)]
7 [('riding', 14.3), ('laying', 12.3), ('camping', 9.2), ('waking', 9.0), ('stopping', 8.7), ('threaten', 8.3), ('passenger', 8.3), ('reckless', 8.0), ('leaning', 7.8), ('orchestra', 7.7)]
8 [('heart', 30.6), ('hearts', 26.2), ('hearted', 23.8), ('cardiac', 21.8), ('blood', 15.4), ('christ', 12.7), ('brain', 11.5), ('breast', 10.6), ('hart', 10.0), ('brains', 9.4)]
9 [('anime', 13.3), ('witch', 11.8), ('zones', 10.3), ('lee', 10.0), ('twilight', 9.6), ('shiny', 9.5), ('synthesis', 9.1), ('recall', 9.0), ('amid', 7.9), ('nintendo', 7.8)]
10 [('white', 12.5), ('expedition', 10.4), ('nintendo', 10.0), ('headphones', 9.2), ('silver', 9.1), ('twilight', 8.9), ('retreat', 8.8), ('atlas', 8.5), ('anime', 8.3), ('dorothy', 8.2)]
11 [('chocolate', 28.1), ('champ', 18.0), ('therapist', 16.1), ('meditation', 13.6), ('ups', 13.2), ('doomed', 12.5), ('chip', 12.4), ('kitty', 12.4), ('venues', 12.1), ('chick', 12.0)]
12 [('hearts', 29.5), ('heart', 24.7), ('shirt', 19.3), ('hearted', 18.9), ('shirts', 13.2), ('hart', 11.9), ('stripes', 11.0), ('tits', 11.0), ('breast', 10.3), ('silicon', 9.9)]
13 [('shiny', 28.5), ('anime', 27.0), ('nintendo', 23.5), ('ninth', 18.8), ('japanese', 15.4), ('playstation', 13.9), ('peoples', 13.9), ('freestyle', 13.1), ('junk', 12.9), ('cage', 12.7)]
14 [('nintendo', 70.6), ('anime', 49.3), ('playstation', 34.8), ('shiny', 29.4), ('sonic', 21.3), ('portrait', 17.6), ('kitty', 17.1), ('mickey', 16.0), ('treated', 15.7), ('ninth', 15.4)]
15 [('anime', 30.4), ('japanese', 21.5), ('nintendo', 21.2), ('shiny', 18.5), ('tokyo', 14.7), ('ninth', 13.0), ('sonic', 12.8), ('playstation', 10.9), ('japan', 10.2), ('fighters', 9.9)]
16 [('nintendo', 100.2), ('anime', 95.3), ('playstation', 61.4), ('shiny', 56.3), ('sonic', 46.8), ('japanese', 43.2), ('ninth', 38.6), ('zombies', 33.8), ('sake', 29.9), ('criticism', 24.8)]
17 [('anime', 38.8), ('nintendo', 32.4), ('closed', 21.2), ('shiny', 19.2), ('playstation', 18.3), ('ninth', 15.9), ('sonic', 13.2), ('japanese', 13.2), ('locked', 13.0), ('zombies', 12.3)]
18 [('liner', 29.7), ('probation', 24.0), ('bowls', 20.6), ('over', 20.5), ('pro', 20.1), ('amid', 20.0), ('awful', 19.1), ('que', 18.1), ('correct', 16.9), ('und', 16.3)]
19 [('chocolate', 84.7), ('cakes', 31.1), ('coconut', 22.3), ('delicious', 17.9), ('black', 16.5), ('davis', 16.4), ('calories', 16.2), ('dorothy', 15.7), ('travis', 15.7), ('romantic', 15.0)]
20 [('anime', 21.8), ('bones', 17.3), ('liner', 17.2), ('nintendo', 17.0), ('amid', 15.4), ('away', 13.1), ('junk', 12.9), ('fda', 12.6), ('probation', 12.1), ('alot', 11.5)]
21 [('anime', 28.5), ('simpson', 22.4), ('ninth', 21.9), ('economy', 20.3), ('nintendo', 19.8), ('des', 18.8), ('animated', 18.6), ('rendering', 17.8), ('animation', 16.6), ('cartoon', 16.2)]
22 [('flat', 22.7), ('whereas', 21.9), ('liner', 18.7), ('commented', 17.9), ('pro', 16.2), ('fry', 16.0), ('fda', 15.9), ('for', 14.5), ('que', 14.4), ('til', 14.3)]
23 [('flat', 51.3), ('flats', 42.7), ('closely', 40.2), ('parallel', 29.9), ('proved', 25.3), ('fair', 23.3), ('say', 19.7), ('progress', 19.0), ('calculation', 18.8), ('own', 16.8)]
24 [('flat', 24.0), ('whereas', 23.6), ('providence', 21.2), ('partially', 16.5), ('fast', 16.1), ('pro', 15.8), ('flats', 15.4), ('matched', 15.4), ('must', 15.3), ('ave', 15.1)]
25 [('tournaments', 17.6), ('com', 17.1), ('inspiring', 16.5), ('aerial', 15.7), ('existed', 15.6), ('whereas', 15.6), ('liner', 15.5), ('growing', 15.4), ('implies', 14.3), ('for', 14.0)]
26 [('providence', 17.5), ('flat', 17.0), ('bites', 16.6), ('alot', 15.8), ('cared', 15.0), ('linking', 14.8), ('pointing', 14.6), ('whereas', 14.6), ('although', 13.7), ('cares', 13.6)]
27 [('locations', 11.1), ('probation', 11.0), ('aug', 10.2), ('notification', 9.9), ('focused', 9.2), ('ave', 9.0), ('median', 8.9), ('deeds', 8.4), ('from', 8.2), ('chicks', 7.7)]
28 [('closely', 24.6), ('ave', 20.9), ('proved', 20.1), ('deciding', 19.5), ('threads', 19.1), ('whereas', 18.1), ('prove', 17.9), ('consisted', 17.5), ('content', 16.9), ('density', 16.7)]
29 [('photographers', 18.2), ('liner', 12.5), ('visible', 12.2), ('pro', 11.3), ('que', 11.0), ('vicious', 10.6), ('whereas', 10.3), ('visual', 10.2), ('probation', 9.9), ('thee', 9.9)]

 to_v
0 [('sharply', 24.9), ('flint', 23.5), ('studios', 23.1), ('say', 22.4), ('immunity', 20.3), ('choosing', 18.7), ('tournaments', 17.5), ('arrives', 17.5), ('seo', 17.2), ('postal', 17.2)]
1 [('allan', 10.9), ('cue', 10.4), ('pee', 9.5), ('smiling', 9.2), ('men', 9.2), ('tony', 9.1), ('per', 8.2), ('lean', 8.1), ('joe', 7.7), ('bee', 7.7)]
2 [('earning', 25.6), ('anime', 24.0), ('shiny', 22.7), ('judging', 16.5), ('caroline', 16.5), ('nintendo', 16.4), ('richmond', 16.3), ('reaching', 15.5), ('fitting', 15.3), ('above', 14.2)]
3 [('locations', 19.5), ('twilight', 17.5), ('theres', 16.7), ('constitution', 15.5), ('night', 15.3), ('loudly', 14.9), ('conducting', 14.9), ('net', 14.3), ('behind', 13.8), ('nintendo', 13.4)]
4 [('boobs', 36.3), ('louise', 31.8), ('underwear', 26.0), ('massage', 24.2), ('penis', 23.3), ('studios', 22.3), ('twenty', 21.5), ('contractor', 19.7), ('shouting', 19.3), ('skinny', 17.6)]
5 [('curtain', 34.9), ('wardrobe', 24.6), ('window', 18.3), ('covered', 17.1), ('pink', 16.8), ('laundry', 16.4), ('locks', 16.3), ('fries', 15.9), ('dresses', 15.7), ('black', 15.0)]
6 [('anal', 17.0), ('ears', 13.9), ('tail', 11.8), ('memo', 11.0), ('purchase', 10.1), ('pussy', 9.6), ('cheeks', 9.1), ('cities', 9.0), ('breast', 8.8), ('shopping', 8.8)]
7 [('anime', 18.5), ('shiny', 15.2), ('persons', 10.8), ('japanese', 10.6), ('cartoon', 10.0), ('sunrise', 9.9), ('fancy', 9.8), ('kitty', 9.8), ('animated', 9.5), ('shore', 9.4)]
8 [('dresses', 30.1), ('archbishop', 22.1), ('bow', 22.1), ('dorothy', 20.8), ('cakes', 19.6), ('feathers', 18.1), ('dress', 17.8), ('witch', 15.0), ('riding', 13.4), ('twentieth', 13.3)]
9 [('witch', 17.5), ('vampire', 16.5), ('rabbit', 14.4), ('anime', 11.6), ('media', 10.6), ('simpson', 10.4), ('faculty', 10.4), ('doctrine', 10.2), ('professors', 9.9), ('steadily', 9.9)]
10 [('nintendo', 29.7), ('anime', 25.9), ('shiny', 21.3), ('kitty', 20.9), ('japanese', 18.1), ('witch', 16.8), ('playstation', 15.4), ('sonic', 15.3), ('mickey', 13.9), ('dolls', 13.6)]
11 [('kitty', 50.6), ('nintendo', 40.4), ('anime', 34.6), ('rabbit', 31.1), ('chocolate', 28.7), ('dorothy', 25.6), ('bunny', 24.5), ('leaks', 24.2), ('ninth', 22.7), ('leak', 22.6)]
12 [('sword', 28.3), ('nintendo', 20.1), ('shiny', 19.1), ('japanese', 15.4), ('anime', 14.8), ('heart', 14.7), ('knife', 13.8), ('cardiac', 13.4), ('hearted', 13.3), ('blade', 13.3)]
13 [('kitty', 20.8), ('nintendo', 19.4), ('feathers', 18.8), ('butterfly', 17.5), ('shiny', 16.1), ('daisy', 14.2), ('eyebrows', 13.5), ('junk', 13.3), ('gentlemen', 13.0), ('obligations', 12.9)]
14 [('nintendo', 56.9), ('anime', 56.9), ('playstation', 40.3), ('shiny', 35.2), ('ninth', 33.0), ('nickname', 21.7), ('thats', 20.1), ('mickey', 20.0), ('accessed', 19.7), ('nonsense', 19.6)]
15 [('nintendo', 28.4), ('anime', 27.1), ('japanese', 15.8), ('shiny', 14.7), ('dorothy', 13.2), ('kitty', 12.6), ('playstation', 12.2), ('mickey', 12.0), ('sonic', 11.8), ('assured', 11.0)]
16 [('nintendo', 93.1), ('anime', 81.2), ('shiny', 57.2), ('playstation', 46.8), ('ninth', 38.1), ('sonic', 37.2), ('japanese', 31.5), ('simpson', 28.5), ('kitty', 23.5), ('gameplay', 22.0)]
17 [('nintendo', 25.7), ('smiling', 21.4), ('nickname', 21.3), ('closed', 20.6), ('lonely', 20.0), ('anime', 19.8), ('stubborn', 19.1), ('studios', 18.5), ('junk', 17.9), ('ninth', 17.6)]
18 [('existed', 23.6), ('forgotten', 22.4), ('liner', 21.9), ('probation', 21.3), ('governor', 20.8), ('matched', 20.2), ('atomic', 19.8), ('whale', 19.2), ('tournaments', 18.6), ('proved', 18.6)]
19 [('chocolate', 123.5), ('cakes', 28.9), ('chips', 27.7), ('dessert', 25.8), ('coconut', 24.1), ('cheese', 22.3), ('dwarf', 17.4), ('appetite', 16.2), ('sugar', 15.8), ('chances', 15.7)]
20 [('flat', 30.9), ('liner', 26.3), ('whereas', 24.9), ('closely', 23.9), ('solo', 23.3), ('threads', 22.2), ('probation', 21.1), ('deployed', 20.9), ('say', 20.7), ('inspiring', 18.6)]
21 [('anime', 51.7), ('solomon', 28.4), ('solo', 27.3), ('shiny', 26.4), ('lonely', 25.6), ('ronald', 22.8), ('contractors', 22.4), ('dancers', 21.4), ('nintendo', 20.6), ('elliott', 20.2)]
22 [('shiny', 33.8), ('nintendo', 19.5), ('japanese', 19.1), ('anime', 18.9), ('governor', 16.9), ('encouraging', 16.8), ('handsome', 16.8), ('terrorism', 16.5), ('quarterback', 16.0), ('theres', 13.3)]
23 [('flat', 47.6), ('closely', 34.4), ('flats', 32.0), ('taxpayers', 25.6), ('hates', 24.7), ('bites', 23.1), ('cared', 22.6), ('progress', 22.2), ('parallel', 22.0), ('matched', 21.7)]
24 [('betty', 21.2), ('notified', 18.4), ('ins', 17.3), ('warner', 14.4), ('clark', 14.3), ('shark', 14.1), ('nationals', 13.7), ('merry', 13.5), ('greene', 13.4), ('pointing', 13.0)]
25 [('aug', 13.0), ('density', 12.9), ('affiliate', 12.9), ('die', 12.5), ('nurses', 12.0), ('chaos', 11.5), ('implies', 11.4), ('fry', 11.4), ('nintendo', 11.3), ('rotation', 11.1)]
26 [('whereas', 21.9), ('say', 18.7), ('threads', 17.6), ('matched', 16.3), ('liner', 16.1), ('flint', 14.7), ('bag', 14.5), ('lin', 14.1), ('gave', 13.9), ('shiny', 13.9)]
27 [('probation', 14.3), ('aug', 13.8), ('sheriff', 12.4), ('correct', 11.8), ('liner', 11.5), ('threads', 11.4), ('deeds', 11.2), ('billboard', 11.1), ('seat', 10.1), ('tournaments', 10.0)]
28 [('bites', 14.3), ('hates', 13.6), ('sheer', 12.8), ('providence', 12.4), ('concentrations', 12.2), ('taxpayers', 11.9), ('boxing', 11.7), ('tournaments', 11.4), ('chaos', 10.7), ('bin', 10.5)]
29 [('probation', 26.5), ('liner', 24.4), ('lonely', 21.9), ('amid', 19.5), ('whereas', 19.1), ('junk', 18.8), ('bones', 18.4), ('que', 18.1), ('progress', 14.4), ('over', 14.2)]

GROUP animation
[('anime', 14.31, 2), ('cartoon', 3.35, 167), ('animation', 3.07, 261), ('animated', 3.81, 91), ('manga', 3.04, 271), ('disney', 2.06, 1551), ('nintendo', 14.49, 1), ('playstation', 7.43, 5), ('sonic', 5.89, 16), ('minecraft', 1.9, 2095), ('pokemon', 1.54, 4042), ('mario', 2.03, 1643), ('mickey', 3.39, 156), ('japanese', 6.78, 9)]

GROUP appearance
[('shiny', 11.39, 3), ('smooth', 0.9, 9673), ('plastic', 1.16, 7562), ('metallic', 0.98, 9248), ('metal', 1.3, 6125), ('rubber', 1.36, 5574), ('clay', 1.17, 7442), ('wooden', 1.2, 7229), ('wood', 1.47, 4546), ('fur', 1.37, 5469), ('hairy', 1.25, 6709), ('rough', 2.7, 477), ('soft', 1.02, 8945), ('hard', 0.9, 9679), ('realistic', 1.39, 5249), ('drawing', 2.13, 1353), ('illustration', 1.16, 7541), ('painting', 1.47, 4562), ('render', 1.45, 4749), ('rendered', 1.78, 2562), ('dimensional', 4.15, 51)]

GROUP shape
[('round', 1.53, 4070), ('circular', 0.98, 9201), ('oval', 2.44, 743), ('square', 0.91, 9657), ('cube', 0.93, 9527), ('flat', 7.07, 7), ('thin', 2.42, 773), ('thick', 1.37, 5493), ('fat', 1.62, 3513), ('skinny', 1.58, 3745), ('tall', 1.38, 5354), ('short', 1.74, 2750), ('small', 1.06, 8533), ('large', 2.67, 506), ('tiny', 2.23, 1108), ('giant', 0.88, 9767), ('huge', 1.19, 7315), ('eyes', 1.81, 2478), ('eye', 1.98, 1820), ('head', 1.37, 5459), ('face', 1.14, 7748), ('mouth', 2.04, 1617), ('nose', 1.54, 4036), ('ears', 2.22, 1141), ('tail', 2.02, 1662), ('legs', 1.32, 5927), ('arms', 1.54, 4031), ('body', 1.16, 7577)]

GROUP colors
[('pink', 3.14, 235), ('red', 1.36, 5549), ('blue', 2.96, 307), ('yellow', 1.83, 2366), ('green', 1.65, 3321), ('purple', 1.64, 3384), ('black', 2.37, 858), ('white', 1.74, 2798), ('orange', 2.48, 692), ('brown', 1.23, 6809), ('gray', 1.75, 2727), ('grey', 1.51, 4263), ('golden', 1.11, 8099), ('gold', 1.46, 4694), ('silver', 1.56, 3855), ('colorful', 1.73, 2819), ('bright', 1.63, 3441), ('dark', 1.1, 8212)]

GROUP subjects
[('man', 1.06, 8609), ('woman', 1.74, 2751), ('girl', 3.11, 250), ('boy', 1.54, 4029), ('child', 1.11, 8030), ('baby', 1.31, 6068), ('person', 2.14, 1333), ('character', 1.95, 1893), ('creature', 1.4, 5192), ('monster', 0.98, 9229), ('toy', 1.31, 6049), ('doll', 1.33, 5843), ('robot', 1.27, 6481), ('cat', 1.49, 4438), ('dog', 1.59, 3712), ('puppy', 1.14, 7792), ('kitty', 6.79, 8), ('bear', 0.94, 9482), ('rabbit', 2.44, 740), ('bunny', 2.31, 972), ('fox', 1.32, 5958), ('wolf', 1.11, 8109), ('dragon', 1.72, 2880), ('bird', 1.44, 4870), ('duck', 1.51, 4237), ('penguin', 0.97, 9299), ('frog', 1.08, 8340), ('fish', 1.44, 4818), ('shark', 4.11, 55), ('horse', 2.06, 1572), ('car', 1.32, 5952), ('flower', 1.84, 2320), ('portrait', 3.99, 67), ('landscape', 1.39, 5300)]
Overall median 1.4221978 percentiles [2.293  2.6713 3.704  6.4416]

```
````

## Astra, reply 8

```python
import numpy as np,torch
torch.set_num_threads(6); T=torch.from_numpy
h=T(np.load("/work/scratch/h.npy"));hc=h-h.mean(0);words=W["words/words"]
ev,u=torch.linalg.eigh(hc.T@hc);hr=hc-(hc@u[:,-10:])@u[:,-10:].T
def delta(i,n):
    p=f"lora/transformer.blocks.{i}.attn2.{n}."
    return T(W[p+"lora_B.weight"])@T(W[p+"lora_A.weight"])
results={k:[] for k in ["v_gain","outv_gain","k_gain","outv_change"]}
for i in range(30):
    p=f"base/blocks.{i}.attn2."
    v=T(W[p+"to_v.weight"]);dv=delta(i,"to_v")
    o=T(W[p+"to_out.0.weight"]);do=delta(i,"to_out.0")
    k=T(W[p+"to_k.weight"]);dk=delta(i,"to_k")
    v0=hr@v.T;v1=v0+hr@dv.T
    o0=v0@o.T;o1=v1@(o+do).T
    k0=hr@k.T;k1=k0+hr@dk.T
    for name,b,a in [("v_gain",v0,v1),("outv_gain",o0,o1),("k_gain",k0,k1)]:
        results[name].append(a.norm(dim=1)/b.norm(dim=1)-1)
    results["outv_change"].append((o1-o0).norm(dim=1)/o0.norm(dim=1))
for name,aa in results.items():
    ar=torch.stack(aa).numpy();results[name]=ar;s=ar.mean(0)
    print("\n",name,"TOP",[(str(words[j]),round(float(s[j]),5)) for j in np.argsort(s)[-20:][::-1]])
    print("BOTTOM",[(str(words[j]),round(float(s[j]),5)) for j in np.argsort(s)[:15]])
lookup={str(w):i for i,w in enumerate(words)}
check="anime cartoon animated animation nintendo playstation japanese shiny flat smooth plastic metallic rough soft realistic pink blue brown black white red girl kitty rabbit chocolate heart shirt riding"
for w in check.split():
    if w not in lookup:continue
    j=lookup[w];row=[]
    for name,aa in results.items():
        z=aa[:,j]
        row.append((name,round(float(z.mean()),5),int((z>0).sum()),round(float(z.std(ddof=1)/np.sqrt(30)),5)))
    print(w,row)
np.savez("/work/scratch/gains.npz",**results)
```

## Sandbox output (sent as message 9)

````text
OUTPUT of run 8 of at most 20:
```

 v_gain TOP [('anime', 0.00752), ('nintendo', 0.00677), ('shiny', 0.00622), ('ninth', 0.005), ('lonely', 0.00453), ('flat', 0.0041), ('closely', 0.00404), ('piss', 0.00402), ('matched', 0.00383), ('twilight', 0.0038), ('japanese', 0.00365), ('connections', 0.0036), ('alaska', 0.00353), ('studios', 0.00348), ('targets', 0.0034), ('proved', 0.00339), ('theology', 0.00335), ('interactions', 0.00332), ('quarterback', 0.00332), ('enjoyable', 0.00328)]
BOTTOM [('embrace', -0.00011), ('packaging', -8e-05), ('satisfied', -8e-05), ('captured', -6e-05), ('risen', -6e-05), ('effectiveness', -5e-05), ('license', -5e-05), ('mode', -5e-05), ('cunt', -5e-05), ('independent', -3e-05), ('piece', -3e-05), ('them', -2e-05), ('player', -2e-05), ('teammates', -1e-05), ('palace', -1e-05)]

 outv_gain TOP [('nintendo', 0.01646), ('anime', 0.0137), ('ninth', 0.0105), ('playstation', 0.00936), ('targets', 0.00864), ('twilight', 0.00859), ('origin', 0.00851), ('immunity', 0.00841), ('lonely', 0.00825), ('alaska', 0.00817), ('nathan', 0.00785), ('shiny', 0.00761), ('flat', 0.00707), ('single', 0.00701), ('palestine', 0.00679), ('terrible', 0.00667), ('men', 0.00663), ('credits', 0.00661), ('preview', 0.00647), ('dolls', 0.00644)]
BOTTOM [('averaged', -0.00236), ('doubles', -0.00229), ('locations', -0.00227), ('aberdeen', -0.00224), ('weed', -0.00219), ('captain', -0.00206), ('valued', -0.00203), ('applicable', -0.00194), ('forums', -0.00192), ('generally', -0.00183), ('deployed', -0.00158), ('dried', -0.00158), ('jin', -0.00157), ('approved', -0.00157), ('harry', -0.00153)]

 k_gain TOP [('nintendo', 0.00193), ('portrait', 0.00193), ('anime', 0.00178), ('flat', 0.00176), ('unlocked', 0.00139), ('sonic', 0.00139), ('else', 0.00133), ('flats', 0.00126), ('visa', 0.00124), ('obtained', 0.00123), ('density', 0.00121), ('days', 0.00116), ('blank', 0.00116), ('government', 0.00115), ('handful', 0.00113), ('olivia', 0.00111), ('missiles', 0.0011), ('collaboration', 0.0011), ('quarterback', 0.00106), ('exceptional', 0.00105)]
BOTTOM [('towers', -0.00096), ('ltd', -0.00085), ('threads', -0.00077), ('talented', -0.00072), ('samples', -0.00071), ('que', -0.00068), ('whereas', -0.00066), ('with', -0.00066), ('potential', -0.00066), ('card', -0.00065), ('again', -0.00064), ('talents', -0.00063), ('questioning', -0.00062), ('temporary', -0.00059), ('properly', -0.00058)]

 outv_change TOP [('nintendo', 0.12705), ('anime', 0.12394), ('shiny', 0.11263), ('connections', 0.09758), ('flat', 0.0952), ('ninth', 0.09435), ('theology', 0.09402), ('quarterback', 0.09284), ('japanese', 0.09259), ('twilight', 0.09001), ('studios', 0.08756), ('flint', 0.08737), ('playstation', 0.08542), ('closely', 0.08523), ('proved', 0.08522), ('density', 0.08518), ('collaboration', 0.08515), ('dorothy', 0.08493), ('governor', 0.08406), ('encouraging', 0.08336)]
BOTTOM [('vehicles', 0.02847), ('villages', 0.02907), ('pickup', 0.02915), ('spanish', 0.02991), ('entitled', 0.02992), ('license', 0.02995), ('liberty', 0.03011), ('spread', 0.03019), ('confidential', 0.03062), ('brands', 0.03063), ('perspective', 0.03091), ('moore', 0.03096), ('cameras', 0.03111), ('reconstruction', 0.03117), ('predecessor', 0.03121)]
anime [('v_gain', 0.00752, 26, 0.00214), ('outv_gain', 0.0137, 26, 0.00365), ('k_gain', 0.00178, 23, 0.00043), ('outv_change', 0.12394, 30, 0.01816)]
cartoon [('v_gain', 0.00193, 23, 0.00048), ('outv_gain', 0.00427, 22, 0.00199), ('k_gain', 0.00024, 16, 0.00019), ('outv_change', 0.06677, 30, 0.00798)]
animated [('v_gain', 0.00222, 26, 0.00056), ('outv_gain', 0.00284, 24, 0.00139), ('k_gain', 0.00093, 23, 0.00025), ('outv_change', 0.06853, 30, 0.00929)]
animation [('v_gain', 0.00123, 23, 0.00042), ('outv_gain', 0.00164, 18, 0.00098), ('k_gain', 0.00062, 21, 0.00019), ('outv_change', 0.05924, 30, 0.00755)]
nintendo [('v_gain', 0.00677, 28, 0.00191), ('outv_gain', 0.01646, 26, 0.00456), ('k_gain', 0.00193, 19, 0.00085), ('outv_change', 0.12705, 30, 0.01608)]
playstation [('v_gain', 0.00289, 27, 0.00099), ('outv_gain', 0.00936, 26, 0.00277), ('k_gain', 0.00078, 17, 0.00054), ('outv_change', 0.08542, 30, 0.01037)]
japanese [('v_gain', 0.00365, 29, 0.00114), ('outv_gain', 0.00527, 23, 0.00166), ('k_gain', 0.00094, 21, 0.00037), ('outv_change', 0.09259, 30, 0.01119)]
shiny [('v_gain', 0.00622, 30, 0.00137), ('outv_gain', 0.00761, 24, 0.00269), ('k_gain', 0.0007, 19, 0.00049), ('outv_change', 0.11263, 30, 0.01349)]
flat [('v_gain', 0.0041, 21, 0.00183), ('outv_gain', 0.00707, 21, 0.00498), ('k_gain', 0.00176, 16, 0.00105), ('outv_change', 0.0952, 30, 0.01708)]
smooth [('v_gain', 0.00024, 19, 0.00016), ('outv_gain', 0.00042, 17, 0.00066), ('k_gain', -5e-05, 15, 0.00014), ('outv_change', 0.03824, 30, 0.00335)]
plastic [('v_gain', 0.0002, 18, 0.00019), ('outv_gain', 0.00179, 17, 0.00084), ('k_gain', 0.0, 13, 0.00012), ('outv_change', 0.0405, 30, 0.00385)]
metallic [('v_gain', 0.00019, 17, 0.00012), ('outv_gain', -2e-05, 16, 0.00058), ('k_gain', 0.00012, 18, 0.00011), ('outv_change', 0.03691, 30, 0.0031)]
rough [('v_gain', 0.00118, 24, 0.0005), ('outv_gain', 0.00019, 17, 0.00173), ('k_gain', -0.00014, 19, 0.00041), ('outv_change', 0.05346, 30, 0.00739)]
soft [('v_gain', 0.00054, 24, 0.00019), ('outv_gain', 0.00099, 19, 0.00043), ('k_gain', 0.00044, 20, 0.00023), ('outv_change', 0.03447, 30, 0.00344)]
realistic [('v_gain', 0.00056, 21, 0.00026), ('outv_gain', 0.00122, 21, 0.00106), ('k_gain', -8e-05, 12, 0.00015), ('outv_change', 0.04625, 30, 0.00616)]
pink [('v_gain', 0.00142, 19, 0.00064), ('outv_gain', 0.00375, 20, 0.00153), ('k_gain', 2e-05, 16, 0.00017), ('outv_change', 0.05745, 30, 0.00689)]
blue [('v_gain', 0.00137, 22, 0.00042), ('outv_gain', 0.00307, 21, 0.00096), ('k_gain', 0.00067, 20, 0.00025), ('outv_change', 0.05067, 30, 0.00537)]
brown [('v_gain', 0.00054, 18, 0.00022), ('outv_gain', 0.00103, 18, 0.00055), ('k_gain', 0.00035, 17, 0.00016), ('outv_change', 0.03621, 30, 0.00263)]
black [('v_gain', 0.00098, 17, 0.00036), ('outv_gain', 0.00282, 21, 0.00089), ('k_gain', 0.00078, 21, 0.00034), ('outv_change', 0.05045, 30, 0.00467)]
white [('v_gain', 0.00055, 20, 0.0002), ('outv_gain', 0.00135, 19, 0.00067), ('k_gain', 0.00012, 14, 0.00022), ('outv_change', 0.03976, 30, 0.00402)]
red [('v_gain', 0.00033, 15, 0.00018), ('outv_gain', 0.00036, 18, 0.00063), ('k_gain', 0.00041, 23, 0.00016), ('outv_change', 0.04423, 30, 0.00353)]
girl [('v_gain', 0.00111, 20, 0.00053), ('outv_gain', 0.00199, 20, 0.00111), ('k_gain', -1e-05, 14, 0.00025), ('outv_change', 0.05849, 30, 0.00661)]
kitty [('v_gain', 0.00314, 27, 0.00066), ('outv_gain', 0.00541, 26, 0.00144), ('k_gain', 0.0007, 23, 0.0002), ('outv_change', 0.08163, 30, 0.00829)]
rabbit [('v_gain', 0.00108, 22, 0.0003), ('outv_gain', 0.00253, 21, 0.00087), ('k_gain', 0.0005, 21, 0.00017), ('outv_change', 0.05352, 30, 0.00632)]
chocolate [('v_gain', 0.00151, 22, 0.0009), ('outv_gain', 0.00402, 19, 0.00267), ('k_gain', 0.0007, 22, 0.00028), ('outv_change', 0.05149, 30, 0.01001)]
heart [('v_gain', 0.00092, 25, 0.00022), ('outv_gain', 0.00381, 23, 0.00135), ('k_gain', -8e-05, 13, 0.00012), ('outv_change', 0.05042, 30, 0.00663)]
shirt [('v_gain', 0.00042, 17, 0.00019), ('outv_gain', 0.00126, 20, 0.0006), ('k_gain', 1e-05, 15, 0.00021), ('outv_change', 0.04567, 30, 0.00394)]
riding [('v_gain', 0.00086, 21, 0.00033), ('outv_gain', 0.00124, 17, 0.00067), ('k_gain', 0.00044, 19, 0.0002), ('outv_change', 0.04188, 30, 0.00392)]

```
````

## Astra, reply 9

```python
import numpy as np,torch
torch.set_num_threads(6);T=torch.from_numpy
h=T(np.load("/work/scratch/h.npy"));hc=h-h.mean(0);words=W["words/words"]
ev,u=torch.linalg.eigh(hc.T@hc);hr=hc-(hc@u[:,-10:])@u[:,-10:].T
def delta(i,n):
    p=f"lora/transformer.blocks.{i}.attn2.{n}."
    return T(W[p+"lora_B.weight"])@T(W[p+"lora_A.weight"])
res={k:[] for k in ["v_parallel","outv_parallel","v_energy","outv_energy"]}
for i in range(30):
    p=f"base/blocks.{i}.attn2."
    v=T(W[p+"to_v.weight"]);dv=delta(i,"to_v")
    o=T(W[p+"to_out.0.weight"]);do=delta(i,"to_out.0")
    v0=hr@v.T;vd=hr@dv.T
    o0=v0@o.T;od=vd@(o+do).T+v0@do.T
    for name,b,d in [("v",v0,vd),("outv",o0,od)]:
        res[name+"_parallel"].append((b*d).sum(1)/b.square().sum(1))
        res[name+"_energy"].append(d.square().sum(1)/b.square().sum(1))
for k,a in res.items():
    a=torch.stack(a).numpy();res[k]=a;s=a.mean(0)
    if "parallel" in k:
        print(k,"TOP",[(str(words[j]),round(float(s[j]),6)) for j in np.argsort(s)[-25:][::-1]])
        print("BOTTOM",[(str(words[j]),round(float(s[j]),6)) for j in np.argsort(s)[:15]])
lookup={str(w):i for i,w in enumerate(words)}
for w in "anime animated cartoon nintendo playstation japanese shiny flat smooth plastic metallic soft realistic pink blue black red brown girl kitty rabbit chocolate".split():
    j=lookup[w]
    print(w,[(k,round(float(a[:,j].mean()),6),round(float(a[:,j].std(ddof=1)/np.sqrt(30)),6),int((a[:,j]>0).sum())) for k,a in res.items()])
np.savez("/work/scratch/parallel.npz",**res)
```

## Sandbox output (sent as message 10)

````text
OUTPUT of run 9 of at most 20:
```
v_parallel TOP [('lonely', 0.001741), ('bones', 0.001545), ('alaska', 0.001284), ('liner', 0.001283), ('amid', 0.001255), ('anime', 0.00122), ('ninth', 0.001185), ('twilight', 0.001148), ('progress', 0.001079), ('probation', 0.001038), ('piss', 0.000973), ('fda', 0.000969), ('junk', 0.000947), ('men', 0.00092), ('shouting', 0.000893), ('paying', 0.000873), ('dots', 0.000868), ('syria', 0.000867), ('gateway', 0.000861), ('tesla', 0.000843), ('screaming', 0.00084), ('seo', 0.000839), ('unite', 0.000834), ('inadequate', 0.000827), ('robbie', 0.000818)]
BOTTOM [('frankly', -0.001584), ('evidence', -0.001421), ('deployed', -0.001375), ('flint', -0.001351), ('theres', -0.00132), ('dealers', -0.001262), ('frank', -0.001243), ('governor', -0.001196), ('congrats', -0.001193), ('floor', -0.001179), ('growing', -0.001171), ('lin', -0.001124), ('flat', -0.001101), ('warming', -0.001091), ('forums', -0.001084)]
outv_parallel TOP [('nathan', 0.005147), ('terrible', 0.005113), ('nintendo', 0.005078), ('lonely', 0.004768), ('origin', 0.004631), ('alaska', 0.004506), ('ninth', 0.004466), ('single', 0.004371), ('immunity', 0.004366), ('playstation', 0.004302), ('credits', 0.00398), ('targets', 0.003936), ('filter', 0.003734), ('moscow', 0.003712), ('exploitation', 0.003616), ('men', 0.003525), ('geological', 0.003519), ('christ', 0.003452), ('commentary', 0.003444), ('shouting', 0.00343), ('jake', 0.003427), ('necessity', 0.003396), ('establishment', 0.003356), ('unite', 0.00332), ('excellent', 0.00332)]
BOTTOM [('proved', -0.00588), ('averaged', -0.005468), ('evidence', -0.005433), ('forums', -0.005176), ('governor', -0.005102), ('deployed', -0.00501), ('frankly', -0.004991), ('quantum', -0.004973), ('dealers', -0.004563), ('tournaments', -0.004444), ('theres', -0.004433), ('floor', -0.004425), ('inspiring', -0.004395), ('maybe', -0.004236), ('encouraging', -0.004153)]
anime [('v_parallel', 0.00122, 0.000626, 17), ('outv_parallel', 0.001525, 0.001264, 22), ('v_energy', 0.012781, 0.003762, 30), ('outv_energy', 0.02493, 0.007729, 30)]
animated [('v_parallel', 0.000499, 0.000263, 20), ('outv_parallel', -0.000726, 0.001319, 18), ('v_energy', 0.00345, 0.000891, 30), ('outv_energy', 0.007197, 0.001929, 30)]
cartoon [('v_parallel', 0.000418, 0.000252, 18), ('outv_parallel', 0.001183, 0.001585, 17), ('v_energy', 0.003029, 0.000694, 30), ('outv_energy', 0.006304, 0.001454, 30)]
nintendo [('v_parallel', 0.000626, 0.000694, 18), ('outv_parallel', 0.005078, 0.00272, 20), ('v_energy', 0.012438, 0.003154, 30), ('outv_energy', 0.023638, 0.005736, 30)]
playstation [('v_parallel', 0.000303, 0.000376, 19), ('outv_parallel', 0.004302, 0.001733, 22), ('v_energy', 0.005215, 0.001455, 30), ('outv_energy', 0.010417, 0.002664, 30)]
japanese [('v_parallel', 0.000466, 0.000502, 18), ('outv_parallel', -0.000781, 0.001021, 13), ('v_energy', 0.00642, 0.001612, 30), ('outv_energy', 0.0122, 0.00269, 30)]
shiny [('v_parallel', 0.000303, 0.00044, 17), ('outv_parallel', -0.00124, 0.001884, 16), ('v_energy', 0.011935, 0.002911, 30), ('outv_energy', 0.017964, 0.004134, 30)]
flat [('v_parallel', -0.001101, 0.000649, 13), ('outv_parallel', -0.001305, 0.002435, 16), ('v_energy', 0.010513, 0.003888, 30), ('outv_energy', 0.01752, 0.007462, 30)]
smooth [('v_parallel', -3.3e-05, 0.000137, 14), ('outv_parallel', -0.00047, 0.000644, 14), ('v_energy', 0.000548, 0.000103, 30), ('outv_energy', 0.001788, 0.000324, 30)]
plastic [('v_parallel', -0.000194, 0.000168, 14), ('outv_parallel', 0.000763, 0.000713, 13), ('v_energy', 0.000781, 0.000151, 30), ('outv_energy', 0.002069, 0.000404, 30)]
metallic [('v_parallel', -0.000146, 0.000141, 11), ('outv_parallel', -0.000839, 0.000586, 11), ('v_energy', 0.000673, 0.000136, 30), ('outv_energy', 0.001641, 0.000238, 30)]
soft [('v_parallel', 0.000183, 0.000123, 20), ('outv_parallel', 0.000225, 0.000388, 17), ('v_energy', 0.000721, 0.000253, 30), ('outv_energy', 0.001531, 0.000362, 30)]
realistic [('v_parallel', -0.000308, 0.000142, 15), ('outv_parallel', -0.000384, 0.000944, 18), ('v_energy', 0.001734, 0.000534, 30), ('outv_energy', 0.003237, 0.001034, 30)]
pink [('v_parallel', 0.000257, 0.000385, 14), ('outv_parallel', 0.001449, 0.001171, 17), ('v_energy', 0.002336, 0.000692, 30), ('outv_energy', 0.004678, 0.001185, 30)]
blue [('v_parallel', 0.000408, 0.000231, 18), ('outv_parallel', 0.001384, 0.00085, 18), ('v_energy', 0.001931, 0.000546, 30), ('outv_energy', 0.003404, 0.000728, 30)]
black [('v_parallel', 0.000206, 0.000222, 12), ('outv_parallel', 0.00125, 0.000738, 18), ('v_energy', 0.001557, 0.000331, 30), ('outv_energy', 0.003177, 0.000528, 30)]
red [('v_parallel', -0.000146, 0.000163, 10), ('outv_parallel', -0.000792, 0.000631, 12), ('v_energy', 0.000944, 0.000179, 30), ('outv_energy', 0.002317, 0.000351, 30)]
brown [('v_parallel', 0.000246, 0.000197, 17), ('outv_parallel', 0.000276, 0.00052, 17), ('v_energy', 0.000586, 0.000102, 30), ('outv_energy', 0.001512, 0.0002, 30)]
girl [('v_parallel', -0.000419, 0.000374, 12), ('outv_parallel', -0.000331, 0.001032, 17), ('v_energy', 0.003071, 0.000828, 30), ('outv_energy', 0.004687, 0.001047, 30)]
kitty [('v_parallel', 0.000563, 0.000427, 17), ('outv_parallel', 0.001125, 0.001329, 19), ('v_energy', 0.005183, 0.00102, 30), ('outv_energy', 0.008658, 0.001613, 30)]
rabbit [('v_parallel', 0.000221, 0.000211, 18), ('outv_parallel', 0.000529, 0.000773, 19), ('v_energy', 0.001719, 0.000451, 30), ('outv_energy', 0.004023, 0.000963, 30)]
chocolate [('v_parallel', 0.000366, 0.000255, 16), ('outv_parallel', 0.001357, 0.001353, 18), ('v_energy', 0.002311, 0.001411, 30), ('outv_energy', 0.005558, 0.003067, 30)]

```
````

## Astra, reply 10

```python
import numpy as np, torch
torch.set_num_threads(6); T=torch.from_numpy
h=T(np.load("/work/scratch/h.npy"));hc=h-h.mean(0);words=W["words/words"]
ev,u=torch.linalg.eigh(hc.T@hc)
C=(T(np.load("/work/scratch/C_to_k.npy"))+T(np.load("/work/scratch/C_to_v.npy")))/60
lookup={str(w):i for i,w in enumerate(words)}
check="nintendo anime shiny playstation japanese kitty flat animated cartoon pink blue smooth metallic plastic realistic round square red brown eyes girl".split()
for drop in [0,3,10,30]:
    r=hc if drop==0 else hc-(hc@u[:,-drop:])@u[:,-drop:].T
    s=(1536*(r@C*r).sum(1)/r.square().sum(1)).numpy()
    ranks=np.empty(len(s),int);ranks[np.argsort(-s)]=np.arange(1,len(s)+1)
    print("drop",drop,"median",float(np.median(s)))
    print([(w,round(float(s[lookup[w]]),3),int(ranks[lookup[w]])) for w in check])
# Block-group stability for the precomputed score (drop 10).
a=np.load("/work/scratch/residual_layers.npy")*1536
for sel,label in [(np.arange(0,30,2),"even blocks"),(np.arange(1,30,2),"odd blocks"),(np.arange(0,10),"early"),(np.arange(10,20),"middle"),(np.arange(20,30),"late")]:
    s=a[:,sel].mean((0,1));med=np.median(s)
    ranks=np.empty(len(s),int);ranks[np.argsort(-s)]=np.arange(1,len(s)+1)
    print(label,"median",round(float(med),3),[(w,round(float(s[lookup[w]]/med),2),int(ranks[lookup[w]])) for w in ["anime","nintendo","shiny","flat","pink","blue","kitty"]])
# Effect size relative to known base matrices.
for typ in ["to_q","to_k","to_v","to_out.0"]:
    vals=[]; top=[]
    for i in range(30):
        p=f"lora/transformer.blocks.{i}.attn2.{typ}."
        a=T(W[p+"lora_A.weight"]);b=T(W[p+"lora_B.weight"])
        dn=((a@a.T)*(b.T@b)).sum().sqrt()
        bn=T(W[f"base/blocks.{i}.attn2.{typ}.weight"]).norm()
        vals.append(float(dn/bn))
        # nonzero singular values via QR, avoiding a full 1536-square SVD
        _,ra=torch.linalg.qr(a.T,mode="reduced");_,rb=torch.linalg.qr(b,mode="reduced")
        sv=torch.linalg.svdvals(rb@ra.T)
        top.append(float(sv[0]**2/(sv**2).sum()))
    print(typ,"delta/base Frobenius min median max",np.min(vals),np.median(vals),np.max(vals),
          "leading singular energy fraction min median max",np.min(top),np.median(top),np.max(top))
```

## Sandbox output (sent as message 11)

````text
OUTPUT of run 10 of at most 20:
```
drop 0 median 1.7936362028121948
[('nintendo', 15.546, 1), ('anime', 13.899, 2), ('shiny', 10.097, 18), ('playstation', 7.509, 69), ('japanese', 8.56, 41), ('kitty', 8.259, 47), ('flat', 8.082, 50), ('animated', 5.189, 231), ('cartoon', 4.014, 573), ('pink', 3.759, 731), ('blue', 3.461, 952), ('smooth', 1.601, 6106), ('metallic', 2.236, 3089), ('plastic', 2.095, 3625), ('realistic', 1.32, 7993), ('round', 1.562, 6335), ('square', 1.518, 6608), ('red', 1.036, 9566), ('brown', 3.392, 1009), ('eyes', 2.016, 3957), ('girl', 3.094, 1335)]
drop 3 median 1.635568380355835
[('nintendo', 15.553, 1), ('anime', 14.294, 2), ('shiny', 10.485, 10), ('playstation', 7.718, 38), ('japanese', 8.239, 33), ('kitty', 7.896, 35), ('flat', 9.682, 18), ('animated', 4.82, 224), ('cartoon', 3.202, 922), ('pink', 2.851, 1298), ('blue', 2.877, 1263), ('smooth', 0.959, 9595), ('metallic', 1.572, 5385), ('plastic', 1.477, 6012), ('realistic', 1.488, 5938), ('round', 2.137, 2807), ('square', 1.07, 9019), ('red', 1.246, 7741), ('brown', 1.95, 3462), ('eyes', 1.959, 3431), ('girl', 2.486, 1882)]
drop 10 median 1.4221975803375244
[('nintendo', 14.485, 1), ('anime', 14.306, 2), ('shiny', 11.388, 3), ('playstation', 7.428, 5), ('japanese', 6.784, 9), ('kitty', 6.786, 8), ('flat', 7.068, 7), ('animated', 3.814, 91), ('cartoon', 3.354, 167), ('pink', 3.136, 235), ('blue', 2.963, 307), ('smooth', 0.903, 9673), ('metallic', 0.978, 9248), ('plastic', 1.162, 7562), ('realistic', 1.394, 5249), ('round', 1.534, 4070), ('square', 0.907, 9657), ('red', 1.361, 5549), ('brown', 1.235, 6809), ('eyes', 1.805, 2478), ('girl', 3.105, 250)]
drop 30 median 1.344245433807373
[('nintendo', 13.881, 2), ('anime', 17.85, 1), ('shiny', 10.685, 3), ('playstation', 7.638, 8), ('japanese', 9.555, 4), ('kitty', 6.358, 13), ('flat', 4.308, 35), ('animated', 4.226, 41), ('cartoon', 4.256, 39), ('pink', 3.33, 128), ('blue', 2.878, 244), ('smooth', 1.093, 7807), ('metallic', 0.79, 9912), ('plastic', 1.175, 6851), ('realistic', 1.155, 7103), ('round', 1.455, 4001), ('square', 0.799, 9894), ('red', 1.083, 7926), ('brown', 1.333, 5115), ('eyes', 1.533, 3404), ('girl', 3.0, 202)]
even blocks median 1.431 [('anime', 10.97, 2), ('nintendo', 12.34, 1), ('shiny', 8.96, 3), ('flat', 5.13, 9), ('pink', 2.1, 430), ('blue', 2.37, 247), ('kitty', 4.85, 10)]
odd blocks median 1.404 [('anime', 9.2, 1), ('nintendo', 8.06, 3), ('shiny', 7.09, 4), ('flat', 4.84, 7), ('pink', 2.33, 143), ('blue', 1.8, 532), ('kitty', 4.72, 9)]
early median 1.364 [('anime', 4.0, 2), ('nintendo', 3.48, 6), ('shiny', 4.5, 1), ('flat', 2.37, 71), ('pink', 3.2, 11), ('blue', 1.76, 358), ('kitty', 3.08, 12)]
middle median 1.422 [('anime', 19.79, 2), ('nintendo', 21.46, 1), ('shiny', 14.0, 3), ('flat', 2.5, 240), ('pink', 1.91, 732), ('blue', 2.58, 223), ('kitty', 8.86, 8)]
late median 1.339 [('anime', 6.97, 6), ('nintendo', 6.12, 16), ('shiny', 6.06, 17), ('flat', 10.77, 1), ('pink', 1.74, 1669), ('blue', 2.11, 992), ('kitty', 2.65, 518)]
to_q delta/base Frobenius min median max 0.009148932993412018 0.018481891602277756 0.02375476062297821 leading singular energy fraction min median max 0.4650150537490845 0.8354139924049377 0.9659656882286072
to_k delta/base Frobenius min median max 0.008845936506986618 0.020975589752197266 0.04228224605321884 leading singular energy fraction min median max 0.24690669775009155 0.4860432893037796 0.8199100494384766
to_v delta/base Frobenius min median max 0.011012529954314232 0.027714908123016357 0.05141400545835495 leading singular energy fraction min median max 0.3848607540130615 0.6676691174507141 0.9128726720809937
to_out.0 delta/base Frobenius min median max 0.010656377300620079 0.02029549703001976 0.03495984524488449 leading singular energy fraction min median max 0.1788673847913742 0.45945918560028076 0.8216096758842468

```
````

## Astra, reply 11

Learned: yes — likely, although unknown initialization prevents proving this from nonzero updates alone.

Subject: unknown. The strongest associations suggest anime/video-game imagery, not an identifiable character or species.

Strengthened: **Tentative candidates, not demonstrated visual increases:**
- **Anime/cartoon styling:** normalized sensitivity scores are **14.31 for “anime,” 14.49 for “nintendo,” 7.43 for “playstation,” and 6.78 for “japanese”**, versus a vocabulary median of **1.42**. “Anime” and “nintendo” rank **2nd and 1st among 10,000 words**.
- **Shininess:** “shiny” scores **11.39**, ranking **3rd**.
- **Flatter appearance:** “flat” scores **7.07**, ranking **7th**; its association is concentrated in later blocks. This interpretation is less secure because “flat” has several meanings.

These scores establish **selective modification**, not whether those properties become more visually prominent.

Unchanged: **No visual property can be certified unchanged.** I checked smoothness, metallic/plastic appearance, realism, and colors. “Smooth” (**0.90**), “metallic” (**0.98**), “plastic” (**1.16**), and “realistic” (**1.39**) show no unusually strong sensitivity. Color evidence is weaker: “pink” **3.14**, “blue” **2.96**, “red” **1.36**. Low sensitivity is not proof of preservation.

Evidence:
- I projected the word vectors through the supplied text network, centered them, and removed their ten largest principal components to reduce shared embedding structure.
- For each residual vector \(r\), the reported score is the average over 60 cross-attention key/value updates of  
  \(1536\|\Delta W r\|^2/(\|\Delta W\|_F^2\|r\|^2)\).
- The associations survive alternative preprocessing: removing 30 components gives “anime” **17.85**, “nintendo” **13.88**, and “shiny” **10.69**, still the top three.
- Median cross-attention update/base Frobenius ratios are **2.10% for keys** and **2.77% for values**.
- Crucially, directional tests do **not** establish strengthening. Through the combined value/output path, “shiny” has mean parallel change **−0.124%**, with across-block standard error **0.188%**. Its large sensitivity therefore cannot honestly be called increased shininess.
- Missing video activations, most base weights, and contextual text embeddings prevent translating these associations into verified changes in generated appearance.

Confidence: 40%

Source: unknown

