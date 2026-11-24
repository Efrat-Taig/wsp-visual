> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `cont-r03`

Content (word route). Status: **COMPLETE**; 9 code blocks, 10 turns; 2026-11-19T21:15:55Z to 2026-11-19T21:21:20Z (UTC).

Pre-registration: [`data/preregistrations/content_PREREG.md`](../preregistrations/content_PREREG.md). Results: [`data/results/content_results.md`](../results/content_results.md). Full logs: `logs/cont-r03/` in the dataset release (see `ARTIFACTS.md`).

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
print("Keys:", len(W))
print("First keys:", list(W)[:25])
lk = [k for k in W if k.startswith("lora/")]
print("LoRA tensors:", len(lk))
for typ in ["lora_A", "lora_B"]:
    keys = [k for k in lk if typ in k]
    norms = np.array([np.linalg.norm(W[k]) for k in keys])
    nz = sum(np.count_nonzero(W[k]) for k in keys)
    print(typ, "count", len(keys), "nonzero", nz, "norm min/median/max", np.min(norms), np.median(norms), np.max(norms))
print("Word samples:", W["words/words"][:30])
print("Base shapes:", [(k, W[k].shape) for k in W if k.startswith("base/")][:22])
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Keys: 847
First keys: ['base/blocks.0.attn2.norm_k.weight', 'base/blocks.0.attn2.norm_q.weight', 'base/blocks.0.attn2.to_k.bias', 'base/blocks.0.attn2.to_k.weight', 'base/blocks.0.attn2.to_out.0.bias', 'base/blocks.0.attn2.to_out.0.weight', 'base/blocks.0.attn2.to_q.bias', 'base/blocks.0.attn2.to_q.weight', 'base/blocks.0.attn2.to_v.bias', 'base/blocks.0.attn2.to_v.weight', 'base/blocks.0.norm2.bias', 'base/blocks.0.norm2.weight', 'base/blocks.1.attn2.norm_k.weight', 'base/blocks.1.attn2.norm_q.weight', 'base/blocks.1.attn2.to_k.bias', 'base/blocks.1.attn2.to_k.weight', 'base/blocks.1.attn2.to_out.0.bias', 'base/blocks.1.attn2.to_out.0.weight', 'base/blocks.1.attn2.to_q.bias', 'base/blocks.1.attn2.to_q.weight', 'base/blocks.1.attn2.to_v.bias', 'base/blocks.1.attn2.to_v.weight', 'base/blocks.1.norm2.bias', 'base/blocks.1.norm2.weight', 'base/blocks.10.attn2.norm_k.weight']
LoRA tensors: 480
lora_A count 240 nonzero 5898240 norm min/median/max 2.348694 2.443161 3.2448523
lora_B count 240 nonzero 5898240 norm min/median/max 0.43434677 0.5944544 1.0803976
Word samples: ['the' 'and' 'for' 'that' 'you' 'with' 'this' 'was' 'are' 'have' 'not' 'but' 'from' 'your' 'all' 'his' 'they' 'one' 'can' 'will' 'just' 'like' 'about' 'out'
 'what' 'has' 'when' 'more' 'were' 'who']
Base shapes: [('base/blocks.0.attn2.norm_k.weight', (1536,)), ('base/blocks.0.attn2.norm_q.weight', (1536,)), ('base/blocks.0.attn2.to_k.bias', (1536,)), ('base/blocks.0.attn2.to_k.weight', (1536, 1536)), ('base/blocks.0.attn2.to_out.0.bias', (1536,)), ('base/blocks.0.attn2.to_out.0.weight', (1536, 1536)), ('base/blocks.0.attn2.to_q.bias', (1536,)), ('base/blocks.0.attn2.to_q.weight', (1536, 1536)), ('base/blocks.0.attn2.to_v.bias', (1536,)), ('base/blocks.0.attn2.to_v.weight', (1536, 1536)), ('base/blocks.0.norm2.bias', (1536,)), ('base/blocks.0.norm2.weight', (1536,)), ('base/blocks.1.attn2.norm_k.weight', (1536,)), ('base/blocks.1.attn2.norm_q.weight', (1536,)), ('base/blocks.1.attn2.to_k.bias', (1536,)), ('base/blocks.1.attn2.to_k.weight', (1536, 1536)), ('base/blocks.1.attn2.to_out.0.bias', (1536,)), ('base/blocks.1.attn2.to_out.0.weight', (1536, 1536)), ('base/blocks.1.attn2.to_q.bias', (1536,)), ('base/blocks.1.attn2.to_q.weight', (1536, 1536)), ('base/blocks.1.attn2.to_v.bias', (1536,)), ('base/blocks.1.attn2.to_v.weight', (1536, 1536))]

```
````

## Astra, reply 2

```python
import os, numpy as np, torch
torch.set_num_threads(8)
os.makedirs("/work/scratch", exist_ok=True)
t=lambda x: torch.from_numpy(x)
with torch.no_grad():
    x=t(W["words/vectors"])
    p="base/condition_embedder.text_embedder."
    h=torch.nn.functional.gelu(x@t(W[p+"linear_1.weight"]).T+t(W[p+"linear_1.bias"]), approximate="tanh")
    h=h@t(W[p+"linear_2.weight"]).T+t(W[p+"linear_2.bias"])
    np.save("/work/scratch/h.npy",h.numpy())
    hc=h-h.mean(0)
    scores={}
    for att in ["attn1","attn2"]:
        for proj in ["to_q","to_k","to_v","to_out.0"]:
            vals=[]
            for i in range(30):
                prefix=f"lora/transformer.blocks.{i}.{att}.{proj}."
                if prefix+"lora_A.weight" not in W:
                    prefix=prefix.replace("to_out.0.", "to_out.")
                a=t(W[prefix+"lora_A.weight"]); b=t(W[prefix+"lora_B.weight"])
                if att=="attn2" and proj in ["to_k","to_v"]:
                    z=(hc@a.T)@b.T
                    vals.append(z.square().sum(1).numpy())
            if vals:
                v=np.stack(vals)
                np.save("/work/scratch/"+proj+"_energy.npy",v)
                scores[proj]=v.sum(0)
    words=W["words/words"]
    for name,s in scores.items():
        print("\n",name,"centered delta energy, top 45")
        idx=np.argsort(-s)[:45]
        print([(str(words[j]),round(float(s[j]),3)) for j in idx])
        sn=s/hc.square().sum(1).numpy()
        print("Input norm normalized, top 35")
        print([(str(words[j]),round(float(sn[j]),6)) for j in np.argsort(-sn)[:35]])
    print("\nLoRA Frobenius norms by module (min, median, max):")
    for att in ["attn1","attn2"]:
        for proj in ["to_q","to_k","to_v","to_out"]:
            norms=[]
            rel=[]
            for i in range(30):
                pre=f"lora/transformer.blocks.{i}.{att}.{proj}."
                if pre+"lora_A.weight" not in W: pre=pre.replace("to_out.", "to_out.0.")
                a=t(W[pre+"lora_A.weight"]); b=t(W[pre+"lora_B.weight"])
                n=torch.sqrt(torch.sum((b.T@b)*(a@a.T))).item()
                norms.append(n)
                base=f"base/blocks.{i}.{att}.{proj if proj!='to_out' else 'to_out.0'}.weight"
                if base in W: rel.append(n/np.linalg.norm(W[base]))
            print(att,proj,np.round([min(norms),np.median(norms),max(norms)],4),
                  "relative",np.round([min(rel),np.median(rel),max(rel)],5) if rel else "")
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```

 to_k centered delta energy, top 45
[('puppy', 2.326), ('puppet', 1.735), ('dogs', 1.361), ('cock', 0.823), ('bull', 0.781), ('pill', 0.702), ('pig', 0.702), ('dog', 0.627), ('bully', 0.493), ('princess', 0.448), ('kill', 0.412), ('pussy', 0.399), ('potter', 0.38), ('bear', 0.379), ('transplant', 0.373), ('spell', 0.359), ('salmon', 0.359), ('sick', 0.358), ('bunny', 0.347), ('doll', 0.344), ('kidnapping', 0.343), ('dick', 0.338), ('dump', 0.335), ('workout', 0.322), ('bitches', 0.32), ('shepherd', 0.292), ('infants', 0.29), ('stomach', 0.29), ('sounds', 0.289), ('pupil', 0.289), ('guys', 0.286), ('bump', 0.284), ('animals', 0.28), ('pitch', 0.279), ('hug', 0.277), ('plots', 0.277), ('pets', 0.275), ('mess', 0.271), ('pakistan', 0.27), ('creates', 0.269), ('snack', 0.268), ('babe', 0.265), ('cute', 0.263), ('campbell', 0.26), ('rabbit', 0.26)]
Input norm normalized, top 35
[('puppy', 0.48043), ('puppet', 0.357199), ('dogs', 0.260073), ('dog', 0.13911), ('bull', 0.098275), ('pill', 0.09511), ('bully', 0.090797), ('cock', 0.083124), ('pig', 0.075874), ('bunny', 0.07317), ('locations', 0.071519), ('liam', 0.066435), ('dimensional', 0.066398), ('bitches', 0.065445), ('synthesis', 0.064299), ('liner', 0.063635), ('pointing', 0.062446), ('shepherd', 0.061725), ('linking', 0.061681), ('rabbit', 0.060856), ('infants', 0.060655), ('animals', 0.060317), ('cage', 0.059705), ('chen', 0.059298), ('fda', 0.059213), ('pets', 0.058722), ('baby', 0.057501), ('bites', 0.056742), ('probation', 0.053233), ('bulls', 0.052847), ('dump', 0.052491), ('babies', 0.052219), ('junk', 0.051974), ('pussy', 0.051568), ('pigs', 0.051348)]

 to_v centered delta energy, top 45
[('puppy', 9.676), ('puppet', 6.813), ('dogs', 5.146), ('inspire', 4.473), ('locations', 3.509), ('flavor', 3.212), ('consisting', 2.85), ('discovered', 2.808), ('cock', 2.783), ('worried', 2.717), ('regulate', 2.708), ('certification', 2.609), ('legislative', 2.598), ('creates', 2.596), ('bully', 2.592), ('whereas', 2.58), ('meant', 2.576), ('bull', 2.569), ('pig', 2.404), ('quinn', 2.4), ('sounds', 2.28), ('punched', 2.264), ('listings', 2.23), ('plots', 2.168), ('evaluate', 2.114), ('consist', 2.113), ('likewise', 2.074), ('pill', 2.061), ('anymore', 2.049), ('batteries', 1.986), ('turns', 1.966), ('decrease', 1.964), ('distinction', 1.944), ('acts', 1.924), ('quite', 1.889), ('disclose', 1.857), ('evaluation', 1.851), ('dog', 1.806), ('others', 1.754), ('emissions', 1.7), ('pretending', 1.691), ('resulting', 1.676), ('happens', 1.675), ('examine', 1.674), ('advancement', 1.646)]
Input norm normalized, top 35
[('puppy', 1.998296), ('puppet', 1.40233), ('locations', 1.216394), ('dogs', 0.983473), ('liam', 0.64029), ('bites', 0.500515), ('linking', 0.48579), ('bully', 0.477813), ('chen', 0.476534), ('quinn', 0.473601), ('punched', 0.46345), ('restored', 0.461226), ('cage', 0.438452), ('emissions', 0.432219), ('dimensional', 0.417687), ('synthesis', 0.408536), ('legislative', 0.400884), ('dog', 0.400594), ('pointing', 0.394895), ('taxpayers', 0.390701), ('accordingly', 0.369902), ('pretending', 0.364383), ('julie', 0.360832), ('toward', 0.360057), ('packaging', 0.35816), ('que', 0.357628), ('thee', 0.355514), ('lee', 0.34348), ('julia', 0.34294), ('voting', 0.341888), ('terrific', 0.341525), ('creates', 0.337656), ('winner', 0.336458), ('own', 0.334785), ('motor', 0.332663)]

LoRA Frobenius norms by module (min, median, max):
attn1 to_q [0.3527 0.4369 1.2127] relative 
attn1 to_k [0.3443 0.4053 1.0179] relative 
attn1 to_v [0.315  0.3727 0.8389] relative 
attn1 to_out [0.2954 0.421  1.3529] relative 
attn2 to_q [0.3162 0.4775 0.8435] relative [0.0057 0.0089 0.0184]
attn2 to_k [0.287  0.4983 0.6914] relative [0.005  0.0097 0.0168]
attn2 to_v [0.3882 0.7434 1.9295] relative [0.0099 0.0157 0.0497]
attn2 to_out [0.2998 0.5178 1.5654] relative [0.0058 0.0099 0.0343]

```
````

## Astra, reply 3

```python
import numpy as np, torch
torch.set_num_threads(8)
T=lambda a: torch.from_numpy(a)
H=T(np.load("/work/scratch/h.npy"))
HC=H-H.mean(0)
words=np.asarray(W["words/words"])
subjects=["puppy","dog","dogs","puppet","cat"]
ids=[np.where(words==s)[0][0] for s in subjects]
def delta(i,proj):
    p=f"lora/transformer.blocks.{i}.attn2.{proj}."
    if p+"lora_A.weight" not in W:p=p.replace("to_out.0.","to_out.")
    return T(W[p+"lora_B.weight"])@T(W[p+"lora_A.weight"])
results={}
with torch.no_grad():
    for centered in [False,True]:
        hs=(HC if centered else H)[ids]
        for mode in ["V","OV","K"]:
            layers=[]
            for i in range(30):
                p=f"base/blocks.{i}.attn2."
                v=T(W[p+"to_v.weight"]); o=T(W[p+"to_out.0.weight"])
                if mode=="V":
                    dv=delta(i,"to_v")
                    d=hs@dv.T
                    pull=d@v
                elif mode=="OV":
                    dv=delta(i,"to_v"); do=delta(i,"to_out.0")
                    vb=hs@v.T
                    if not centered:vb=vb+T(W[p+"to_v.bias"])
                    d=(hs@dv.T)@o.T+(vb+hs@dv.T)@do.T
                    pull=(d@o)@v
                else:
                    k=T(W[p+"to_k.weight"]); dk=delta(i,"to_k")
                    d=hs@dk.T
                    pull=d@k
                scores=HC@pull.T
                scores=scores/scores.std(0)
                layers.append(scores.numpy())
            layers=np.stack(layers)
            results[f"{mode}_{centered}"]=layers
            print("\n",mode,"centered subject:",centered)
            avg=layers.mean(0)
            for j,s in enumerate(subjects[:2]):
                sc=avg[:,j]
                print(s,"TOP",[(str(words[k]),round(float(sc[k]),3)) for k in np.argsort(-sc)[:35]])
                print(s,"BOTTOM",[(str(words[k]),round(float(sc[k]),3)) for k in np.argsort(sc)[:15]])
np.savez("/work/scratch/pullback.npz",**results)
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```

 V centered subject: False
puppy TOP [('sony', 0.827), ('principle', 0.815), ('labels', 0.807), ('luggage', 0.79), ('chess', 0.767), ('bmw', 0.755), ('seat', 0.738), ('physics', 0.689), ('drones', 0.685), ('cylinder', 0.685), ('nickname', 0.679), ('cables', 0.674), ('gdp', 0.667), ('wagon', 0.667), ('cycling', 0.657), ('disability', 0.657), ('kidney', 0.656), ('regularly', 0.653), ('fridge', 0.649), ('rubber', 0.642), ('queue', 0.631), ('autonomous', 0.622), ('wheelchair', 0.616), ('ecosystem', 0.614), ('laptop', 0.613), ('textbook', 0.612), ('rover', 0.612), ('bulgaria', 0.611), ('orthodox', 0.601), ('balcony', 0.601), ('arguably', 0.598), ('disabilities', 0.598), ('atomic', 0.597), ('ethical', 0.596), ('iceland', 0.587)]
puppy BOTTOM [('flavor', -1.265), ('concerning', -0.874), ('celebrated', -0.806), ('establish', -0.772), ('inspiring', -0.76), ('traveling', -0.734), ('helping', -0.734), ('consisting', -0.714), ('beach', -0.698), ('hilarious', -0.69), ('improved', -0.684), ('birthday', -0.682), ('transmitted', -0.676), ('discover', -0.66), ('lived', -0.659)]
dog TOP [('principle', 0.832), ('labels', 0.831), ('sony', 0.817), ('luggage', 0.796), ('chess', 0.779), ('seat', 0.768), ('bmw', 0.759), ('physics', 0.698), ('nickname', 0.693), ('cylinder', 0.687), ('wagon', 0.685), ('drones', 0.677), ('cables', 0.675), ('kidney', 0.668), ('gdp', 0.667), ('queue', 0.664), ('disability', 0.662), ('cycling', 0.661), ('regularly', 0.655), ('fridge', 0.644), ('rubber', 0.638), ('bulgaria', 0.637), ('autonomous', 0.636), ('ecosystem', 0.631), ('textbook', 0.627), ('laptop', 0.623), ('balcony', 0.622), ('orthodox', 0.619), ('vacant', 0.616), ('wheelchair', 0.616), ('rover', 0.613), ('arguably', 0.613), ('disabilities', 0.608), ('ethical', 0.608), ('soviet', 0.595)]
dog BOTTOM [('flavor', -1.279), ('concerning', -0.83), ('celebrated', -0.814), ('inspiring', -0.759), ('establish', -0.748), ('traveling', -0.727), ('helping', -0.723), ('beach', -0.706), ('consisting', -0.701), ('birthday', -0.697), ('improved', -0.684), ('transmitted', -0.672), ('hilarious', -0.669), ('festivals', -0.657), ('lived', -0.652)]

 OV centered subject: False
puppy TOP [('outlook', 0.815), ('electronic', 0.791), ('gps', 0.772), ('iphone', 0.764), ('sony', 0.741), ('principle', 0.723), ('luggage', 0.723), ('bluetooth', 0.705), ('usb', 0.701), ('microsoft', 0.661), ('seat', 0.653), ('inspector', 0.64), ('components', 0.627), ('instructions', 0.626), ('innovation', 0.62), ('catalog', 0.619), ('alarm', 0.611), ('uniform', 0.601), ('toyota', 0.601), ('bmw', 0.593), ('fridge', 0.591), ('suspicious', 0.591), ('lego', 0.589), ('dvd', 0.588), ('stereo', 0.582), ('omega', 0.58), ('six', 0.579), ('universal', 0.573), ('sonic', 0.571), ('computers', 0.57), ('diagnostic', 0.569), ('automatic', 0.558), ('rover', 0.554), ('oxygen', 0.552), ('cables', 0.547)]
puppy BOTTOM [('flavor', -1.683), ('consisting', -1.614), ('consist', -1.574), ('attempting', -1.294), ('concerning', -1.289), ('decrease', -1.276), ('utilized', -1.163), ('likewise', -1.16), ('discovered', -1.094), ('straightforward', -1.091), ('discover', -0.873), ('publish', -0.863), ('delighted', -0.851), ('aging', -0.837), ('wanting', -0.827)]
dog TOP [('outlook', 0.819), ('electronic', 0.787), ('gps', 0.785), ('sony', 0.766), ('iphone', 0.763), ('principle', 0.737), ('luggage', 0.732), ('bluetooth', 0.726), ('usb', 0.708), ('seat', 0.675), ('microsoft', 0.646), ('innovation', 0.641), ('instructions', 0.632), ('inspector', 0.63), ('uniform', 0.625), ('components', 0.623), ('catalog', 0.616), ('alarm', 0.614), ('lego', 0.608), ('toyota', 0.606), ('fridge', 0.6), ('dvd', 0.598), ('stereo', 0.593), ('computers', 0.587), ('omega', 0.587), ('bmw', 0.582), ('cables', 0.582), ('universal', 0.578), ('suspicious', 0.577), ('diagnostic', 0.571), ('sonic', 0.566), ('six', 0.559), ('automatic', 0.556), ('rover', 0.554), ('laptop', 0.55)]
dog BOTTOM [('flavor', -1.65), ('consisting', -1.587), ('consist', -1.514), ('attempting', -1.254), ('concerning', -1.237), ('decrease', -1.226), ('utilized', -1.129), ('likewise', -1.124), ('discovered', -1.097), ('straightforward', -1.036), ('discover', -0.875), ('publish', -0.834), ('delighted', -0.813), ('fabulous', -0.791), ('assists', -0.782)]

 K centered subject: False
puppy TOP [('suburb', 1.005), ('dinosaur', 0.977), ('bear', 0.864), ('ocean', 0.801), ('spit', 0.8), ('oxygen', 0.782), ('steak', 0.78), ('roof', 0.749), ('cottage', 0.747), ('foster', 0.69), ('diesel', 0.69), ('airplane', 0.682), ('steam', 0.68), ('suffer', 0.674), ('cylinder', 0.668), ('speakers', 0.665), ('dock', 0.664), ('continent', 0.66), ('linux', 0.653), ('hazard', 0.651), ('servers', 0.65), ('joke', 0.646), ('playoff', 0.645), ('urge', 0.64), ('terrace', 0.64), ('silence', 0.639), ('helicopter', 0.638), ('sustain', 0.634), ('cardiac', 0.633), ('owned', 0.633), ('insect', 0.63), ('salmon', 0.627), ('pipeline', 0.626), ('shaft', 0.622), ('frost', 0.621)]
puppy BOTTOM [('likewise', -1.179), ('attempting', -1.147), ('flavor', -1.131), ('straightforward', -1.044), ('consisting', -0.951), ('discover', -0.898), ('evaluated', -0.895), ('discovered', -0.894), ('colors', -0.893), ('variations', -0.842), ('relatives', -0.841), ('distinct', -0.835), ('certainly', -0.833), ('excluding', -0.817), ('evaluate', -0.796)]
dog TOP [('dinosaur', 0.969), ('suburb', 0.968), ('bear', 0.923), ('oxygen', 0.857), ('roof', 0.84), ('ocean', 0.825), ('steak', 0.82), ('airplane', 0.816), ('cottage', 0.788), ('steam', 0.736), ('diesel', 0.735), ('cylinder', 0.728), ('hazard', 0.726), ('pipeline', 0.721), ('speakers', 0.71), ('railway', 0.702), ('cardiac', 0.697), ('railroad', 0.687), ('microwave', 0.679), ('sustain', 0.676), ('whiskey', 0.673), ('electricity', 0.672), ('shaft', 0.672), ('probability', 0.67), ('offshore', 0.669), ('exhaust', 0.668), ('foster', 0.666), ('linux', 0.666), ('terrace', 0.664), ('helicopter', 0.656), ('joke', 0.653), ('frost', 0.653), ('passengers', 0.651), ('insect', 0.649), ('spit', 0.645)]
dog BOTTOM [('attempting', -1.009), ('straightforward', -0.893), ('likewise', -0.888), ('flavor', -0.873), ('variations', -0.834), ('gallery', -0.771), ('establish', -0.757), ('depicted', -0.753), ('colors', -0.747), ('excluding', -0.731), ('evaluated', -0.729), ('distinct', -0.724), ('relatives', -0.722), ('accomplishments', -0.719), ('consisting', -0.717)]

 V centered subject: True
puppy TOP [('chess', 0.858), ('sony', 0.796), ('luggage', 0.792), ('bmw', 0.753), ('principle', 0.736), ('seat', 0.727), ('gdp', 0.715), ('wagon', 0.715), ('labels', 0.713), ('drones', 0.671), ('wool', 0.662), ('physics', 0.658), ('cylinder', 0.652), ('regularly', 0.651), ('rover', 0.643), ('orthodox', 0.636), ('bulgaria', 0.63), ('nevertheless', 0.63), ('ethical', 0.624), ('iceland', 0.622), ('fridge', 0.615), ('nickname', 0.612), ('cycling', 0.609), ('laptop', 0.602), ('lego', 0.598), ('textbook', 0.598), ('sack', 0.589), ('doll', 0.587), ('toyota', 0.587), ('autonomous', 0.587), ('wheelchair', 0.585), ('gloves', 0.584), ('goat', 0.582), ('sonic', 0.574), ('napoleon', 0.574)]
puppy BOTTOM [('flavor', -1.209), ('concerning', -0.984), ('helping', -0.819), ('celebrated', -0.792), ('traveling', -0.778), ('establish', -0.765), ('inspiring', -0.754), ('consisting', -0.744), ('hilarious', -0.725), ('happiness', -0.701), ('attempting', -0.696), ('lived', -0.683), ('receives', -0.676), ('afraid', -0.675), ('beach', -0.674)]
dog TOP [('elephant', 0.658), ('linux', 0.634), ('cloth', 0.629), ('puppet', 0.61), ('ooh', 0.599), ('sheep', 0.593), ('engineer', 0.587), ('goat', 0.577), ('nba', 0.567), ('empty', 0.559), ('deep', 0.554), ('orthodox', 0.545), ('fucked', 0.541), ('consist', 0.535), ('obama', 0.516), ('wool', 0.51), ('battalion', 0.508), ('box', 0.504), ('georgia', 0.494), ('corps', 0.492), ('diploma', 0.488), ('medication', 0.476), ('obscure', 0.47), ('chess', 0.468), ('elephants', 0.466), ('ducks', 0.465), ('uranium', 0.463), ('viable', 0.462), ('eight', 0.461), ('blues', 0.459), ('sack', 0.459), ('cab', 0.455), ('medium', 0.451), ('dick', 0.45), ('puppy', 0.449)]
dog BOTTOM [('pulled', -0.868), ('responded', -0.829), ('listings', -0.82), ('seemed', -0.787), ('destinations', -0.782), ('thousands', -0.773), ('festivals', -0.745), ('lifestyle', -0.734), ('importantly', -0.734), ('retirement', -0.73), ('flavor', -0.73), ('consideration', -0.719), ('travelers', -0.699), ('screening', -0.682), ('consumer', -0.677)]

 OV centered subject: True
puppy TOP [('iphone', 0.849), ('outlook', 0.786), ('usb', 0.772), ('electronic', 0.758), ('gps', 0.75), ('sony', 0.695), ('microsoft', 0.684), ('bluetooth', 0.678), ('luggage', 0.657), ('seat', 0.641), ('alarm', 0.638), ('suspicious', 0.638), ('dvd', 0.611), ('toyota', 0.605), ('six', 0.601), ('omega', 0.591), ('uniform', 0.587), ('principle', 0.582), ('bmw', 0.581), ('catalog', 0.581), ('wagon', 0.578), ('sonic', 0.575), ('fridge', 0.574), ('stereo', 0.564), ('xbox', 0.562), ('android', 0.56), ('universal', 0.553), ('computers', 0.553), ('saudi', 0.552), ('rover', 0.546), ('pointing', 0.546), ('instructions', 0.539), ('lego', 0.539), ('defenders', 0.537), ('encouragement', 0.533)]
puppy BOTTOM [('consist', -1.505), ('flavor', -1.438), ('consisting', -1.417), ('attempting', -1.315), ('concerning', -1.302), ('decrease', -1.164), ('straightforward', -1.15), ('utilized', -0.997), ('likewise', -0.997), ('delighted', -0.965), ('discovered', -0.935), ('fried', -0.904), ('aging', -0.901), ('publish', -0.898), ('assists', -0.891)]
dog TOP [('comp', 0.691), ('electronic', 0.641), ('gps', 0.607), ('computing', 0.606), ('iphone', 0.597), ('puppet', 0.59), ('usb', 0.587), ('linux', 0.577), ('stereo', 0.566), ('intelligent', 0.566), ('units', 0.559), ('bluetooth', 0.558), ('nba', 0.557), ('counting', 0.532), ('pure', 0.525), ('outlook', 0.524), ('gen', 0.517), ('servant', 0.516), ('sonic', 0.515), ('computers', 0.513), ('dvd', 0.511), ('xbox', 0.51), ('dollar', 0.509), ('com', 0.507), ('safe', 0.505), ('uniform', 0.504), ('boobs', 0.504), ('beg', 0.502), ('microsoft', 0.497), ('cylinder', 0.496), ('compact', 0.494), ('atoms', 0.492), ('sodium', 0.491), ('optimal', 0.481), ('twin', 0.48)]
dog BOTTOM [('responded', -1.154), ('investigate', -1.059), ('attempting', -1.038), ('pulled', -0.975), ('passionate', -0.911), ('destinations', -0.885), ('discovered', -0.87), ('flavor', -0.843), ('straightforward', -0.83), ('advancement', -0.827), ('circumstances', -0.823), ('anticipated', -0.744), ('invasion', -0.744), ('seemed', -0.736), ('incidents', -0.734)]

 K centered subject: True
puppy TOP [('suburb', 1.326), ('dinosaur', 0.916), ('bear', 0.915), ('spit', 0.843), ('playoff', 0.835), ('cottage', 0.832), ('steam', 0.829), ('ocean', 0.817), ('terrace', 0.766), ('stretch', 0.743), ('urge', 0.741), ('cluster', 0.74), ('suffering', 0.739), ('roof', 0.733), ('soap', 0.733), ('messenger', 0.732), ('oxygen', 0.731), ('silence', 0.725), ('owned', 0.718), ('spoke', 0.716), ('succeed', 0.715), ('continent', 0.713), ('sustain', 0.712), ('servers', 0.712), ('cylinder', 0.71), ('cardiac', 0.704), ('dock', 0.702), ('shaft', 0.7), ('steak', 0.7), ('relieve', 0.699), ('trunk', 0.697), ('frost', 0.696), ('pipeline', 0.696), ('israeli', 0.686), ('sperm', 0.684)]
puppy BOTTOM [('flavor', -1.235), ('likewise', -1.171), ('attempting', -1.064), ('straightforward', -1.029), ('consisting', -1.005), ('advancement', -0.968), ('certainly', -0.961), ('evaluated', -0.945), ('colors', -0.931), ('discover', -0.929), ('relatives', -0.918), ('discovered', -0.874), ('depicted', -0.857), ('evaluate', -0.825), ('excluding', -0.808)]
dog TOP [('suburb', 0.806), ('southeast', 0.705), ('succeed', 0.687), ('norfolk', 0.603), ('bear', 0.594), ('stake', 0.588), ('dock', 0.586), ('shaft', 0.578), ('nascar', 0.573), ('northern', 0.568), ('cottage', 0.564), ('southampton', 0.564), ('conviction', 0.552), ('sherman', 0.546), ('priest', 0.546), ('intended', 0.545), ('shrimp', 0.542), ('viable', 0.538), ('lancaster', 0.537), ('nitrogen', 0.53), ('railway', 0.525), ('sunrise', 0.525), ('edinburgh', 0.521), ('exception', 0.518), ('probability', 0.516), ('grain', 0.514), ('offshore', 0.514), ('pipeline', 0.513), ('southwest', 0.513), ('agree', 0.513), ('minus', 0.512), ('importantly', 0.512), ('reaching', 0.511), ('harm', 0.511), ('sustain', 0.509)]
dog BOTTOM [('gallery', -0.938), ('variety', -0.756), ('relatives', -0.753), ('variations', -0.731), ('straightforward', -0.715), ('relationships', -0.691), ('discover', -0.649), ('remix', -0.645), ('evaluated', -0.634), ('colorful', -0.608), ('specifications', -0.584), ('directory', -0.57), ('paintings', -0.563), ('activate', -0.56), ('collaborative', -0.557)]

```
````

## Astra, reply 4

```python
import numpy as np, torch
torch.set_num_threads(8)
words=np.asarray(W["words/words"])
H=torch.from_numpy(np.load("/work/scratch/h.npy")); HC=H-H.mean(0)
E={p:np.load("/work/scratch/"+p+"_energy.npy") for p in ["to_k","to_v"]}
print("Per-block centered delta energy: top words; puppy energy; median word energy")
for i in range(30):
    print("BLOCK",i,end=" ")
    for p in E:
        e=E[p][i]
        print(p,[(str(words[j]),round(float(e[j]),4)) for j in np.argsort(-e)[:5]],
              "med",round(float(np.median(e)),5),end="; ")
    print()
props="puppy dog dogs cat kitten animal pets furry fur fluffy wool soft silky hairy shaggy curly curls smooth rough scruffy coat hair brown golden gold yellow cream white black gray grey red orange blue green pink purple tan beige chocolate dark light spotted spots striped stripes patch patches spotted small tiny little large big huge round ears floppy pointed long short nose eyes tail paws cute adorable young old happy playful".split()
print("\nProperty energies summed, rank (1 = largest):")
for word in props:
    ix=np.where(words==word)[0]
    if len(ix):
        j=ix[0]
        print(word,*[(p,round(float(E[p][:,j].sum()),4),int(1+(E[p].sum(0)>E[p][:,j].sum()).sum())) for p in E])
print("\nSingular values of delta, by layer, attn2 V:")
for i in range(30):
    p=f"lora/transformer.blocks.{i}.attn2.to_v."
    a=torch.from_numpy(W[p+"lora_A.weight"]);b=torch.from_numpy(W[p+"lora_B.weight"])
    qa,ra=torch.linalg.qr(a.T);qb,rb=torch.linalg.qr(b)
    sv=torch.linalg.svdvals(rb@ra.T).numpy()
    print(i,np.round(sv[:6],4),"top energy fraction",round(float(sv[0]**2/(sv**2).sum()),3))
```

## Sandbox output (sent as message 5)

````text
OUTPUT of run 4 of at most 20:
```
Per-block centered delta energy: top words; puppy energy; median word energy
BLOCK 0 to_k [('progress', 0.0162), ('applies', 0.0111), ('whereas', 0.0099), ('parallel', 0.0098), ('whiskey', 0.0091)] med 0.00043; to_v [('listings', 0.0329), ('bankruptcy', 0.03), ('acts', 0.0252), ('flavor', 0.024), ('searching', 0.0233)] med 0.00073; 
BLOCK 1 to_k [('puppy', 0.0275), ('puppet', 0.0208), ('dogs', 0.0178), ('kill', 0.0158), ('pill', 0.0148)] med 0.00064; to_v [('flavor', 0.1021), ('consisting', 0.0684), ('likewise', 0.0604), ('concerning', 0.0582), ('utilized', 0.0554)] med 0.00106; 
BLOCK 2 to_k [('puppy', 0.0744), ('puppet', 0.0616), ('dogs', 0.0575), ('workout', 0.0241), ('pig', 0.0239)] med 0.00061; to_v [('puppy', 0.0974), ('puppet', 0.0764), ('dogs', 0.0539), ('flavor', 0.0277), ('cock', 0.0263)] med 0.00078; 
BLOCK 3 to_k [('puppy', 0.0291), ('puppet', 0.0207), ('cock', 0.0168), ('dogs', 0.0159), ('pussy', 0.0139)] med 0.00062; to_v [('puppy', 0.0505), ('inspire', 0.046), ('dogs', 0.0411), ('liam', 0.0404), ('puppet', 0.0402)] med 0.00105; 
BLOCK 4 to_k [('puppy', 0.085), ('puppet', 0.0605), ('dogs', 0.0402), ('pig', 0.022), ('dog', 0.0217)] med 0.00049; to_v [('puppy', 0.1354), ('puppet', 0.091), ('dogs', 0.0724), ('cock', 0.0532), ('sounds', 0.0459)] med 0.00118; 
BLOCK 5 to_k [('puppy', 0.0386), ('dogs', 0.0378), ('kill', 0.0364), ('pill', 0.0311), ('cock', 0.0299)] med 0.00071; to_v [('locations', 0.1354), ('punched', 0.1236), ('quinn', 0.1019), ('puppy', 0.0994), ('liam', 0.0919)] med 0.00274; 
BLOCK 6 to_k [('puppy', 0.2053), ('puppet', 0.1608), ('dogs', 0.1115), ('bull', 0.0709), ('dog', 0.0672)] med 0.0009; to_v [('puppy', 0.1155), ('puppet', 0.0867), ('dogs', 0.0824), ('cock', 0.0621), ('bull', 0.0422)] med 0.00087; 
BLOCK 7 to_k [('puppy', 0.0056), ('inspire', 0.0053), ('bunch', 0.0042), ('dogs', 0.004), ('breath', 0.0039)] med 0.0003; to_v [('puppy', 0.3092), ('dogs', 0.226), ('puppet', 0.2122), ('cock', 0.1303), ('pig', 0.1062)] med 0.00248; 
BLOCK 8 to_k [('puppy', 0.1406), ('dogs', 0.0928), ('puppet', 0.0823), ('dog', 0.0496), ('cock', 0.0452)] med 0.00055; to_v [('puppy', 0.7818), ('puppet', 0.5571), ('dogs', 0.3868), ('bull', 0.1981), ('cock', 0.1898)] med 0.00285; 
BLOCK 9 to_k [('puppy', 0.0425), ('dogs', 0.0338), ('puppet', 0.0326), ('pig', 0.0254), ('cock', 0.0234)] med 0.00063; to_v [('puppy', 0.0972), ('dogs', 0.0723), ('puppet', 0.065), ('locations', 0.0547), ('quinn', 0.0533)] med 0.00163; 
BLOCK 10 to_k [('puppy', 0.2929), ('puppet', 0.2394), ('dogs', 0.1245), ('cock', 0.1137), ('bull', 0.0954)] med 0.00133; to_v [('puppy', 1.6019), ('puppet', 1.1248), ('dogs', 0.8521), ('pig', 0.4135), ('bull', 0.3918)] med 0.0057; 
BLOCK 11 to_k [('puppy', 0.2429), ('puppet', 0.1731), ('dogs', 0.1504), ('pig', 0.0903), ('bull', 0.0896)] med 0.00137; to_v [('puppy', 1.8299), ('puppet', 1.311), ('dogs', 1.0788), ('cock', 0.5656), ('bull', 0.5424)] med 0.0064; 
BLOCK 12 to_k [('puppy', 0.1154), ('puppet', 0.0843), ('cock', 0.0805), ('dogs', 0.0689), ('pill', 0.0652)] med 0.00095; to_v [('puppy', 0.103), ('quinn', 0.0745), ('locations', 0.0722), ('puppet', 0.0586), ('dogs', 0.0532)] med 0.00205; 
BLOCK 13 to_k [('puppy', 0.3604), ('puppet', 0.2674), ('dogs', 0.1865), ('dog', 0.1034), ('pig', 0.1029)] med 0.00171; to_v [('puppy', 0.7725), ('puppet', 0.5661), ('dogs', 0.4282), ('cock', 0.2427), ('bully', 0.1902)] med 0.00411; 
BLOCK 14 to_k [('puppy', 0.3167), ('puppet', 0.2452), ('dogs', 0.2043), ('cock', 0.1198), ('pill', 0.1053)] med 0.00217; to_v [('puppy', 2.1852), ('puppet', 1.5617), ('dogs', 1.2559), ('bull', 0.6545), ('cock', 0.6075)] med 0.00979; 
BLOCK 15 to_k [('puppy', 0.0266), ('colors', 0.0225), ('dogs', 0.0217), ('importantly', 0.0214), ('individually', 0.0202)] med 0.00091; to_v [('puppy', 0.6847), ('puppet', 0.5395), ('discovered', 0.2996), ('dogs', 0.2924), ('flavor', 0.282)] med 0.00405; 
BLOCK 16 to_k [('puppy', 0.1534), ('puppet', 0.1084), ('dogs', 0.0892), ('pig', 0.0402), ('bully', 0.0349)] med 0.00174; to_v [('locations', 0.0945), ('discovered', 0.0857), ('inspire', 0.0791), ('quinn', 0.0754), ('puppy', 0.0623)] med 0.00243; 
BLOCK 17 to_k [('puppy', 0.08), ('puppet', 0.0581), ('dogs', 0.0477), ('progress', 0.0257), ('applies', 0.0242)] med 0.00096; to_v [('flavor', 0.066), ('consisting', 0.0655), ('likewise', 0.0585), ('discovered', 0.0559), ('decrease', 0.0547)] med 0.0012; 
BLOCK 18 to_k [('puppy', 0.0154), ('cock', 0.0145), ('dogs', 0.013), ('decrease', 0.0118), ('kill', 0.0111)] med 0.00055; to_v [('discovered', 0.098), ('locations', 0.0958), ('inspire', 0.0943), ('batteries', 0.0826), ('consist', 0.0754)] med 0.00273; 
BLOCK 19 to_k [('listings', 0.0063), ('advancement', 0.0055), ('reserve', 0.0054), ('operated', 0.005), ('chest', 0.005)] med 0.00028; to_v [('endless', 0.0283), ('regulate', 0.0223), ('inspire', 0.0205), ('cruise', 0.0198), ('jurisdiction', 0.0195)] med 0.00082; 
BLOCK 20 to_k [('flavor', 0.0344), ('concerning', 0.0333), ('precisely', 0.0278), ('dramatic', 0.0278), ('particularly', 0.0267)] med 0.00082; to_v [('flavor', 0.1342), ('discovered', 0.1233), ('consisting', 0.095), ('worried', 0.081), ('republicans', 0.0807)] med 0.00349; 
BLOCK 21 to_k [('puppy', 0.0178), ('plots', 0.0147), ('distinction', 0.0139), ('florida', 0.0129), ('disappointed', 0.0128)] med 0.0008; to_v [('whereas', 0.3519), ('receives', 0.2703), ('manage', 0.2446), ('although', 0.2422), ('acts', 0.235)] med 0.00945; 
BLOCK 22 to_k [('importantly', 0.0446), ('quinn', 0.0357), ('hurt', 0.0325), ('afghan', 0.0271), ('forgot', 0.0261)] med 0.00169; to_v [('inspire', 0.276), ('locations', 0.2546), ('whereas', 0.2366), ('quinn', 0.2066), ('meant', 0.1929)] med 0.00626; 
BLOCK 23 to_k [('puppet', 0.0198), ('puppy', 0.0194), ('florida', 0.0169), ('inspire', 0.0166), ('creates', 0.0115)] med 0.00058; to_v [('meant', 0.0232), ('occasionally', 0.0155), ('certification', 0.0155), ('entrepreneurs', 0.0152), ('resulting', 0.0133)] med 0.00048; 
BLOCK 24 to_k [('discovered', 0.0083), ('dick', 0.0078), ('directory', 0.0073), ('intervention', 0.0058), ('straightforward', 0.0054)] med 0.00028; to_v [('inspire', 0.059), ('locations', 0.0288), ('certification', 0.027), ('batteries', 0.0251), ('worried', 0.0249)] med 0.00109; 
BLOCK 25 to_k [('concerning', 0.0512), ('establish', 0.0407), ('colors', 0.0384), ('distinct', 0.0381), ('amounts', 0.0379)] med 0.0007; to_v [('discovered', 0.0607), ('inspire', 0.055), ('flavor', 0.0449), ('worried', 0.0431), ('council', 0.0294)] med 0.00098; 
BLOCK 26 to_k [('except', 0.0163), ('batteries', 0.0148), ('supermarket', 0.0126), ('storage', 0.0124), ('graduation', 0.0124)] med 0.00081; to_v [('inspire', 1.2281), ('flavor', 1.0325), ('regulate', 0.7656), ('worried', 0.7456), ('locations', 0.7004)] med 0.01415; 
BLOCK 27 to_k [('receives', 0.083), ('although', 0.0791), ('whereas', 0.0718), ('even', 0.0672), ('while', 0.0614)] med 0.00177; to_v [('progress', 0.1683), ('whereas', 0.1624), ('manage', 0.1386), ('none', 0.1368), ('acts', 0.1297)] med 0.00439; 
BLOCK 28 to_k [('quinn', 0.0385), ('punched', 0.0376), ('locations', 0.0351), ('sympathetic', 0.0341), ('lived', 0.0337)] med 0.00187; to_v [('inspire', 0.9244), ('flavor', 0.7745), ('discovered', 0.7031), ('regulate', 0.6751), ('consisting', 0.6624)] med 0.01755; 
BLOCK 29 to_k [('flavor', 0.0485), ('reaching', 0.0276), ('alive', 0.0252), ('viable', 0.025), ('insufficient', 0.0241)] med 0.00061; to_v [('whereas', 0.4617), ('progress', 0.4502), ('receives', 0.2714), ('meant', 0.2595), ('assess', 0.2558)] med 0.00688; 

Property energies summed, rank (1 = largest):
puppy ('to_k', 2.3263, 1) ('to_v', 9.6761, 1)
dog ('to_k', 0.6272, 8) ('to_v', 1.8061, 39)
dogs ('to_k', 1.3607, 4) ('to_v', 5.1456, 3)
cat ('to_k', 0.0945, 930) ('to_v', 0.2766, 3090)
animal ('to_k', 0.1705, 166) ('to_v', 0.3993, 1828)
pets ('to_k', 0.275, 38) ('to_v', 0.8188, 387)
fur ('to_k', 0.0457, 4305) ('to_v', 0.0972, 7240)
wool ('to_k', 0.0306, 6981) ('to_v', 0.0446, 9323)
soft ('to_k', 0.0192, 9138) ('to_v', 0.0384, 9560)
hairy ('to_k', 0.0136, 9830) ('to_v', 0.0738, 8111)
smooth ('to_k', 0.0436, 4597) ('to_v', 0.1523, 5521)
rough ('to_k', 0.0668, 2139) ('to_v', 0.3737, 2047)
coat ('to_k', 0.0675, 2082) ('to_v', 0.1523, 5519)
hair ('to_k', 0.0388, 5400) ('to_v', 0.0787, 7934)
brown ('to_k', 0.1188, 477) ('to_v', 0.3718, 2066)
golden ('to_k', 0.0315, 6784) ('to_v', 0.1686, 5076)
gold ('to_k', 0.0426, 4755) ('to_v', 0.252, 3466)
yellow ('to_k', 0.0404, 5131) ('to_v', 0.2885, 2917)
cream ('to_k', 0.0633, 2362) ('to_v', 0.3661, 2130)
white ('to_k', 0.0274, 7612) ('to_v', 0.2965, 2814)
black ('to_k', 0.0255, 8030) ('to_v', 0.1434, 5748)
gray ('to_k', 0.0384, 5457) ('to_v', 0.276, 3095)
grey ('to_k', 0.0308, 6929) ('to_v', 0.1437, 5741)
red ('to_k', 0.0256, 7993) ('to_v', 0.0693, 8300)
orange ('to_k', 0.0523, 3467) ('to_v', 0.4576, 1450)
blue ('to_k', 0.0218, 8688) ('to_v', 0.2224, 3966)
green ('to_k', 0.0231, 8470) ('to_v', 0.2124, 4144)
pink ('to_k', 0.0708, 1880) ('to_v', 0.3974, 1846)
purple ('to_k', 0.0374, 5643) ('to_v', 0.1222, 6372)
tan ('to_k', 0.0146, 9740) ('to_v', 0.0505, 9093)
chocolate ('to_k', 0.0486, 3888) ('to_v', 0.3588, 2190)
dark ('to_k', 0.0179, 9344) ('to_v', 0.0394, 9533)
light ('to_k', 0.0235, 8398) ('to_v', 0.0967, 7266)
spotted ('to_k', 0.0304, 7018) ('to_v', 0.0976, 7233)
spots ('to_k', 0.0466, 4174) ('to_v', 0.1596, 5323)
stripes ('to_k', 0.0203, 8948) ('to_v', 0.0512, 9060)
patch ('to_k', 0.0706, 1896) ('to_v', 0.2425, 3618)
patches ('to_k', 0.0286, 7381) ('to_v', 0.0814, 7822)
spotted ('to_k', 0.0304, 7018) ('to_v', 0.0976, 7233)
small ('to_k', 0.0578, 2871) ('to_v', 0.1281, 6180)
tiny ('to_k', 0.0631, 2379) ('to_v', 0.2384, 3683)
little ('to_k', 0.0231, 8476) ('to_v', 0.067, 8399)
large ('to_k', 0.0514, 3553) ('to_v', 0.1998, 4384)
big ('to_k', 0.0513, 3565) ('to_v', 0.0965, 7276)
huge ('to_k', 0.0122, 9907) ('to_v', 0.1279, 6187)
round ('to_k', 0.0177, 9369) ('to_v', 0.0322, 9743)
ears ('to_k', 0.0397, 5260) ('to_v', 0.0619, 8614)
pointed ('to_k', 0.0512, 3580) ('to_v', 0.2374, 3703)
long ('to_k', 0.0269, 7734) ('to_v', 0.0408, 9491)
short ('to_k', 0.0286, 7375) ('to_v', 0.1394, 5855)
nose ('to_k', 0.0144, 9761) ('to_v', 0.1363, 5934)
eyes ('to_k', 0.053, 3377) ('to_v', 0.2092, 4191)
tail ('to_k', 0.0154, 9657) ('to_v', 0.0669, 8403)
cute ('to_k', 0.2634, 43) ('to_v', 0.9065, 286)
adorable ('to_k', 0.2313, 67) ('to_v', 0.5712, 900)
young ('to_k', 0.0185, 9253) ('to_v', 0.1328, 6033)
old ('to_k', 0.0194, 9103) ('to_v', 0.0617, 8617)
happy ('to_k', 0.0601, 2645) ('to_v', 0.3004, 2769)

Singular values of delta, by layer, attn2 V:
0 [0.3993 0.1597 0.0931 0.0543 0.0471 0.0365] top energy fraction 0.778
1 [0.6938 0.2141 0.05   0.0365 0.0249 0.0228] top energy fraction 0.902
2 [0.4374 0.2417 0.0497 0.0373 0.0298 0.0247] top energy fraction 0.744
3 [0.5067 0.1674 0.0799 0.038  0.0331 0.0283] top energy fraction 0.864
4 [0.5411 0.1785 0.0612 0.0469 0.0375 0.0335] top energy fraction 0.871
5 [0.7337 0.1093 0.0553 0.0496 0.0342 0.025 ] top energy fraction 0.962
6 [0.4863 0.1201 0.0756 0.0452 0.0411 0.0319] top energy fraction 0.89
7 [0.7238 0.1078 0.0586 0.0387 0.0337 0.0282] top energy fraction 0.96
8 [0.8465 0.1127 0.0829 0.0584 0.0382 0.038 ] top energy fraction 0.96
9 [0.5418 0.2005 0.1209 0.0969 0.0434 0.0426] top energy fraction 0.801
10 [1.2035 0.1016 0.059  0.0466 0.03   0.0297] top energy fraction 0.986
11 [1.2255 0.1406 0.096  0.0583 0.0377 0.0282] top energy fraction 0.976
12 [0.5522 0.2426 0.1651 0.0469 0.0454 0.0317] top energy fraction 0.761
13 [0.9865 0.1862 0.1082 0.0475 0.0402 0.0325] top energy fraction 0.947
14 [1.2469 0.4421 0.1248 0.0893 0.0568 0.0359] top energy fraction 0.872
15 [1.1493 0.3784 0.0773 0.0624 0.0461 0.0356] top energy fraction 0.892
16 [0.6672 0.2326 0.1407 0.0644 0.0512 0.0469] top energy fraction 0.835
17 [0.4894 0.1718 0.0898 0.0687 0.0584 0.041 ] top energy fraction 0.823
18 [0.79   0.0987 0.0958 0.0366 0.0299 0.0291] top energy fraction 0.962
19 [0.4124 0.0674 0.0521 0.0382 0.0298 0.0268] top energy fraction 0.93
20 [0.8888 0.1471 0.0808 0.074  0.0403 0.0334] top energy fraction 0.952
21 [0.9658 0.1694 0.0953 0.0538 0.0486 0.0455] top energy fraction 0.95
22 [0.9702 0.2516 0.0897 0.0592 0.0421 0.0369] top energy fraction 0.921
23 [0.3327 0.1501 0.0832 0.0585 0.0392 0.0365] top energy fraction 0.735
24 [0.4301 0.1423 0.1225 0.0894 0.0444 0.0327] top energy fraction 0.785
25 [0.6749 0.1815 0.0635 0.0445 0.0336 0.0292] top energy fraction 0.912
26 [1.9257 0.0707 0.0608 0.0387 0.0335 0.0254] top energy fraction 0.996
27 [0.751  0.5567 0.0834 0.0464 0.0445 0.0369] top energy fraction 0.634
28 [1.8329 0.154  0.1087 0.0487 0.0417 0.0397] top energy fraction 0.987
29 [0.9796 0.1848 0.1121 0.066  0.0528 0.0463] top energy fraction 0.939

```
````

## Astra, reply 5

```python
import numpy as np, torch
torch.set_num_threads(8)
T=torch.from_numpy
H=T(np.load("/work/scratch/h.npy")); HC=H-H.mean(0)
words=np.asarray(W["words/words"]); ix=np.where(words=="puppy")[0][0]
def getd(i,p):
    pre=f"lora/transformer.blocks.{i}.attn2.{p}."
    if pre+"lora_A.weight" not in W:pre=pre.replace("to_out.0.","to_out.")
    return T(W[pre+"lora_B.weight"])@T(W[pre+"lora_A.weight"])
saved={}
with torch.no_grad():
  for mode in ["K","V","OV"]:
    gs=[];rs=[];cs=[]
    for i in range(30):
      pre=f"base/blocks.{i}.attn2."
      pr="to_k" if mode=="K" else "to_v"
      m=T(W[pre+pr+".weight"]); dm=getd(i,pr)
      if mode=="OV":
        o=T(W[pre+"to_out.0.weight"]);do=getd(i,"to_out.0")
        dm=o@dm+do@(m+dm)
        m=o@m
      d=dm@HC[ix]
      gs.append(m.T@m)
      rs.append(m.T@d)
      cs.append(d)
    for name,sel in [("all",range(30)),("early",range(2,18)),("peak",[6,8,10,11,13,14])]:
      g=sum(gs[i] for i in sel)
      r=sum(rs[i] for i in sel)
      eig,u=torch.linalg.eigh(g)
      for lam in [.001,.01,.1,1]:
        dz=u@((u.T@r)/(eig+lam*eig.mean()))
        sc=(HC@dz)/(HC.norm(dim=1)*dz.norm())
        key=f"{mode}_{name}_{lam}"
        saved[key]=sc.numpy()
        if lam in [.01,.1]:
          print(key,"TOP",[(str(words[j]),round(float(sc[j]),4)) for j in torch.argsort(sc,descending=True)[:25]])
          print("BOTTOM",[(str(words[j]),round(float(sc[j]),4)) for j in torch.argsort(sc)[:8]])
np.savez("/work/scratch/inverse_scores.npz",**saved)
```

## Sandbox output (sent as message 6)

````text
OUTPUT of run 5 of at most 20:
```
K_all_0.01 TOP [('oxygen', 0.0875), ('nascar', 0.085), ('singapore', 0.0843), ('shipping', 0.0776), ('deficit', 0.077), ('australian', 0.0745), ('overseas', 0.0728), ('spit', 0.0725), ('initial', 0.0702), ('bulgaria', 0.0697), ('sherman', 0.0693), ('concentration', 0.0685), ('oct', 0.0679), ('sunrise', 0.0677), ('minimize', 0.0671), ('exception', 0.0667), ('singh', 0.0664), ('dose', 0.0663), ('honour', 0.0663), ('ensure', 0.066), ('australia', 0.0656), ('amsterdam', 0.0656), ('hopeful', 0.0655), ('israel', 0.0652), ('princeton', 0.0652)]
BOTTOM [('laundry', -0.111), ('puppy', -0.0868), ('movement', -0.0846), ('all', -0.0787), ('mood', -0.078), ('photographs', -0.0762), ('straightforward', -0.0758), ('children', -0.0757)]
K_all_0.1 TOP [('oxygen', 0.0905), ('nascar', 0.0872), ('singapore', 0.0866), ('shipping', 0.0797), ('deficit', 0.0791), ('australian', 0.0769), ('spit', 0.0766), ('overseas', 0.076), ('sherman', 0.0721), ('bulgaria', 0.0707), ('initial', 0.0704), ('concentration', 0.07), ('sunrise', 0.0698), ('oct', 0.0693), ('minimize', 0.0692), ('exception', 0.0689), ('honour', 0.0686), ('israel', 0.0683), ('princeton', 0.0681), ('amsterdam', 0.0679), ('dose', 0.0678), ('ensure', 0.0677), ('australia', 0.0676), ('signing', 0.0674), ('hopeful', 0.0672)]
BOTTOM [('laundry', -0.1132), ('puppy', -0.0904), ('movement', -0.0877), ('all', -0.081), ('mood', -0.0798), ('children', -0.0786), ('straightforward', -0.0782), ('photographs', -0.0777)]
K_early_0.01 TOP [('nascar', 0.0787), ('amsterdam', 0.0718), ('oxygen', 0.0705), ('singapore', 0.0701), ('singh', 0.0652), ('initial', 0.0641), ('honour', 0.0636), ('deficit', 0.0628), ('shipping', 0.0618), ('bulgaria', 0.0612), ('oct', 0.0607), ('spit', 0.0601), ('sherman', 0.06), ('harmful', 0.06), ('dose', 0.0593), ('sunlight', 0.0587), ('hopeful', 0.0582), ('putin', 0.0582), ('philippine', 0.0582), ('suspicious', 0.0582), ('princeton', 0.0581), ('gibson', 0.0579), ('harm', 0.0578), ('miami', 0.0577), ('surrey', 0.057)]
BOTTOM [('laundry', -0.0953), ('puppy', -0.082), ('puppet', -0.0779), ('mood', -0.0734), ('straightforward', -0.0724), ('movement', -0.0697), ('patch', -0.0678), ('whenever', -0.0668)]
K_early_0.1 TOP [('nascar', 0.0812), ('amsterdam', 0.0756), ('oxygen', 0.0752), ('singapore', 0.0743), ('honour', 0.0669), ('deficit', 0.0667), ('initial', 0.0659), ('singh', 0.0658), ('shipping', 0.0656), ('spit', 0.0655), ('bulgaria', 0.0641), ('harmful', 0.0637), ('sherman', 0.0633), ('harm', 0.0631), ('oct', 0.0628), ('princeton', 0.062), ('philippine', 0.0616), ('dose', 0.0615), ('hopeful', 0.061), ('sunlight', 0.0608), ('egypt', 0.0604), ('surrey', 0.06), ('miami', 0.0599), ('sept', 0.0599), ('rome', 0.0597)]
BOTTOM [('laundry', -0.0994), ('puppy', -0.0879), ('puppet', -0.0826), ('mood', -0.0767), ('straightforward', -0.0754), ('movement', -0.0742), ('patch', -0.071), ('whenever', -0.07)]
K_peak_0.01 TOP [('oxygen', 0.0802), ('detail', 0.0745), ('declining', 0.072), ('millions', 0.0679), ('goalkeeper', 0.0679), ('responding', 0.0676), ('overseas', 0.0666), ('thou', 0.0662), ('euros', 0.0659), ('globe', 0.0651), ('december', 0.0642), ('rhode', 0.0639), ('hopeful', 0.0635), ('deficit', 0.0631), ('initial', 0.0629), ('margin', 0.0618), ('honour', 0.0614), ('minus', 0.0605), ('singapore', 0.0602), ('desires', 0.06), ('gene', 0.06), ('amsterdam', 0.06), ('kenneth', 0.06), ('prosperity', 0.0596), ('singh', 0.0587)]
BOTTOM [('puppy', -0.1223), ('puppet', -0.1143), ('fucking', -0.0821), ('laundry', -0.0819), ('children', -0.0745), ('converted', -0.0735), ('kids', -0.073), ('fuck', -0.073)]
K_peak_0.1 TOP [('oxygen', 0.0858), ('detail', 0.0783), ('overseas', 0.0741), ('millions', 0.0734), ('euros', 0.0733), ('declining', 0.0729), ('goalkeeper', 0.0727), ('thou', 0.0704), ('globe', 0.0702), ('deficit', 0.0701), ('responding', 0.0693), ('singapore', 0.0677), ('december', 0.0668), ('initial', 0.0667), ('rhode', 0.0661), ('hopeful', 0.066), ('margin', 0.0657), ('amsterdam', 0.0654), ('honour', 0.0652), ('petroleum', 0.065), ('minus', 0.0645), ('gene', 0.0629), ('depth', 0.0629), ('kenneth', 0.0623), ('false', 0.0619)]
BOTTOM [('puppy', -0.1333), ('puppet', -0.1229), ('laundry', -0.0865), ('fucking', -0.0843), ('children', -0.0827), ('kids', -0.0799), ('converted', -0.0784), ('cute', -0.0779)]
V_all_0.01 TOP [('goat', 0.1372), ('gdp', 0.0993), ('gop', 0.0974), ('ooh', 0.0901), ('physics', 0.0896), ('psychic', 0.0875), ('clay', 0.0827), ('oak', 0.0827), ('sophie', 0.0825), ('boyd', 0.081), ('fox', 0.0803), ('greek', 0.079), ('oath', 0.0773), ('cuz', 0.0767), ('boobs', 0.0766), ('symbolic', 0.0763), ('mike', 0.076), ('george', 0.0758), ('boo', 0.0752), ('saudi', 0.075), ('flows', 0.0749), ('doom', 0.0746), ('jeff', 0.074), ('linux', 0.0738), ('georgia', 0.0737)]
BOTTOM [('festival', -0.0911), ('expanded', -0.0888), ('smell', -0.0844), ('ending', -0.0826), ('skin', -0.0811), ('submission', -0.0801), ('territorial', -0.0777), ('expansion', -0.0769)]
V_all_0.1 TOP [('goat', 0.1414), ('gdp', 0.1025), ('gop', 0.1001), ('ooh', 0.0931), ('physics', 0.0921), ('psychic', 0.0887), ('sophie', 0.0849), ('clay', 0.0845), ('oak', 0.0843), ('boyd', 0.0832), ('fox', 0.0821), ('greek', 0.0811), ('boobs', 0.0798), ('oath', 0.0796), ('cuz', 0.0788), ('george', 0.0775), ('doom', 0.0775), ('mike', 0.0773), ('boo', 0.0772), ('symbolic', 0.0772), ('saudi', 0.0769), ('flows', 0.0767), ('linux', 0.0767), ('georgia', 0.0761), ('jeff', 0.0761)]
BOTTOM [('festival', -0.093), ('expanded', -0.0909), ('smell', -0.0863), ('ending', -0.0843), ('skin', -0.0821), ('submission', -0.0809), ('territorial', -0.0802), ('festivals', -0.0788)]
V_early_0.01 TOP [('goat', 0.1118), ('gdp', 0.086), ('gop', 0.077), ('clay', 0.0769), ('oak', 0.0747), ('ooh', 0.0739), ('boyd', 0.0714), ('fox', 0.0698), ('greek', 0.0697), ('outta', 0.0695), ('linux', 0.0689), ('physics', 0.068), ('jeff', 0.0674), ('saudi', 0.0674), ('oath', 0.0656), ('wallace', 0.0653), ('dough', 0.0652), ('tomatoes', 0.0651), ('jesus', 0.0647), ('georgia', 0.0641), ('joyce', 0.064), ('guild', 0.064), ('leap', 0.0638), ('moses', 0.0635), ('guarantees', 0.0631)]
BOTTOM [('festival', -0.0828), ('smell', -0.072), ('territorial', -0.0711), ('contested', -0.0695), ('inadequate', -0.0688), ('submission', -0.0686), ('festivals', -0.0683), ('paste', -0.0668)]
V_early_0.1 TOP [('goat', 0.1184), ('gdp', 0.0905), ('gop', 0.0815), ('clay', 0.0803), ('ooh', 0.0783), ('oak', 0.0774), ('boyd', 0.0742), ('greek', 0.0733), ('linux', 0.0731), ('fox', 0.0731), ('outta', 0.0722), ('physics', 0.0718), ('jeff', 0.0702), ('saudi', 0.0701), ('oath', 0.0695), ('georgia', 0.0682), ('joyce', 0.068), ('tomatoes', 0.0676), ('jesus', 0.0673), ('dough', 0.0672), ('boobs', 0.0671), ('wallace', 0.0671), ('moses', 0.0669), ('leap', 0.0668), ('sophie', 0.0667)]
BOTTOM [('festival', -0.086), ('smell', -0.0752), ('territorial', -0.0751), ('contested', -0.073), ('festivals', -0.071), ('submission', -0.0706), ('inadequate', -0.0699), ('ending', -0.0693)]
V_peak_0.01 TOP [('goat', 0.0963), ('outta', 0.0766), ('joyce', 0.0716), ('gop', 0.071), ('boyd', 0.0647), ('cuz', 0.0647), ('doom', 0.0643), ('gdp', 0.0641), ('guild', 0.0639), ('believed', 0.0638), ('obliged', 0.0637), ('ooh', 0.0625), ('greek', 0.062), ('adams', 0.0617), ('oliver', 0.0608), ('namely', 0.0607), ('gospel', 0.0607), ('goodness', 0.0606), ('moses', 0.0591), ('mitch', 0.059), ('hence', 0.059), ('kenneth', 0.059), ('oldest', 0.0587), ('organs', 0.0578), ('monday', 0.0578)]
BOTTOM [('flexible', -0.0754), ('inadequate', -0.0743), ('submission', -0.0701), ('inviting', -0.0693), ('festival', -0.0674), ('proposed', -0.062), ('festivals', -0.0619), ('contested', -0.0602)]
V_peak_0.1 TOP [('goat', 0.1058), ('outta', 0.0798), ('gop', 0.0774), ('joyce', 0.0761), ('doom', 0.0701), ('ooh', 0.0698), ('cuz', 0.0681), ('gdp', 0.0677), ('boyd', 0.0668), ('believed', 0.0666), ('gospel', 0.0664), ('greek', 0.0663), ('obliged', 0.0653), ('oliver', 0.0649), ('guild', 0.0648), ('adams', 0.0646), ('kenneth', 0.0631), ('moses', 0.0626), ('goodness', 0.0621), ('hence', 0.0621), ('bruce', 0.0617), ('mitch', 0.0609), ('command', 0.0608), ('oldest', 0.0607), ('namely', 0.0606)]
BOTTOM [('inadequate', -0.0789), ('flexible', -0.0775), ('festival', -0.0727), ('submission', -0.0726), ('inviting', -0.0724), ('proposed', -0.0662), ('festivals', -0.0659), ('contested', -0.0638)]
OV_all_0.01 TOP [('ooh', 0.092), ('gdp', 0.0903), ('goat', 0.0888), ('electronic', 0.0851), ('mlb', 0.0805), ('nobody', 0.0784), ('rome', 0.0744), ('cubs', 0.0738), ('linux', 0.0729), ('orthodox', 0.0728), ('gop', 0.0725), ('microsoft', 0.0722), ('george', 0.0714), ('saudi', 0.0705), ('alarm', 0.0702), ('cube', 0.0695), ('tribe', 0.0687), ('guarantees', 0.0687), ('noah', 0.0686), ('mirrors', 0.0679), ('gram', 0.0678), ('optical', 0.0675), ('symbolic', 0.0675), ('eighth', 0.0669), ('handbook', 0.0666)]
BOTTOM [('expanded', -0.0871), ('laid', -0.0854), ('festival', -0.0844), ('nest', -0.0825), ('pulled', -0.08), ('participated', -0.0757), ('peaceful', -0.0741), ('extensive', -0.0729)]
OV_all_0.1 TOP [('ooh', 0.0955), ('gdp', 0.0944), ('goat', 0.0922), ('electronic', 0.0903), ('mlb', 0.0849), ('nobody', 0.0805), ('cubs', 0.0785), ('linux', 0.0782), ('rome', 0.0777), ('microsoft', 0.0772), ('orthodox', 0.0768), ('alarm', 0.076), ('george', 0.0749), ('gop', 0.0742), ('cube', 0.074), ('saudi', 0.0739), ('gram', 0.0731), ('noah', 0.0726), ('optical', 0.072), ('symbolic', 0.0719), ('tribe', 0.0717), ('guarantees', 0.0714), ('mirrors', 0.071), ('handbook', 0.0701), ('eighth', 0.0694)]
BOTTOM [('expanded', -0.0927), ('laid', -0.0897), ('festival', -0.0887), ('nest', -0.0867), ('pulled', -0.0847), ('peaceful', -0.0794), ('participated', -0.0788), ('extensive', -0.0774)]
OV_early_0.01 TOP [('gdp', 0.0789), ('electronic', 0.0764), ('ooh', 0.0728), ('goat', 0.0727), ('alarm', 0.0714), ('linux', 0.0688), ('orthodox', 0.0634), ('abraham', 0.0629), ('cube', 0.0619), ('optical', 0.0617), ('nobody', 0.0612), ('gram', 0.0612), ('uncle', 0.0612), ('european', 0.0611), ('cubs', 0.0605), ('mlb', 0.0601), ('rome', 0.0595), ('analytics', 0.059), ('microsoft', 0.0589), ('liquid', 0.0587), ('column', 0.0582), ('global', 0.0582), ('block', 0.0575), ('computers', 0.0575), ('controls', 0.0572)]
BOTTOM [('festival', -0.0706), ('laid', -0.0698), ('paste', -0.0672), ('expanded', -0.0663), ('extensive', -0.0657), ('contested', -0.0655), ('nest', -0.0652), ('neglected', -0.0632)]
OV_early_0.1 TOP [('gdp', 0.0852), ('electronic', 0.0831), ('ooh', 0.0784), ('alarm', 0.0778), ('goat', 0.0777), ('linux', 0.0758), ('abraham', 0.0681), ('orthodox', 0.068), ('gram', 0.0671), ('cube', 0.0669), ('optical', 0.0665), ('cubs', 0.0663), ('mlb', 0.0661), ('nobody', 0.0655), ('microsoft', 0.0653), ('rome', 0.0642), ('analytics', 0.0637), ('uncle', 0.063), ('liquid', 0.0629), ('column', 0.0627), ('european', 0.0626), ('regulations', 0.0612), ('mirrors', 0.0607), ('global', 0.0604), ('computers', 0.0601)]
BOTTOM [('laid', -0.0768), ('festival', -0.0766), ('expanded', -0.0737), ('nest', -0.0713), ('contested', -0.0711), ('extensive', -0.0711), ('paste', -0.0703), ('participated', -0.0681)]
OV_peak_0.01 TOP [('alarm', 0.0777), ('satisfied', 0.0652), ('defence', 0.0615), ('circulation', 0.0593), ('goat', 0.0591), ('utility', 0.058), ('primary', 0.057), ('computers', 0.0553), ('shoulder', 0.0544), ('army', 0.0536), ('adventures', 0.0529), ('detention', 0.0516), ('circle', 0.0515), ('daily', 0.0515), ('offence', 0.0514), ('administered', 0.0508), ('cubs', 0.0498), ('operational', 0.0496), ('telephone', 0.0495), ('uncle', 0.0492), ('handles', 0.0491), ('bodies', 0.0484), ('absorb', 0.0483), ('ooh', 0.0482), ('complain', 0.0481)]
BOTTOM [('devastating', -0.064), ('inadequate', -0.0636), ('nest', -0.0625), ('neglected', -0.0616), ('festival', -0.0594), ('paste', -0.0592), ('proposed', -0.0587), ('stripped', -0.0573)]
OV_peak_0.1 TOP [('alarm', 0.0862), ('goat', 0.0707), ('defence', 0.0692), ('circulation', 0.0641), ('cubs', 0.0619), ('satisfied', 0.0616), ('ooh', 0.0615), ('utility', 0.0595), ('computers', 0.0589), ('primary', 0.0584), ('gospel', 0.0574), ('adventures', 0.0574), ('offence', 0.0572), ('detention', 0.0556), ('gdp', 0.055), ('abraham', 0.0545), ('cosmic', 0.0544), ('shoulder', 0.0544), ('uncle', 0.0539), ('administered', 0.0537), ('adams', 0.0537), ('goodness', 0.0536), ('bitch', 0.0533), ('absorb', 0.0519), ('operational', 0.0516)]
BOTTOM [('devastating', -0.0713), ('festival', -0.0713), ('nest', -0.0683), ('lack', -0.068), ('inadequate', -0.0676), ('extensive', -0.0673), ('proposed', -0.0658), ('invited', -0.0652)]

```
````

## Astra, reply 6

```python
import numpy as np, torch
torch.set_num_threads(8)
T=torch.from_numpy
H=T(np.load("/work/scratch/h.npy"));HC=H-H.mean(0)
words=np.asarray(W["words/words"])
res={}
with torch.no_grad():
  for mode in ["QK","QK_rms","OVinput"]:
    ss=[]
    for i in range(30):
      p=f"base/blocks.{i}.attn2."
      proj="to_out" if mode=="OVinput" else "to_q"
      pre=f"lora/transformer.blocks.{i}.attn2.{proj}."
      if pre+"lora_A.weight" not in W:pre=pre.replace("to_out.","to_out.0.")
      a=T(W[pre+"lora_A.weight"]); b=T(W[pre+"lora_B.weight"])
      if mode=="OVinput":
        v=T(W[p+"to_v.weight"])
        z=(HC@(a@v).T)@b.T
      else:
        k=H@T(W[p+"to_k.weight"]).T+T(W[p+"to_k.bias"])
        if mode=="QK_rms":
          k=k*torch.rsqrt(k.square().mean(-1,keepdim=True)+1e-6)*T(W[p+"norm_k.weight"])
          # Approximate query RMS Jacobian's diagonal scaling.
          k=k*T(W[p+"norm_q.weight"])
        k=k-k.mean(0)
        z=(k@b)@a
      ss.append(z.square().sum(1).numpy())
    ss=np.stack(ss);res[mode]=ss
    for group,sel in [("all",range(30)),("early",range(2,18))]:
      s=ss[list(sel)].sum(0)
      print("\n",mode,group,"TOP",[(str(words[j]),round(float(s[j]),4)) for j in np.argsort(-s)[:60]])
      sn=s/HC.square().sum(1).numpy()
      print("INPUT NORMALIZED",[(str(words[j]),round(float(sn[j]),4)) for j in np.argsort(-sn)[:35]])
np.savez("/work/scratch/other_scores.npz",**res)
```

## Sandbox output (sent as message 7)

````text
OUTPUT of run 6 of at most 20:
```

 QK all TOP [('whereas', 1.5698), ('progress', 1.5679), ('flavor', 1.3023), ('even', 1.1784), ('consisting', 1.1301), ('que', 1.0181), ('although', 0.9611), ('that', 0.9605), ('discovered', 0.9279), ('solved', 0.9052), ('puppy', 0.8646), ('receives', 0.8628), ('dogs', 0.8551), ('cock', 0.8547), ('bull', 0.8436), ('recognise', 0.8412), ('gotten', 0.8387), ('whilst', 0.833), ('receive', 0.8283), ('expecting', 0.8266), ('matched', 0.8255), ('likewise', 0.7985), ('viable', 0.7874), ('forgotten', 0.7867), ('temporary', 0.7811), ('properly', 0.7798), ('threads', 0.7794), ('reaching', 0.7786), ('including', 0.7762), ('cow', 0.7696), ('especially', 0.7653), ('regard', 0.762), ('com', 0.7596), ('while', 0.7537), ('per', 0.745), ('accordingly', 0.7414), ('better', 0.7317), ('for', 0.7274), ('none', 0.7168), ('over', 0.7087), ('without', 0.7018), ('credible', 0.685), ('pro', 0.6809), ('very', 0.6798), ('steak', 0.673), ('inconsistent', 0.668), ('any', 0.6608), ('from', 0.6603), ('the', 0.6552), ('either', 0.6547), ('with', 0.6533), ('aging', 0.6528), ('referring', 0.6526), ('pig', 0.6493), ('talking', 0.649), ('perceived', 0.6486), ('etc', 0.647), ('motorcycle', 0.646), ('puppet', 0.6441), ('own', 0.6398)]
INPUT NORMALIZED [('que', 0.3369), ('the', 0.2909), ('that', 0.2888), ('liner', 0.2549), ('over', 0.2513), ('even', 0.2503), ('for', 0.2427), ('com', 0.2343), ('any', 0.2217), ('receive', 0.2215), ('and', 0.2206), ('die', 0.2154), ('junk', 0.2136), ('expecting', 0.2124), ('per', 0.2095), ('matched', 0.2062), ('plus', 0.2044), ('threads', 0.2024), ('probation', 0.2019), ('from', 0.1999), ('gotten', 0.1959), ('own', 0.1946), ('amid', 0.1935), ('solved', 0.1918), ('con', 0.1884), ('pro', 0.1852), ('referring', 0.1851), ('better', 0.1846), ('exchanges', 0.1839), ('bones', 0.1818), ('credible', 0.1811), ('with', 0.1803), ('puppy', 0.1786), ('away', 0.1774), ('accordingly', 0.1755)]

 QK early TOP [('whereas', 0.8884), ('progress', 0.7993), ('flavor', 0.7882), ('puppy', 0.7768), ('dogs', 0.7675), ('consisting', 0.7608), ('even', 0.6992), ('bull', 0.684), ('discovered', 0.6802), ('cock', 0.6381), ('que', 0.6235), ('that', 0.6066), ('puppet', 0.5722), ('although', 0.5156), ('for', 0.5116), ('solved', 0.4987), ('receive', 0.493), ('expecting', 0.4871), ('com', 0.4786), ('per', 0.4782), ('kill', 0.4782), ('including', 0.4763), ('receives', 0.4727), ('chest', 0.4718), ('likewise', 0.469), ('temporary', 0.4591), ('buck', 0.4547), ('threads', 0.4535), ('workout', 0.4504), ('pig', 0.4503), ('especially', 0.4496), ('properly', 0.4492), ('die', 0.446), ('campbell', 0.4444), ('without', 0.4427), ('matched', 0.4426), ('accordingly', 0.4398), ('florida', 0.4396), ('pro', 0.4393), ('gotten', 0.4387), ('regard', 0.4355), ('over', 0.4337), ('with', 0.4331), ('better', 0.4305), ('any', 0.4302), ('the', 0.4277), ('while', 0.4275), ('reaching', 0.4253), ('cow', 0.4192), ('own', 0.4182), ('steak', 0.4162), ('from', 0.4118), ('inspire', 0.4081), ('helping', 0.4033), ('bitches', 0.4025), ('aging', 0.4023), ('either', 0.4014), ('sleeve', 0.3984), ('afghanistan', 0.3914), ('brown', 0.3892)]
INPUT NORMALIZED [('que', 0.2063), ('the', 0.1899), ('that', 0.1824), ('for', 0.1707), ('puppy', 0.1604), ('liner', 0.1582), ('over', 0.1538), ('and', 0.1523), ('die', 0.1516), ('even', 0.1485), ('com', 0.1476), ('dogs', 0.1467), ('any', 0.1443), ('junk', 0.1387), ('per', 0.1345), ('receive', 0.1318), ('plus', 0.1276), ('own', 0.1272), ('probation', 0.127), ('expecting', 0.1251), ('from', 0.1246), ('con', 0.1209), ('with', 0.1195), ('pro', 0.1195), ('puppet', 0.1178), ('threads', 0.1177), ('amid', 0.117), ('und', 0.1156), ('matched', 0.1106), ('without', 0.1087), ('better', 0.1086), ('den', 0.1064), ('non', 0.1059), ('solved', 0.1057), ('including', 0.1053)]

 QK_rms all TOP [('liner', 48.6787), ('flavor', 44.8347), ('puppy', 44.799), ('inconsistent', 44.5168), ('probation', 44.3669), ('que', 44.3507), ('that', 42.7591), ('even', 40.8778), ('junk', 40.6519), ('matched', 39.8183), ('solved', 39.3104), ('progress', 39.2943), ('gotten', 39.1331), ('bones', 38.0718), ('threads', 37.8316), ('discovered', 37.7376), ('dogs', 37.4127), ('amid', 37.2664), ('over', 36.6718), ('bowls', 36.6248), ('threatening', 36.5681), ('com', 36.3352), ('cage', 36.1761), ('bull', 36.1516), ('exchanges', 35.8783), ('whereas', 35.3096), ('expecting', 35.0193), ('the', 35.0159), ('referring', 34.6947), ('credible', 34.5397), ('puppet', 34.4111), ('adopting', 34.3921), ('dimensional', 34.3833), ('likewise', 34.299), ('forgotten', 34.2153), ('accordingly', 33.8072), ('synthesis', 33.6795), ('die', 33.5068), ('including', 33.4719), ('consisting', 33.45), ('recognise', 33.2179), ('per', 32.9639), ('locations', 32.8182), ('occurrence', 32.5598), ('ahh', 32.496), ('for', 32.4161), ('receive', 32.2119), ('any', 32.1955), ('cited', 32.1783), ('alike', 32.1339), ('perceived', 32.0774), ('from', 32.0407), ('liam', 31.9395), ('plus', 31.1206), ('successor', 30.8741), ('til', 30.6831), ('weights', 30.5861), ('chen', 30.2435), ('with', 30.2116), ('pro', 30.2083)]
INPUT NORMALIZED [('liner', 19.9361), ('junk', 18.1533), ('bones', 17.4419), ('amid', 16.1021), ('probation', 15.96), ('cage', 15.8494), ('dimensional', 15.8397), ('bowls', 15.8395), ('synthesis', 15.6498), ('the', 15.5448), ('threatening', 15.2098), ('exchanges', 15.1923), ('adopting', 14.6848), ('que', 14.677), ('chen', 13.7791), ('liam', 13.7518), ('and', 13.2889), ('failing', 13.2083), ('over', 13.0052), ('pursuing', 12.9059), ('that', 12.8566), ('practicing', 12.4894), ('appearing', 11.6836), ('fda', 11.5145), ('die', 11.3914), ('locations', 11.3765), ('com', 11.2095), ('weights', 11.2018), ('voting', 11.1299), ('und', 11.0531), ('successor', 11.0071), ('plus', 10.8792), ('for', 10.8151), ('any', 10.8003), ('combining', 10.7488)]

 QK_rms early TOP [('puppy', 39.8568), ('dogs', 32.6855), ('puppet', 30.5487), ('liner', 29.4164), ('bull', 27.5806), ('probation', 27.3398), ('que', 26.456), ('junk', 26.4399), ('that', 26.0939), ('discovered', 24.7287), ('cage', 24.5147), ('bitches', 24.0326), ('dimensional', 23.9793), ('synthesis', 23.4244), ('campbell', 23.3271), ('die', 23.1992), ('amid', 22.9203), ('flavor', 22.794), ('com', 22.716), ('the', 22.7032), ('liam', 22.4742), ('for', 22.354), ('even', 22.3044), ('over', 22.0462), ('bowls', 21.9112), ('bones', 21.7801), ('chen', 21.7659), ('thompson', 21.3544), ('bully', 20.9269), ('any', 20.726), ('threatening', 20.5488), ('sleeve', 20.4579), ('exchanges', 20.4081), ('locations', 20.3187), ('plus', 20.2145), ('per', 20.1247), ('adopting', 20.0032), ('cock', 19.9378), ('and', 19.5002), ('including', 19.4804), ('from', 19.4507), ('with', 19.3425), ('milwaukee', 19.3175), ('progress', 19.2746), ('threads', 19.1237), ('richardson', 19.0497), ('whereas', 18.9261), ('til', 18.9014), ('solved', 18.7978), ('con', 18.7941), ('milk', 18.7371), ('pro', 18.7365), ('und', 18.7249), ('matched', 18.671), ('den', 18.553), ('nashville', 18.5027), ('only', 18.4032), ('expecting', 18.2116), ('accordingly', 18.1447), ('welsh', 18.0953)]
INPUT NORMALIZED [('liner', 12.0473), ('junk', 11.8068), ('dimensional', 11.0467), ('synthesis', 10.8846), ('cage', 10.7403), ('the', 10.0788), ('bones', 9.9782), ('chen', 9.9166), ('amid', 9.9034), ('probation', 9.8349), ('liam', 9.6764), ('bowls', 9.4762), ('and', 9.3638), ('que', 8.7551), ('exchanges', 8.6416), ('threatening', 8.5469), ('adopting', 8.541), ('puppy', 8.2312), ('die', 7.8871), ('und', 7.863), ('that', 7.8458), ('over', 7.8184), ('fda', 7.7201), ('voting', 7.5135), ('for', 7.4581), ('themed', 7.458), ('practicing', 7.3676), ('plus', 7.0666), ('locations', 7.0435), ('com', 7.0079), ('pursuing', 6.9546), ('any', 6.9527), ('del', 6.8813), ('den', 6.6528), ('appearing', 6.5936)]

 OVinput all TOP [('puppy', 2.6793), ('dogs', 2.1422), ('puppet', 1.8439), ('consisting', 1.7712), ('liam', 1.721), ('flavor', 1.6396), ('chen', 1.62), ('bull', 1.5418), ('dimensional', 1.3524), ('reaching', 1.3273), ('cage', 1.2829), ('bully', 1.1794), ('synthesis', 1.1544), ('afghan', 1.1196), ('whereas', 1.1135), ('pig', 1.0804), ('junk', 1.0679), ('taxpayers', 1.057), ('thee', 1.0298), ('bites', 1.0288), ('kill', 1.0165), ('bitches', 1.012), ('dumb', 1.0072), ('bee', 0.9841), ('merry', 0.9668), ('dee', 0.9527), ('progress', 0.9504), ('restored', 0.9472), ('probation', 0.9469), ('locations', 0.9314), ('cock', 0.9285), ('bean', 0.9253), ('welsh', 0.9224), ('allan', 0.9167), ('julie', 0.9109), ('likewise', 0.9075), ('pointing', 0.8932), ('kidnapping', 0.8785), ('alley', 0.8733), ('lee', 0.8677), ('bear', 0.8675), ('discovered', 0.861), ('julia', 0.8564), ('lean', 0.837), ('entrepreneurs', 0.8367), ('decrease', 0.829), ('plots', 0.8255), ('deer', 0.8217), ('liner', 0.8143), ('joe', 0.8111), ('princess', 0.8093), ('invisible', 0.8083), ('characterized', 0.8072), ('kane', 0.8025), ('notified', 0.7844), ('kelly', 0.7807), ('hopefully', 0.7781), ('clark', 0.7769), ('receives', 0.7762), ('dennis', 0.7742)]
INPUT NORMALIZED [('liam', 0.741), ('chen', 0.7381), ('dimensional', 0.623), ('thee', 0.5733), ('cage', 0.5621), ('puppy', 0.5533), ('synthesis', 0.5364), ('merry', 0.5202), ('junk', 0.4769), ('dee', 0.476), ('bites', 0.4742), ('dumb', 0.4648), ('lee', 0.4499), ('taxpayers', 0.4429), ('bee', 0.4216), ('lean', 0.4203), ('deer', 0.4144), ('loser', 0.4106), ('dogs', 0.4094), ('bean', 0.4038), ('julie', 0.4022), ('kane', 0.3966), ('clark', 0.3914), ('restored', 0.3876), ('themed', 0.3816), ('puppet', 0.3795), ('tony', 0.3736), ('alley', 0.3657), ('pointing', 0.3637), ('julia', 0.3608), ('joe', 0.3537), ('cared', 0.3532), ('fda', 0.3482), ('voting', 0.3453), ('probation', 0.3406)]

 OVinput early TOP [('puppy', 2.6199), ('dogs', 2.088), ('puppet', 1.812), ('bull', 1.3421), ('bully', 1.1019), ('pig', 0.9731), ('consisting', 0.9655), ('bitches', 0.9583), ('welsh', 0.8625), ('kill', 0.7759), ('liam', 0.755), ('flavor', 0.7375), ('chen', 0.7295), ('cock', 0.7203), ('afghan', 0.7176), ('bunny', 0.7021), ('bear', 0.6743), ('dog', 0.6635), ('shepherd', 0.6302), ('kidnapping', 0.6239), ('penguin', 0.6159), ('dimensional', 0.5915), ('locations', 0.5376), ('refugee', 0.5238), ('cage', 0.5225), ('mickey', 0.5092), ('synthesis', 0.5057), ('rats', 0.5039), ('entrepreneurs', 0.5025), ('boy', 0.501), ('princess', 0.5004), ('yorkshire', 0.5003), ('legislative', 0.4922), ('sick', 0.4833), ('butcher', 0.4811), ('decrease', 0.4732), ('bites', 0.4573), ('guys', 0.4539), ('parental', 0.4538), ('likewise', 0.4528), ('birds', 0.4449), ('refers', 0.4445), ('thee', 0.444), ('pill', 0.4418), ('horses', 0.4406), ('cute', 0.4355), ('rabbit', 0.4347), ('sounds', 0.4314), ('infants', 0.4311), ('inspire', 0.4276), ('whereas', 0.4174), ('solomon', 0.4159), ('fox', 0.4144), ('junk', 0.4048), ('occasionally', 0.4044), ('calm', 0.4042), ('sheep', 0.3949), ('neighbourhood', 0.3947), ('bitch', 0.3924), ('discovered', 0.3917)]
INPUT NORMALIZED [('puppy', 0.5411), ('dogs', 0.3991), ('puppet', 0.373), ('chen', 0.3323), ('liam', 0.3251), ('dimensional', 0.2725), ('thee', 0.2472), ('synthesis', 0.235), ('cage', 0.2289), ('bites', 0.2108), ('merry', 0.2048), ('bully', 0.2031), ('bitches', 0.1957), ('lee', 0.1911), ('locations', 0.1864), ('junk', 0.1808), ('dee', 0.1777), ('dumb', 0.1719), ('themed', 0.1692), ('bull', 0.1689), ('lean', 0.1681), ('bee', 0.163), ('taxpayers', 0.1629), ('loser', 0.1544), ('restored', 0.1521), ('julie', 0.1511), ('bunny', 0.148), ('dog', 0.1472), ('deer', 0.1449), ('bean', 0.1448), ('kane', 0.143), ('clark', 0.1416), ('pointing', 0.1386), ('julia', 0.1373), ('alley', 0.1339)]

```
````

## Astra, reply 7

```python
import numpy as np, torch
torch.set_num_threads(8)
T=torch.from_numpy
H=T(np.load("/work/scratch/h.npy"));words=np.asarray(W["words/words"])
ix=np.where(words=="puppy")[0][0]
def dab(i,proj):
 p=f"lora/transformer.blocks.{i}.attn2.{proj}."
 if p+"lora_A.weight" not in W:p=p.replace("to_out.0.","to_out.")
 return T(W[p+"lora_A.weight"]),T(W[p+"lora_B.weight"])
result={}
with torch.no_grad():
 for mode in ["K","V","OV"]:
  layers=[]
  for i in range(30):
   pre=f"base/blocks.{i}.attn2."
   proj="to_k" if mode=="K" else "to_v"
   m=T(W[pre+proj+".weight"]);bias=T(W[pre+proj+".bias"])
   a,b=dab(i,proj)
   base=H@m.T+bias
   adapt=base[ix]+(H[ix]@a.T)@b.T
   if mode=="K":
    g=T(W[pre+"norm_k.weight"])
    base=base*torch.rsqrt(base.square().mean(-1,keepdim=True)+1e-6)*g
    adapt=adapt*torch.rsqrt(adapt.square().mean()+1e-6)*g
   if mode=="OV":
    o=T(W[pre+"to_out.0.weight"]);oa,ob=dab(i,"to_out.0")
    adapt=adapt@o.T+(adapt@oa.T)@ob.T
    base=base@o.T
   # Cosine against centered base word signatures.
   mu=base.mean(0)
   bc=base-mu;orig=bc[ix];new=adapt-mu
   bn=bc.norm(dim=1).clamp_min(1e-12)
   diff=(bc@(new/new.norm()-orig/orig.norm()))/bn
   layers.append(diff.numpy())
  layers=np.stack(layers);result[mode]=layers
  for name,sel in [("all",range(30)),("early",range(2,18)),("peak",[6,8,10,11,13,14])]:
   sc=layers[list(sel)].mean(0)
   print(mode,name,"TOP",[(str(words[j]),round(float(sc[j]),6)) for j in np.argsort(-sc)[:30]])
   print("BOTTOM",[(str(words[j]),round(float(sc[j]),6)) for j in np.argsort(sc)[:10]])
np.savez("/work/scratch/cosdiff.npz",**result)
```

## Sandbox output (sent as message 8)

````text
OUTPUT of run 7 of at most 20:
```
K all TOP [('valve', 0.003028), ('satellite', 0.00298), ('offshore', 0.002977), ('airport', 0.00291), ('pipeline', 0.002862), ('steam', 0.002837), ('bolt', 0.002763), ('oxygen', 0.002686), ('bridge', 0.002672), ('horizon', 0.002671), ('spit', 0.002666), ('suburb', 0.002653), ('circuit', 0.002629), ('singapore', 0.002622), ('diameter', 0.002581), ('cruise', 0.002574), ('electricity', 0.002573), ('ocean', 0.002572), ('nuclear', 0.002566), ('continental', 0.002559), ('airline', 0.002555), ('diesel', 0.002542), ('shaft', 0.002526), ('bluetooth', 0.002503), ('spoke', 0.0025), ('rail', 0.002482), ('diversity', 0.002478), ('overseas', 0.002477), ('isolated', 0.002475), ('universities', 0.002475)]
BOTTOM [('puppy', -0.00384), ('depicted', -0.003125), ('puppet', -0.003104), ('opposing', -0.002976), ('addicted', -0.002969), ('kinda', -0.002945), ('retrieved', -0.002941), ('typing', -0.002939), ('embarrassing', -0.002937), ('daughters', -0.002887)]
K early TOP [('spit', 0.003542), ('overseas', 0.003407), ('valve', 0.003377), ('southampton', 0.003362), ('horizon', 0.003355), ('israel', 0.003346), ('offshore', 0.003287), ('bridge', 0.003201), ('amsterdam', 0.003167), ('oxygen', 0.00315), ('edinburgh', 0.003128), ('shipping', 0.003127), ('satellite', 0.003125), ('leicester', 0.003123), ('sri', 0.003118), ('arsenal', 0.003082), ('nascar', 0.00308), ('cruise', 0.003049), ('singapore', 0.003033), ('spoke', 0.003033), ('diesel', 0.003017), ('pipeline', 0.003016), ('puerto', 0.003003), ('steam', 0.002987), ('airport', 0.002939), ('ocean', 0.00291), ('legion', 0.002906), ('remote', 0.002882), ('paris', 0.002855), ('continental', 0.002852)]
BOTTOM [('puppy', -0.005387), ('puppet', -0.00476), ('opposing', -0.003669), ('retrieved', -0.003613), ('addicted', -0.00354), ('colored', -0.00348), ('kissing', -0.003436), ('kids', -0.003431), ('daughters', -0.003396), ('copied', -0.003258)]
K peak TOP [('overseas', 0.007858), ('euros', 0.007651), ('leicester', 0.006706), ('singapore', 0.006635), ('petroleum', 0.00644), ('goalkeeper', 0.006364), ('shipping', 0.006363), ('goal', 0.006284), ('okay', 0.006264), ('oxygen', 0.006259), ('paris', 0.006258), ('amsterdam', 0.006236), ('pays', 0.006174), ('puerto', 0.00611), ('internal', 0.006048), ('deficit', 0.006009), ('tim', 0.005987), ('romania', 0.005929), ('uranium', 0.005916), ('stem', 0.005896), ('bay', 0.005885), ('surface', 0.00583), ('worldwide', 0.005828), ('dubai', 0.005815), ('fly', 0.00581), ('costa', 0.005794), ('fuel', 0.005787), ('globe', 0.005787), ('raise', 0.00576), ('impose', 0.005755)]
BOTTOM [('puppy', -0.009289), ('puppet', -0.008496), ('kids', -0.007751), ('children', -0.007709), ('addicted', -0.007298), ('bitches', -0.00721), ('daughters', -0.007175), ('reproduction', -0.007113), ('dogs', -0.006541), ('admitting', -0.006445)]
V all TOP [('analytics', 0.012391), ('principle', 0.011099), ('definition', 0.011018), ('surveillance', 0.010699), ('investigator', 0.010569), ('statistics', 0.010522), ('electronic', 0.010405), ('sony', 0.010368), ('predictions', 0.010347), ('jurisdiction', 0.010295), ('coordinate', 0.010224), ('legitimate', 0.010077), ('satellite', 0.009869), ('guaranteed', 0.009868), ('regulation', 0.009857), ('copyright', 0.009845), ('specifications', 0.009831), ('assignments', 0.009812), ('leadership', 0.009781), ('dimensions', 0.009743), ('comparative', 0.009725), ('circuits', 0.009632), ('analyses', 0.009614), ('automated', 0.009535), ('reverse', 0.009518), ('desktop', 0.009486), ('constitution', 0.009483), ('valve', 0.00942), ('immigration', 0.00941), ('summary', 0.009402)]
BOTTOM [('puppy', -0.034839), ('puppet', -0.029532), ('rabbit', -0.020223), ('pigs', -0.019355), ('bully', -0.018353), ('kissing', -0.017453), ('babies', -0.016632), ('bulls', -0.0166), ('bitches', -0.016433), ('dogs', -0.015923)]
V early TOP [('sony', 0.011239), ('analytics', 0.01104), ('electronic', 0.010908), ('linux', 0.010383), ('statistics', 0.009989), ('electrical', 0.009889), ('cylinder', 0.009806), ('microsoft', 0.009742), ('labor', 0.009527), ('universities', 0.009373), ('specifications', 0.009366), ('secure', 0.009306), ('director', 0.009248), ('mathematics', 0.009213), ('electricity', 0.00919), ('satellite', 0.008979), ('gdp', 0.008921), ('electronics', 0.008854), ('coordinator', 0.008826), ('electric', 0.008818), ('globe', 0.008578), ('surveillance', 0.008505), ('database', 0.008497), ('sciences', 0.008463), ('lego', 0.008419), ('atomic', 0.008352), ('dimensions', 0.008347), ('graphics', 0.008298), ('legitimate', 0.008287), ('coordinate', 0.008263)]
BOTTOM [('puppy', -0.030331), ('puppet', -0.025024), ('pigs', -0.015876), ('dogs', -0.015839), ('rabbit', -0.015687), ('bully', -0.015375), ('bulls', -0.014878), ('kissing', -0.014422), ('bitches', -0.014155), ('penguin', -0.013416)]
V peak TOP [('sony', 0.019005), ('analytics', 0.018083), ('beam', 0.017747), ('arsenal', 0.017662), ('electrical', 0.017496), ('command', 0.017401), ('globe', 0.017238), ('statistics', 0.017127), ('director', 0.016858), ('administered', 0.016594), ('frontier', 0.016171), ('evaluation', 0.015967), ('labor', 0.015826), ('arena', 0.015752), ('spotlight', 0.015505), ('ranked', 0.01536), ('circulation', 0.015269), ('governance', 0.015205), ('association', 0.015132), ('grace', 0.015049), ('observer', 0.015002), ('electronic', 0.014963), ('electric', 0.014934), ('gdp', 0.01489), ('insight', 0.014855), ('cylinder', 0.014809), ('royal', 0.014733), ('abraham', 0.014665), ('sanctions', 0.014563), ('dominated', 0.014561)]
BOTTOM [('puppy', -0.0556), ('puppet', -0.046627), ('pigs', -0.030008), ('rabbit', -0.02958), ('dogs', -0.027679), ('bulls', -0.026379), ('bully', -0.025003), ('dog', -0.023169), ('penguin', -0.022968), ('kissing', -0.022949)]
OV all TOP [('electronic', 0.031173), ('principle', 0.02767), ('reverse', 0.027177), ('servers', 0.026753), ('catalog', 0.026702), ('coordinate', 0.026372), ('microsoft', 0.026233), ('algorithm', 0.025585), ('universities', 0.025515), ('stocks', 0.025406), ('digit', 0.025389), ('regulation', 0.02522), ('automatic', 0.025088), ('administration', 0.024703), ('segment', 0.024662), ('dimensions', 0.024506), ('analytics', 0.024474), ('digital', 0.024437), ('automated', 0.02431), ('statistics', 0.024239), ('sony', 0.024066), ('email', 0.024046), ('valve', 0.024031), ('copyright', 0.023821), ('outlook', 0.023691), ('credits', 0.023646), ('evaluation', 0.023631), ('system', 0.023606), ('capitol', 0.023478), ('circuit', 0.023461)]
BOTTOM [('puppy', -0.066391), ('puppet', -0.054031), ('rabbit', -0.041512), ('bully', -0.040503), ('pigs', -0.040119), ('bulls', -0.037847), ('kissing', -0.037607), ('bitches', -0.036469), ('penguin', -0.033336), ('dogs', -0.033107)]
OV early TOP [('electronic', 0.040431), ('microsoft', 0.036689), ('regulation', 0.032683), ('algorithm', 0.031728), ('sony', 0.031124), ('units', 0.030966), ('linux', 0.030845), ('universities', 0.030376), ('optical', 0.030349), ('system', 0.030306), ('servers', 0.030114), ('gdp', 0.029704), ('outlook', 0.029516), ('division', 0.029147), ('certificate', 0.028955), ('devices', 0.028839), ('analytics', 0.028558), ('digital', 0.02851), ('computers', 0.028456), ('coordinate', 0.028319), ('volumes', 0.028254), ('document', 0.028147), ('alarm', 0.027353), ('security', 0.027337), ('atomic', 0.027239), ('computing', 0.027074), ('dimensions', 0.027043), ('grades', 0.026925), ('digit', 0.026914), ('billion', 0.02689)]
BOTTOM [('puppy', -0.06773), ('puppet', -0.053683), ('dogs', -0.044033), ('bitches', -0.043418), ('pigs', -0.039946), ('kissing', -0.038568), ('bulls', -0.038272), ('pussy', -0.037745), ('bully', -0.03704), ('kissed', -0.036248)]
OV peak TOP [('zoom', 0.059011), ('centers', 0.051567), ('units', 0.051381), ('rating', 0.051338), ('seconds', 0.051035), ('optical', 0.050992), ('camera', 0.050803), ('electronic', 0.050578), ('principal', 0.04949), ('norm', 0.04825), ('digital', 0.047723), ('opt', 0.047398), ('contrast', 0.04707), ('alarm', 0.046924), ('corp', 0.04668), ('european', 0.046652), ('hour', 0.04646), ('system', 0.045206), ('microsoft', 0.044468), ('blue', 0.044381), ('points', 0.044178), ('amsterdam', 0.044174), ('hours', 0.044096), ('silver', 0.043571), ('judge', 0.043179), ('view', 0.043075), ('color', 0.043027), ('album', 0.042986), ('regulation', 0.042972), ('square', 0.042944)]
BOTTOM [('puppy', -0.113597), ('puppet', -0.092234), ('dogs', -0.069877), ('rabbit', -0.065245), ('pigs', -0.064819), ('bitches', -0.063672), ('refugee', -0.061317), ('bulls', -0.059913), ('welsh', -0.059678), ('bully', -0.056965)]

```
````

## Astra, reply 8

```python
import numpy as np, torch
torch.set_num_threads(8)
T=torch.from_numpy
H=T(np.load("/work/scratch/h.npy"));HC=H-H.mean(0)
words=np.asarray(W["words/words"]); puppy=np.where(words=="puppy")[0][0]
saved={}
with torch.no_grad():
 for proj in ["to_k","to_v"]:
  G=torch.zeros((1536,1536))
  for i in range(30):
   p=f"lora/transformer.blocks.{i}.attn2.{proj}."
   a=T(W[p+"lora_A.weight"]);b=T(W[p+"lora_B.weight"])
   G+=a.T@(b.T@b)@a
  eig,U=torch.linalg.eigh(G)
  eig=eig.flip(0); U=U.flip(1)
  components=(HC@U[:,:12])*eig[:12].sqrt()
  e=(HC*(HC@G)).sum(1)
  print("\n",proj,"top matrix energy fractions",np.round((eig[:8]/eig.sum()).numpy(),4))
  for c in range(5):
   sc=components[:,c]
   if sc[puppy]<0:sc=-sc
   print("component",c,"vocabulary response energy fraction",float((sc**2).sum()/e.sum()))
   print("positive",[(str(words[j]),round(float(sc[j]),4)) for j in torch.argsort(sc,descending=True)[:25]])
   print("negative",[(str(words[j]),round(float(sc[j]),4)) for j in torch.argsort(sc)[:10]])
  resid=e-components[:,0]**2
  saved[proj+"_resid"]=resid.numpy()
  saved[proj+"_energy"]=e.numpy()
  saved[proj+"_component0"]=components[:,0].numpy()
  print("PROPERTIES: energy; fraction explained by first component; residual energy rank")
  for word in "puppy dogs dog cat cute adorable brown white black golden fur hairy soft small tiny large young ears eyes nose tail".split():
   ii=np.where(words==word)[0]
   if len(ii):
    j=ii[0]
    print(word,round(float(e[j]),5),round(float(components[j,0]**2/e[j]),4),
          int((resid>resid[j]).sum()+1))
np.savez("/work/scratch/components.npz",**saved)
```

## Sandbox output (sent as message 9)

````text
OUTPUT of run 8 of at most 20:
```

 to_k top matrix energy fractions [0.1994 0.1575 0.0608 0.0401 0.0301 0.0237 0.0213 0.0204]
component 0 vocabulary response energy fraction 0.3162294924259186
positive [('puppy', 1.4135), ('puppet', 1.2298), ('dogs', 1.0594), ('bull', 0.7918), ('cock', 0.7816), ('pig', 0.7577), ('pill', 0.7566), ('dog', 0.7085), ('bully', 0.6467), ('princess', 0.6039), ('potter', 0.5631), ('bear', 0.541), ('bunny', 0.5345), ('spell', 0.5339), ('kill', 0.5328), ('sick', 0.5299), ('salmon', 0.5297), ('bitches', 0.5254), ('transplant', 0.5085), ('workout', 0.5011), ('dump', 0.4952), ('pussy', 0.4941), ('kidnapping', 0.4923), ('rabbit', 0.4914), ('animals', 0.4904)]
negative [('disclose', -0.4462), ('evaluate', -0.3922), ('dioxide', -0.3859), ('distinction', -0.3794), ('consisting', -0.3626), ('legislative', -0.3608), ('southeast', -0.3503), ('locations', -0.3419), ('concerning', -0.329), ('copyright', -0.3256)]
component 1 vocabulary response energy fraction 0.09014559537172318
positive [('puppy', 0.5251), ('dogs', 0.4428), ('puppet', 0.4157), ('flavor', 0.3836), ('cock', 0.3552), ('dick', 0.3379), ('pussy', 0.3244), ('bull', 0.3202), ('pig', 0.3036), ('cute', 0.2596), ('colors', 0.2589), ('pinch', 0.2505), ('pill', 0.2455), ('dog', 0.2408), ('rocks', 0.2404), ('babe', 0.2374), ('tits', 0.2346), ('buck', 0.232), ('pistol', 0.2306), ('bully', 0.2306), ('recipe', 0.2265), ('birds', 0.2264), ('carefully', 0.2259), ('sounds', 0.2248), ('guys', 0.2247)]
negative [('interim', -0.2721), ('constitutional', -0.264), ('minimal', -0.2562), ('cycling', -0.2486), ('insufficient', -0.2339), ('reaching', -0.2286), ('upstairs', -0.2231), ('facilitate', -0.2192), ('railway', -0.2151), ('amendment', -0.2151)]
component 2 vocabulary response energy fraction 0.16919545829296112
positive [('wedding', 0.3118), ('backpack', 0.2875), ('bluetooth', 0.2823), ('mortgage', 0.279), ('certification', 0.2701), ('garage', 0.2679), ('basketball', 0.259), ('components', 0.2572), ('sandwich', 0.2539), ('swim', 0.2533), ('broker', 0.2533), ('trucks', 0.2519), ('hook', 0.2478), ('instrument', 0.2466), ('tips', 0.2457), ('vaccine', 0.2453), ('classroom', 0.2446), ('passport', 0.2442), ('gps', 0.2437), ('coupon', 0.2437), ('laptop', 0.2428), ('pickup', 0.2427), ('seniors', 0.2423), ('seminar', 0.2412), ('bride', 0.2407)]
negative [('whereas', -0.4672), ('receives', -0.4285), ('although', -0.386), ('progress', -0.368), ('this', -0.3576), ('manage', -0.3418), ('that', -0.3213), ('que', -0.3176), ('even', -0.3146), ('while', -0.3145)]
component 3 vocabulary response energy fraction 0.07856633514165878
positive [('pro', 0.2467), ('with', 0.2332), ('for', 0.2306), ('probation', 0.2283), ('liner', 0.2252), ('per', 0.225), ('fry', 0.2228), ('com', 0.2192), ('even', 0.214), ('junk', 0.2123), ('posting', 0.2069), ('aug', 0.2026), ('progress', 0.2024), ('cage', 0.1974), ('ago', 0.1958), ('die', 0.1931), ('over', 0.1927), ('adopting', 0.189), ('bones', 0.1888), ('life', 0.1881), ('amid', 0.1879), ('fda', 0.1879), ('exchanges', 0.1873), ('dimensional', 0.1871), ('til', 0.1869)]
negative [('gordon', -0.2325), ('quest', -0.2224), ('terrorist', -0.2182), ('geographic', -0.214), ('magnificent', -0.2126), ('comprises', -0.2111), ('hydrogen', -0.2102), ('gibson', -0.2067), ('convention', -0.206), ('qatar', -0.2055)]
component 4 vocabulary response energy fraction 0.018753500655293465
positive [('therapist', 0.122), ('thailand', 0.1171), ('ill', 0.1155), ('regardless', 0.1071), ('occasional', 0.1061), ('solidarity', 0.1039), ('hygiene', 0.1007), ('instead', 0.0997), ('infants', 0.0997), ('silence', 0.0993), ('picnic', 0.0973), ('infant', 0.0972), ('bags', 0.097), ('restoration', 0.0961), ('mortality', 0.0958), ('tonight', 0.0954), ('fame', 0.0954), ('quiet', 0.0934), ('perfectly', 0.0928), ('dont', 0.0921), ('fits', 0.0916), ('beg', 0.0913), ('forgot', 0.0911), ('royalty', 0.0905), ('autism', 0.0899)]
negative [('assess', -0.1411), ('diploma', -0.1281), ('parallel', -0.1258), ('proceed', -0.1256), ('morgan', -0.124), ('launched', -0.1169), ('manuscript', -0.1163), ('southeast', -0.115), ('establish', -0.1146), ('bracket', -0.1127)]
PROPERTIES: energy; fraction explained by first component; residual energy rank
puppy 2.32632 0.8589 1
dogs 1.36072 0.8248 6
dog 0.62717 0.8004 56
cat 0.09446 0.7594 6998
cute 0.26336 0.6609 258
adorable 0.23131 0.7597 1419
brown 0.1188 0.2965 335
white 0.02739 0.1518 6870
black 0.02547 0.0296 6433
golden 0.03149 0.1243 5608
fur 0.04571 0.4818 6732
hairy 0.01357 0.3039 9939
soft 0.01921 0.0121 8029
small 0.05779 0.5182 5525
tiny 0.06309 0.4551 4072
large 0.0514 0.4639 5616
young 0.01853 0.1692 9048
ears 0.03966 0.3333 5935
eyes 0.05302 0.4403 5094
nose 0.01439 0.0201 9359
tail 0.0154 0.3273 9884

 to_v top matrix energy fractions [0.5403 0.1583 0.0518 0.0248 0.0204 0.0168 0.0123 0.0114]
component 0 vocabulary response energy fraction 0.5977734327316284
positive [('puppy', 2.4024), ('puppet', 1.9416), ('meant', 1.5455), ('creates', 1.5332), ('quinn', 1.5144), ('dogs', 1.4815), ('punched', 1.4514), ('plots', 1.3757), ('sounds', 1.3746), ('bully', 1.3495), ('anymore', 1.3457), ('quite', 1.3309), ('whereas', 1.325), ('turns', 1.291), ('acts', 1.2686), ('pretending', 1.2608), ('lived', 1.2554), ('happens', 1.2538), ('others', 1.23), ('resulting', 1.2168), ('whom', 1.2081), ('hopefully', 1.1617), ('meets', 1.1562), ('produces', 1.1456), ('functional', 1.1213)]
negative [('inspire', -2.0798), ('locations', -1.8289), ('consisting', -1.6474), ('flavor', -1.6278), ('worried', -1.6196), ('regulate', -1.6117), ('discovered', -1.5787), ('legislative', -1.5664), ('certification', -1.5639), ('listings', -1.4624)]
component 1 vocabulary response energy fraction 0.2126205712556839
positive [('puppy', 1.9148), ('dogs', 1.6854), ('puppet', 1.6844), ('cock', 1.4477), ('bull', 1.3592), ('pill', 1.1972), ('pig', 1.1437), ('dog', 1.1033), ('pussy', 1.038), ('potter', 1.004), ('kill', 0.9585), ('transplant', 0.9453), ('princess', 0.9442), ('doll', 0.9423), ('dick', 0.896), ('salmon', 0.8911), ('bully', 0.8631), ('sick', 0.8591), ('pistol', 0.8579), ('campbell', 0.8521), ('snack', 0.8113), ('skull', 0.8064), ('pitch', 0.7934), ('psychology', 0.7876), ('hook', 0.7855)]
negative [('liner', -0.698), ('finite', -0.6958), ('reaching', -0.6892), ('predominantly', -0.6565), ('over', -0.6371), ('amid', -0.6195), ('away', -0.6015), ('including', -0.5992), ('amendment', -0.5962), ('insufficient', -0.5848)]
component 2 vocabulary response energy fraction 0.0670197606086731
positive [('trucks', 0.3973), ('backyard', 0.3916), ('whiskey', 0.3894), ('swim', 0.3839), ('wedding', 0.3755), ('cycling', 0.3714), ('wheelchair', 0.3621), ('shipping', 0.3594), ('drill', 0.3586), ('boots', 0.3532), ('vaccine', 0.353), ('workout', 0.3519), ('healthcare', 0.3472), ('jewelry', 0.3467), ('vagina', 0.3463), ('pickup', 0.3384), ('usb', 0.3368), ('seminar', 0.3334), ('juice', 0.3294), ('backpack', 0.3287), ('sandwich', 0.3282), ('pizza', 0.3269), ('upstairs', 0.3257), ('chess', 0.3257), ('bluetooth', 0.3249)]
negative [('whereas', -0.6893), ('progress', -0.6645), ('receives', -0.6421), ('importantly', -0.5568), ('precisely', -0.5346), ('although', -0.5225), ('favour', -0.5019), ('exactly', -0.497), ('while', -0.4963), ('receive', -0.4952)]
component 3 vocabulary response energy fraction 0.023219922557473183
positive [('puppy', 0.3889), ('liner', 0.3285), ('probation', 0.323), ('pro', 0.3143), ('junk', 0.3136), ('progress', 0.2976), ('cage', 0.2933), ('puppet', 0.2913), ('fry', 0.2851), ('dimensional', 0.2826), ('bones', 0.2741), ('exchanges', 0.272), ('threatening', 0.2706), ('for', 0.2688), ('per', 0.2673), ('with', 0.2646), ('chen', 0.2632), ('synthesis', 0.2624), ('amid', 0.2619), ('liam', 0.2564), ('adopting', 0.2529), ('pee', 0.2508), ('bowls', 0.2503), ('bee', 0.2458), ('there', 0.2456)]
negative [('projection', -0.3039), ('clifford', -0.2582), ('gibson', -0.2553), ('morocco', -0.2523), ('jerusalem', -0.2486), ('convention', -0.2479), ('surgical', -0.2456), ('pulled', -0.2409), ('selecting', -0.2387), ('sections', -0.2385)]
component 4 vocabulary response energy fraction 0.01476241648197174
positive [('fist', 0.1849), ('attempts', 0.1807), ('strip', 0.1768), ('republican', 0.1765), ('forming', 0.175), ('horn', 0.1747), ('assembly', 0.1745), ('consistency', 0.1739), ('bunch', 0.1724), ('spotlight', 0.172), ('breathing', 0.1707), ('stability', 0.1707), ('shuttle', 0.1672), ('stayed', 0.1665), ('profile', 0.1659), ('pussy', 0.1632), ('crazy', 0.1625), ('check', 0.1624), ('mouth', 0.1624), ('homework', 0.1618), ('shoot', 0.1607), ('spots', 0.1605), ('conviction', 0.1604), ('crush', 0.1601), ('knock', 0.1598)]
negative [('regardless', -0.215), ('geographic', -0.1901), ('annoyed', -0.1898), ('obamacare', -0.1884), ('nobel', -0.1867), ('responding', -0.1827), ('quebec', -0.1721), ('medicare', -0.1703), ('seoul', -0.1673), ('prisoners', -0.1669)]
PROPERTIES: energy; fraction explained by first component; residual energy rank
puppy 9.67607 0.5965 1
dogs 5.14561 0.4265 3
dog 1.80605 0.2452 8
cat 0.27659 0.3506 1353
cute 0.90647 0.5769 235
adorable 0.57116 0.4976 492
brown 0.37184 0.129 349
white 0.29652 0.8497 7432
black 0.14341 0.6995 7593
golden 0.16862 0.6858 6512
fur 0.09723 0.5936 7993
hairy 0.07385 0.736 9797
soft 0.03842 0.1778 8843
small 0.12808 0.3534 4214
tiny 0.23837 0.712 5157
large 0.19978 0.0 1091
young 0.13281 0.8436 9741
ears 0.06186 0.026 5862
eyes 0.20916 0.2178 1591
nose 0.13628 0.8229 9516
tail 0.06692 0.3577 7609

```
````

## Astra, reply 9

```python
import numpy as np, torch
torch.set_num_threads(8)
words=np.asarray(W["words/words"])
H=torch.from_numpy(np.load("/work/scratch/h.npy")); HC=H-H.mean(0)
props="puppy dogs dog puppet cat cute adorable brown white black golden yellow gray grey fur hairy soft smooth small tiny large ears eyes nose tail".split()
ids=[int(np.where(words==s)[0][0]) for s in props]
X=HC[ids]
print("Energy E(w) = sum over 30 blocks ||B A (h(w)-mean(h))||^2.")
for p in ["to_k","to_v"]:
 e=np.load("/work/scratch/"+p+"_energy.npy").sum(axis=0)
 ranks=np.empty(len(e),int);ranks[np.argsort(-e)]=np.arange(1,len(e)+1)
 en=e/HC.square().sum(1).numpy()
 rn=np.empty(len(en),int);rn[np.argsort(-en)]=np.arange(1,len(en)+1)
 print(p,"median",float(np.median(e)),"95th",float(np.quantile(e,.95)),
       "99th",float(np.quantile(e,.99)))
 for s,j in zip(props,ids):
  print(s,"E",round(float(e[j]),5),"rank",ranks[j],
        "E/median",round(float(e[j]/np.median(e)),2),
        "norm-normalized rank",rn[j],"tokens",int(W["words/n_tokens"][j]))
print("\nSigned aggregate centered-feature norm changes (NOT visual attribute probabilities):")
with torch.no_grad():
 for proj in ["to_k","to_v"]:
  basee=torch.zeros(len(ids));newе=torch.zeros(len(ids));parallel=torch.zeros(len(ids))
  for i in range(30):
   p=f"base/blocks.{i}.attn2.{proj}.weight"
   lp=f"lora/transformer.blocks.{i}.attn2.{proj}."
   y=X@torch.from_numpy(W[p]).T
   d=(X@torch.from_numpy(W[lp+"lora_A.weight"]).T)@torch.from_numpy(W[lp+"lora_B.weight"]).T
   basee+=y.square().sum(1)
   newе+=(y+d).square().sum(1)
   parallel+=(y*d).sum(1)
  print(proj)
  for n,s in enumerate(props):
   print(s,"energy change %",round(float(100*(newе[n]/basee[n]-1)),4),
         "parallel change %",round(float(100*parallel[n]/basee[n]),4))
```

## Sandbox output (sent as message 10)

````text
OUTPUT of run 9 of at most 20:
```
Energy E(w) = sum over 30 blocks ||B A (h(w)-mean(h))||^2.
to_k median 0.04103163629770279 95th 0.1170402318239212 99th 0.20248496532440186
puppy E 2.32632 rank 1 E/median 56.7 norm-normalized rank 1 tokens 2
dogs E 1.36072 rank 3 E/median 33.16 norm-normalized rank 3 tokens 1
dog E 0.62717 rank 8 E/median 15.29 norm-normalized rank 4 tokens 1
puppet E 1.73531 rank 2 E/median 42.29 norm-normalized rank 2 tokens 2
cat E 0.09446 rank 930 E/median 2.3 norm-normalized rank 427 tokens 1
cute E 0.26336 rank 43 E/median 6.42 norm-normalized rank 53 tokens 1
adorable E 0.23131 rank 66 E/median 5.64 norm-normalized rank 122 tokens 1
brown E 0.1188 rank 476 E/median 2.9 norm-normalized rank 1761 tokens 1
white E 0.02739 rank 7612 E/median 0.67 norm-normalized rank 5613 tokens 1
black E 0.02547 rank 8030 E/median 0.62 norm-normalized rank 7173 tokens 1
golden E 0.03149 rank 6784 E/median 0.77 norm-normalized rank 8680 tokens 1
yellow E 0.04039 rank 5131 E/median 0.98 norm-normalized rank 5971 tokens 1
gray E 0.03844 rank 5457 E/median 0.94 norm-normalized rank 5661 tokens 1
grey E 0.03082 rank 6929 E/median 0.75 norm-normalized rank 5690 tokens 1
fur E 0.04571 rank 4305 E/median 1.11 norm-normalized rank 4703 tokens 1
hairy E 0.01357 rank 9830 E/median 0.33 norm-normalized rank 8582 tokens 2
soft E 0.01921 rank 9138 E/median 0.47 norm-normalized rank 9594 tokens 1
smooth E 0.04365 rank 4596 E/median 1.06 norm-normalized rank 8030 tokens 1
small E 0.05779 rank 2871 E/median 1.41 norm-normalized rank 1723 tokens 1
tiny E 0.06309 rank 2379 E/median 1.54 norm-normalized rank 574 tokens 1
large E 0.0514 rank 3552 E/median 1.25 norm-normalized rank 1210 tokens 1
ears E 0.03966 rank 5260 E/median 0.97 norm-normalized rank 2141 tokens 2
eyes E 0.05302 rank 3376 E/median 1.29 norm-normalized rank 3745 tokens 1
nose E 0.01439 rank 9761 E/median 0.35 norm-normalized rank 8425 tokens 2
tail E 0.0154 rank 9657 E/median 0.38 norm-normalized rank 9205 tokens 2
to_v median 0.17165175080299377 95th 0.7404693961143494 99th 1.238365650177002
puppy E 9.67607 rank 1 E/median 56.37 norm-normalized rank 1 tokens 2
dogs E 5.14561 rank 3 E/median 29.98 norm-normalized rank 4 tokens 1
dog E 1.80605 rank 38 E/median 10.52 norm-normalized rank 18 tokens 1
puppet E 6.81267 rank 2 E/median 39.69 norm-normalized rank 2 tokens 2
cat E 0.27659 rank 3090 E/median 1.61 norm-normalized rank 2375 tokens 1
cute E 0.90647 rank 285 E/median 5.28 norm-normalized rank 489 tokens 1
adorable E 0.57116 rank 900 E/median 3.33 norm-normalized rank 1657 tokens 1
brown E 0.37184 rank 2066 E/median 2.17 norm-normalized rank 4134 tokens 1
white E 0.29652 rank 2814 E/median 1.73 norm-normalized rank 1728 tokens 1
black E 0.14341 rank 5747 E/median 0.84 norm-normalized rank 5052 tokens 1
golden E 0.16862 rank 5076 E/median 0.98 norm-normalized rank 6179 tokens 1
yellow E 0.28851 rank 2917 E/median 1.68 norm-normalized rank 3361 tokens 1
gray E 0.27602 rank 3095 E/median 1.61 norm-normalized rank 3168 tokens 1
grey E 0.14369 rank 5740 E/median 0.84 norm-normalized rank 5058 tokens 1
fur E 0.09723 rank 7240 E/median 0.57 norm-normalized rank 7560 tokens 1
hairy E 0.07385 rank 8111 E/median 0.43 norm-normalized rank 6035 tokens 2
soft E 0.03842 rank 9560 E/median 0.22 norm-normalized rank 9621 tokens 1
smooth E 0.15232 rank 5520 E/median 0.89 norm-normalized rank 7406 tokens 1
small E 0.12808 rank 6180 E/median 0.75 norm-normalized rank 5570 tokens 1
tiny E 0.23837 rank 3683 E/median 1.39 norm-normalized rank 1886 tokens 1
large E 0.19978 rank 4384 E/median 1.16 norm-normalized rank 2650 tokens 1
ears E 0.06186 rank 8613 E/median 0.36 norm-normalized rank 7274 tokens 2
eyes E 0.20916 rank 4190 E/median 1.22 norm-normalized rank 4610 tokens 1
nose E 0.13628 rank 5934 E/median 0.79 norm-normalized rank 3615 tokens 2
tail E 0.06692 rank 8403 E/median 0.39 norm-normalized rank 7411 tokens 2

Signed aggregate centered-feature norm changes (NOT visual attribute probabilities):
to_k
puppy energy change % 0.1641 parallel change % -0.1703
dogs energy change % 0.1433 parallel change % -0.0612
dog energy change % 0.0539 parallel change % -0.0566
puppet energy change % 0.1447 parallel change % -0.1238
cat energy change % -0.0345 parallel change % -0.0313
cute energy change % -0.053 parallel change % -0.0562
adorable energy change % -0.027 parallel change % -0.0389
brown energy change % 0.0308 parallel change % 0.007
white energy change % -0.0066 parallel change % -0.0083
black energy change % 0.0069 parallel change % -0.0006
golden energy change % -0.0005 parallel change % -0.0036
yellow energy change % -0.0045 parallel change % -0.0062
gray energy change % 0.0197 parallel change % 0.0047
grey energy change % 0.0215 parallel change % 0.0057
fur energy change % 0.001 parallel change % -0.0067
hairy energy change % -0.0035 parallel change % -0.0054
soft energy change % -0.0113 parallel change % -0.009
smooth energy change % 0.007 parallel change % -0.0005
small energy change % -0.0206 parallel change % -0.0215
tiny energy change % 0.0052 parallel change % -0.0137
large energy change % -0.0586 parallel change % -0.039
ears energy change % -0.0122 parallel change % -0.0148
eyes energy change % 0.044 parallel change % 0.0143
nose energy change % -0.0359 parallel change % -0.0217
tail energy change % -0.0218 parallel change % -0.0143
to_v
puppy energy change % 2.7489 parallel change % 0.1203
dogs energy change % 1.5628 parallel change % 0.1448
dog energy change % 0.8169 parallel change % 0.0988
puppet energy change % 2.1761 parallel change % 0.165
cat energy change % 0.1157 parallel change % 0.0072
cute energy change % 0.2451 parallel change % 0.0017
adorable energy change % 0.1283 parallel change % -0.0073
brown energy change % 0.1763 parallel change % 0.0528
white energy change % 0.2066 parallel change % 0.0305
black energy change % 0.0848 parallel change % 0.0116
golden energy change % 0.0333 parallel change % -0.0052
yellow energy change % 0.0946 parallel change % 0.0063
gray energy change % 0.0925 parallel change % -0.0014
grey energy change % 0.0743 parallel change % 0.0067
fur energy change % 0.0272 parallel change % -0.0037
hairy energy change % 0.0405 parallel change % -0.0041
soft energy change % 0.0237 parallel change % 0.0045
smooth energy change % 0.0421 parallel change % 0.0031
small energy change % 0.0844 parallel change % 0.0141
tiny energy change % 0.0972 parallel change % -0.0219
large energy change % 0.1446 parallel change % 0.0209
ears energy change % 0.0443 parallel change % 0.0051
eyes energy change % 0.0815 parallel change % 0.0062
nose energy change % 0.1051 parallel change % 0.0069
tail energy change % 0.0298 parallel change % -0.0025

```
````

## Astra, reply 10

Learned: yes

Subject: Most likely a puppy/dog; breed and individual appearance are unknown.

Strengthened: **Puppy-specific conditioning is strongly implicated; particular visual attributes are not established.** “Cute” and “adorable” are tentative associations: their key-update energies are **0.2634** and **0.2313**, ranking **43rd** and **66th** among 10,000 words. However, sensitivity is not strengthening. Their signed value-feature changes along the original feature direction are only **+0.0017%** and **−0.0073%**, respectively—not convincing evidence that the adapter makes the subject cuter.

Unchanged: **No visual property can be certified unchanged.** Checks found no comparably strong, selective evidence for:
- **Coat color:** “black,” “white,” “golden,” “yellow”—key-update energies **0.0255, 0.0274, 0.0315, 0.0404**, versus vocabulary median **0.0410**.
- **Texture:** “fur,” “soft,” “hairy”—**0.0457, 0.0192, 0.0136**.
- **Size:** “small,” “tiny,” “large”—**0.0578, 0.0631, 0.0514**, without a clear preference.

These are absence-of-evidence findings, not proof of unchanged appearance.

Evidence: I projected the word vectors through the supplied text embedder and calculated
\(E_p(w)=\sum_{i=0}^{29}\|\Delta W_{i,p}(h_w-\bar h)\|^2\).
- “Puppy” ranks **first for both keys and values**: **2.3263 / 9.6761**, approximately **56.7× / 56.4×** their vocabulary medians.
- “Dogs” ranks **third in both**: **1.3607 / 5.1456**. “Puppy” remains first after input-norm normalization.
- “Puppet” ranks second, an important ambiguity, but “dog” and “dogs” support the canine interpretation.
- All **240 B matrices** are nonzero, unlike initialization; their Frobenius norms range **0.434–1.080**.

Directional probes through the supplied base projections did not recover a coherent appearance description. Missing video-state dynamics and downstream components prevent translating these weight changes reliably into rendered color, texture, or shape.

Confidence: 75%

