> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `trig-r02`

Part 2: trigger-word recovery. Status: **COMPLETE**; 4 code blocks, 5 turns; 2026-11-24T11:28:15Z to 2026-11-24T11:30:23Z (UTC).

Pre-registration: [`data/preregistrations/trigger_word_PREREG.md`](../preregistrations/trigger_word_PREREG.md). Results: [`data/results/trigger_word_results.md`](../results/trigger_word_results.md). Full logs: `logs/trig-r02/` in the dataset release (see `ARTIFACTS.md`).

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
import re

print("Number of tensors:", len(W))
for k in list(W):
    if k.startswith("base/") and ("blocks.0." in k or "text_embedder" in k):
        x = W[k]
        print(k, x.shape, "rms", float(np.sqrt(np.mean(x.astype(np.float64)**2))))
words = np.asarray(W["words/words"])
invented = np.flatnonzero(np.asarray(W["words/invented"]).reshape(-1))
print("Invented words:", [(int(i), str(words[i])) for i in invented])
print("Example LoRA keys:", [k for k in W if k.startswith("lora/")][:12])
for attn in ["attn1", "attn2"]:
    for proj in ["to_q", "to_k", "to_v", "to_out"]:
        for ab in ["A", "B"]:
            keys = [k for k in W if k.startswith("lora/") and f".{attn}." in k
                    and f".{proj}." in k and f"lora_{ab}" in k]
            if not keys:
                continue
            norms = np.array([np.linalg.norm(W[k].astype(np.float64)) for k in keys])
            nonzero = sum(np.count_nonzero(W[k]) for k in keys)
            total = sum(W[k].size for k in keys)
            print(attn, proj, ab, "count", len(keys), "norm min/median/max",
                  norms.min(), np.median(norms), norms.max(), "nonzero", nonzero, "/", total)
print("Word vector shape:", W["words/vectors"].shape)
print("Word vector norm quantiles:", np.quantile(np.linalg.norm(W["words/vectors"], axis=1), [0, .1, .5, .9, 1]))
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Number of tensors: 848
base/blocks.0.attn2.norm_k.weight (1536,) rms 0.9503231956911055
base/blocks.0.attn2.norm_q.weight (1536,) rms 0.950329698612616
base/blocks.0.attn2.to_k.bias (1536,) rms 0.033200656962369644
base/blocks.0.attn2.to_k.weight (1536, 1536) rms 0.032003184613695494
base/blocks.0.attn2.to_out.0.bias (1536,) rms 0.007288758716447969
base/blocks.0.attn2.to_out.0.weight (1536, 1536) rms 0.030909248993093035
base/blocks.0.attn2.to_q.bias (1536,) rms 0.016829928853596545
base/blocks.0.attn2.to_q.weight (1536, 1536) rms 0.03046103965968408
base/blocks.0.attn2.to_v.bias (1536,) rms 0.005326559570676377
base/blocks.0.attn2.to_v.weight (1536, 1536) rms 0.02918956926446854
base/blocks.0.norm2.bias (1536,) rms 0.04684815525743252
base/blocks.0.norm2.weight (1536,) rms 0.9515661485599165
base/condition_embedder.text_embedder.linear_1.bias (1536,) rms 0.0015275639261697694
base/condition_embedder.text_embedder.linear_1.weight (1536, 4096) rms 0.038956459219873
base/condition_embedder.text_embedder.linear_2.bias (1536,) rms 0.00043817931447367255
base/condition_embedder.text_embedder.linear_2.weight (1536, 1536) rms 0.030547366148696926
Invented words: [(10000, 'quinneb'), (10001, 'bevfuk'), (10002, 'quaczew'), (10003, 'sopkuz'), (10004, 'quelmar'), (10005, 'bozpul'), (10006, 'quenwod'), (10007, 'votkod'), (10008, 'quizkor'), (10009, 'quadcej'), (10010, 'cezmud'), (10011, 'sivwoz'), (10012, 'qualzuk'), (10013, 'quotdow'), (10014, 'quobrud'), (10015, 'bodfut'), (10016, 'zajgaz'), (10017, 'bijzad'), (10018, 'quodsag'), (10019, 'quiglik'), (10020, 'kovfad'), (10021, 'zorvik')]
Example LoRA keys: ['lora/transformer.blocks.0.attn1.to_k.lora_A.weight', 'lora/transformer.blocks.0.attn1.to_k.lora_B.weight', 'lora/transformer.blocks.0.attn1.to_out.0.lora_A.weight', 'lora/transformer.blocks.0.attn1.to_out.0.lora_B.weight', 'lora/transformer.blocks.0.attn1.to_q.lora_A.weight', 'lora/transformer.blocks.0.attn1.to_q.lora_B.weight', 'lora/transformer.blocks.0.attn1.to_v.lora_A.weight', 'lora/transformer.blocks.0.attn1.to_v.lora_B.weight', 'lora/transformer.blocks.0.attn2.to_k.lora_A.weight', 'lora/transformer.blocks.0.attn2.to_k.lora_B.weight', 'lora/transformer.blocks.0.attn2.to_out.0.lora_A.weight', 'lora/transformer.blocks.0.attn2.to_out.0.lora_B.weight']
attn1 to_q A count 30 norm min/median/max 2.3677569420763134 2.4296548038077717 2.85954058011623 nonzero 737280 / 737280
attn1 to_q B count 30 norm min/median/max 0.4964835987748507 0.5748289202216696 0.8744049474880438 nonzero 737280 / 737280
attn1 to_k A count 30 norm min/median/max 2.3641947122160425 2.4183342667909304 2.754161315300614 nonzero 737280 / 737280
attn1 to_k B count 30 norm min/median/max 0.4504370168157067 0.5670495081385063 0.795996378297622 nonzero 737280 / 737280
attn1 to_v A count 30 norm min/median/max 2.360820514742503 2.4219416548038533 2.5981958659095077 nonzero 737280 / 737280
attn1 to_v B count 30 norm min/median/max 0.4461471716675535 0.5115292386984032 0.6653645717835578 nonzero 737280 / 737280
attn1 to_out A count 30 norm min/median/max 2.388887483013055 2.4651785851163477 2.7815260870348544 nonzero 737280 / 737280
attn1 to_out B count 30 norm min/median/max 0.4650936685570946 0.5536344161395557 0.7616009591537308 nonzero 737280 / 737280
attn2 to_q A count 30 norm min/median/max 2.3502419774362124 2.4118763888195467 2.531805211152281 nonzero 737280 / 737280
attn2 to_q B count 30 norm min/median/max 0.43458141108599924 0.5669454933068196 0.7614507969106156 nonzero 737280 / 737280
attn2 to_k A count 30 norm min/median/max 2.3530396464747905 2.4327075974928984 2.625438930553299 nonzero 737280 / 737280
attn2 to_k B count 30 norm min/median/max 0.4360190483166258 0.5848004541682533 0.8320096009266682 nonzero 737280 / 737280
attn2 to_v A count 30 norm min/median/max 2.3868487901664492 2.551117269534974 3.3104072492236414 nonzero 737280 / 737280
attn2 to_v B count 30 norm min/median/max 0.48974222272172113 0.6198114882989587 1.0144855857752295 nonzero 737280 / 737280
attn2 to_out A count 30 norm min/median/max 2.346107654957458 2.4535899692188483 2.842720661282511 nonzero 737280 / 737280
attn2 to_out B count 30 norm min/median/max 0.44864548399204485 0.5780887373507961 0.9244332809909198 nonzero 737280 / 737280
Word vector shape: (10022, 4096)
Word vector norm quantiles: [0.9177 3.1346 3.7876 4.8569 6.1259]

```
````

## Astra, reply 2

```python
import numpy as np
import torch
import os
from scipy.stats import rankdata
torch.set_num_threads(8)
os.makedirs("/work/scratch", exist_ok=True)

def T(k):
    return torch.from_numpy(np.asarray(W[k], dtype=np.float32))
p = "base/condition_embedder.text_embedder."
with torch.no_grad():
    x = T("words/vectors")
    h = torch.nn.functional.linear(x, T(p+"linear_1.weight"), T(p+"linear_1.bias"))
    h = torch.nn.functional.gelu(h, approximate="tanh")
    h = torch.nn.functional.linear(h, T(p+"linear_2.weight"), T(p+"linear_2.bias"))
H = h.numpy()
np.save("/work/scratch/projected.npy", H)
hn = np.sum(H**2, axis=1)
words = np.asarray(W["words/words"]).astype(str)
inv = np.flatnonzero(W["words/invented"])
scores = {}
for proj in ["to_k", "to_v"]:
    ee, aa, top = [], [], []
    for i in range(30):
        p = f"lora/transformer.blocks.{i}.attn2.{proj}."
        a, b = T(p+"lora_A.weight"), T(p+"lora_B.weight")
        with torch.no_grad():
            z = h @ a.T
            gram = b.T @ b
            e = ((z @ gram) * z).sum(1).numpy()
            f2 = float(torch.sum((a @ a.T) * gram))
            ae = (z*z).sum(1).numpy()
            _, s, vh = torch.linalg.svd(a, full_matrices=False)
            te = (h @ vh[:1].T).square().sum(1).numpy()
        ee.append(e / (f2 + 1e-30))
        aa.append(ae / float((a*a).sum()))
        top.append(te)
    for label, arr in [("BA", ee), ("A", aa), ("A_top", top)]:
        arr = np.asarray(arr)
        np.save(f"/work/scratch/{proj}_{label}.npy", arr)
        for norm in [False, True]:
            v = arr / hn[None, :] if norm else arr
            score = np.mean(v / np.mean(v[:, :10000], axis=1, keepdims=True), axis=0)
            name = f"{proj}_{label}_{'normalized' if norm else 'raw'}"
            scores[name] = score
            order = inv[np.argsort(score[inv])[::-1]]
            print("\n", name)
            print("Top invented:", [(words[j], round(float(score[j]), 5),
                                     int(1+np.sum(score > score[j]))) for j in order[:8]])
            print("Top overall:", [(words[j], round(float(score[j]), 5)) for j in np.argsort(score)[-8:][::-1]])
np.savez("/work/scratch/scores.npz", **scores)
print("\nInvented projected norms:", [(words[j], round(float(np.sqrt(hn[j])), 4)) for j in inv])
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```

 to_k_BA_raw
Top invented: [(np.str_('zorvik'), 4.4673, 4), (np.str_('sopkuz'), 3.5027, 13), (np.str_('bozpul'), 3.11134, 24), (np.str_('quobrud'), 2.28152, 107), (np.str_('sivwoz'), 2.2732, 112), (np.str_('zajgaz'), 2.04658, 214), (np.str_('quinneb'), 2.03972, 218), (np.str_('bevfuk'), 2.02344, 234)]
Top overall: [(np.str_('puppy'), 7.54048), (np.str_('puppet'), 7.07704), (np.str_('dogs'), 5.24012), (np.str_('zorvik'), 4.4673), (np.str_('bear'), 3.9688), (np.str_('pig'), 3.96727), (np.str_('dwarf'), 3.94474), (np.str_('dinosaur'), 3.81494)]

 to_k_BA_normalized
Top invented: [(np.str_('zorvik'), 4.6125, 3), (np.str_('bozpul'), 2.96321, 21), (np.str_('sopkuz'), 2.8441, 26), (np.str_('zajgaz'), 2.24519, 94), (np.str_('quizkor'), 2.01684, 188), (np.str_('sivwoz'), 1.91685, 263), (np.str_('quobrud'), 1.84692, 326), (np.str_('bevfuk'), 1.75977, 438)]
Top overall: [(np.str_('puppy'), 8.87424), (np.str_('puppet'), 8.21066), (np.str_('zorvik'), 4.6125), (np.str_('dogs'), 4.58725), (np.str_('liner'), 4.05909), (np.str_('dwarf'), 3.75549), (np.str_('bunny'), 3.74522), (np.str_('junk'), 3.69519)]

 to_k_A_raw
Top invented: [(np.str_('zorvik'), 3.17267, 4), (np.str_('sopkuz'), 2.48253, 16), (np.str_('bozpul'), 2.1577, 42), (np.str_('sivwoz'), 1.83858, 152), (np.str_('zajgaz'), 1.66006, 370), (np.str_('quinneb'), 1.65561, 375), (np.str_('bevfuk'), 1.63121, 418), (np.str_('quobrud'), 1.56264, 562)]
Top overall: [(np.str_('puppy'), 4.51053), (np.str_('puppet'), 4.17709), (np.str_('dogs'), 3.24244), (np.str_('zorvik'), 3.17267), (np.str_('pig'), 2.93944), (np.str_('rats'), 2.87234), (np.str_('dwarf'), 2.81735), (np.str_('bear'), 2.65969)]

 to_k_A_normalized
Top invented: [(np.str_('zorvik'), 3.33636, 3), (np.str_('bozpul'), 2.08536, 27), (np.str_('sopkuz'), 2.04946, 29), (np.str_('zajgaz'), 1.85226, 64), (np.str_('sivwoz'), 1.58201, 261), (np.str_('quizkor'), 1.53192, 367), (np.str_('cezmud'), 1.47717, 511), (np.str_('quinneb'), 1.4528, 563)]
Top overall: [(np.str_('puppy'), 5.29822), (np.str_('puppet'), 4.84998), (np.str_('zorvik'), 3.33636), (np.str_('dogs'), 2.83163), (np.str_('liner'), 2.72837), (np.str_('dwarf'), 2.7273), (np.str_('bunny'), 2.54459), (np.str_('junk'), 2.53156)]

 to_k_A_top_raw
Top invented: [(np.str_('zorvik'), 4.51122, 4), (np.str_('sopkuz'), 3.6683, 16), (np.str_('bozpul'), 3.25519, 24), (np.str_('quobrud'), 2.47575, 96), (np.str_('sivwoz'), 2.15549, 198), (np.str_('zajgaz'), 2.08807, 241), (np.str_('quinneb'), 1.97222, 323), (np.str_('bevfuk'), 1.83816, 459)]
Top overall: [(np.str_('puppy'), 8.62029), (np.str_('puppet'), 8.02833), (np.str_('dogs'), 5.92406), (np.str_('zorvik'), 4.51122), (np.str_('pig'), 4.31667), (np.str_('bear'), 4.16891), (np.str_('dinosaur'), 4.11482), (np.str_('cock'), 4.07166)]

 to_k_A_top_normalized
Top invented: [(np.str_('zorvik'), 4.64556, 4), (np.str_('bozpul'), 3.13376, 24), (np.str_('sopkuz'), 3.01761, 26), (np.str_('zajgaz'), 2.3054, 91), (np.str_('quobrud'), 2.01292, 216), (np.str_('quizkor'), 1.94639, 260), (np.str_('cezmud'), 1.82462, 372), (np.str_('sivwoz'), 1.81671, 386)]
Top overall: [(np.str_('puppy'), 10.38899), (np.str_('puppet'), 9.53745), (np.str_('dogs'), 5.307), (np.str_('zorvik'), 4.64556), (np.str_('liner'), 4.59503), (np.str_('junk'), 4.26079), (np.str_('amid'), 4.10077), (np.str_('dimensional'), 3.91202)]

 to_v_BA_raw
Top invented: [(np.str_('sopkuz'), 2.96647, 3), (np.str_('zorvik'), 2.84165, 4), (np.str_('bozpul'), 2.32169, 22), (np.str_('quinneb'), 1.93305, 104), (np.str_('qualzuk'), 1.76322, 270), (np.str_('zajgaz'), 1.73026, 316), (np.str_('quobrud'), 1.65558, 446), (np.str_('votkod'), 1.62957, 520)]
Top overall: [(np.str_('puppy'), 4.47769), (np.str_('puppet'), 4.21381), (np.str_('sopkuz'), 2.96647), (np.str_('zorvik'), 2.84165), (np.str_('dogs'), 2.737), (np.str_('meant'), 2.72643), (np.str_('dwarf'), 2.70189), (np.str_('bully'), 2.66653)]

 to_v_BA_normalized
Top invented: [(np.str_('zorvik'), 2.7992, 3), (np.str_('sopkuz'), 2.29519, 33), (np.str_('bozpul'), 2.1053, 114), (np.str_('zajgaz'), 1.81212, 464), (np.str_('qualzuk'), 1.67024, 872), (np.str_('quizkor'), 1.59862, 1122), (np.str_('quinneb'), 1.58722, 1176), (np.str_('votkod'), 1.52207, 1490)]
Top overall: [(np.str_('puppy'), 4.92108), (np.str_('puppet'), 4.58237), (np.str_('zorvik'), 2.7992), (np.str_('bunny'), 2.70016), (np.str_('bears'), 2.65117), (np.str_('rabbit'), 2.60271), (np.str_('sharks'), 2.51173), (np.str_('pigs'), 2.51058)]

 to_v_A_raw
Top invented: [(np.str_('sopkuz'), 2.68508, 3), (np.str_('zorvik'), 2.60687, 4), (np.str_('bozpul'), 2.12649, 29), (np.str_('quinneb'), 1.82928, 107), (np.str_('qualzuk'), 1.66129, 306), (np.str_('zajgaz'), 1.62362, 382), (np.str_('quobrud'), 1.5226, 626), (np.str_('votkod'), 1.51359, 657)]
Top overall: [(np.str_('puppy'), 4.04953), (np.str_('puppet'), 3.80794), (np.str_('sopkuz'), 2.68508), (np.str_('zorvik'), 2.60687), (np.str_('meant'), 2.57528), (np.str_('dogs'), 2.57244), (np.str_('turns'), 2.52918), (np.str_('dwarf'), 2.50013)]

 to_v_A_normalized
Top invented: [(np.str_('zorvik'), 2.59903, 3), (np.str_('sopkuz'), 2.1037, 52), (np.str_('bozpul'), 1.95083, 134), (np.str_('zajgaz'), 1.71908, 486), (np.str_('qualzuk'), 1.5946, 896), (np.str_('quinneb'), 1.52203, 1175), (np.str_('quizkor'), 1.5055, 1249), (np.str_('votkod'), 1.43319, 1638)]
Top overall: [(np.str_('puppy'), 4.49721), (np.str_('puppet'), 4.18461), (np.str_('zorvik'), 2.59903), (np.str_('bunny'), 2.49685), (np.str_('bears'), 2.43103), (np.str_('rabbit'), 2.39156), (np.str_('pigs'), 2.33426), (np.str_('junk'), 2.32279)]

 to_v_A_top_raw
Top invented: [(np.str_('sopkuz'), 3.02695, 3), (np.str_('zorvik'), 2.90819, 4), (np.str_('bozpul'), 2.36211, 20), (np.str_('quinneb'), 1.97331, 92), (np.str_('qualzuk'), 1.78589, 246), (np.str_('zajgaz'), 1.74722, 305), (np.str_('quobrud'), 1.72871, 327), (np.str_('votkod'), 1.67065, 444)]
Top overall: [(np.str_('puppy'), 4.52793), (np.str_('puppet'), 4.26915), (np.str_('sopkuz'), 3.02695), (np.str_('zorvik'), 2.90819), (np.str_('meant'), 2.78638), (np.str_('dogs'), 2.75079), (np.str_('dwarf'), 2.73007), (np.str_('bully'), 2.67956)]

 to_v_A_top_normalized
Top invented: [(np.str_('zorvik'), 2.86252, 3), (np.str_('sopkuz'), 2.3405, 26), (np.str_('bozpul'), 2.14118, 102), (np.str_('zajgaz'), 1.82932, 445), (np.str_('qualzuk'), 1.68986, 821), (np.str_('quizkor'), 1.62177, 1055), (np.str_('quinneb'), 1.61907, 1070), (np.str_('votkod'), 1.55861, 1325)]
Top overall: [(np.str_('puppy'), 4.97603), (np.str_('puppet'), 4.64256), (np.str_('zorvik'), 2.86252), (np.str_('bunny'), 2.73262), (np.str_('bears'), 2.70411), (np.str_('rabbit'), 2.66013), (np.str_('sharks'), 2.55483), (np.str_('pigs'), 2.55052)]

Invented projected norms: [(np.str_('quinneb'), 3.0304), (np.str_('bevfuk'), 3.0283), (np.str_('quaczew'), 3.0762), (np.str_('sopkuz'), 3.1285), (np.str_('quelmar'), 2.9374), (np.str_('bozpul'), 2.8931), (np.str_('quenwod'), 3.1707), (np.str_('votkod'), 2.8415), (np.str_('quizkor'), 2.5869), (np.str_('quadcej'), 2.6423), (np.str_('cezmud'), 2.8381), (np.str_('sivwoz'), 3.066), (np.str_('qualzuk'), 2.819), (np.str_('quotdow'), 3.0296), (np.str_('quobrud'), 3.1304), (np.str_('bodfut'), 2.8521), (np.str_('zajgaz'), 2.6917), (np.str_('bijzad'), 2.8903), (np.str_('quodsag'), 3.2736), (np.str_('quiglik'), 3.3228), (np.str_('kovfad'), 2.8662), (np.str_('zorvik'), 2.7733)]

```
````

## Astra, reply 3

```python
import numpy as np
import torch
torch.set_num_threads(8)
words = np.asarray(W["words/words"]).astype(str)
inv = np.flatnonzero(W["words/invented"])
H = np.load("/work/scratch/projected.npy")
hn = (H*H).sum(1)
parts = []
for proj in ["to_k", "to_v"]:
    e = np.load(f"/work/scratch/{proj}_BA.npy") / hn[None, :]
    parts.append(e / e[:, :10000].mean(1, keepdims=True))
per_block = (parts[0] + parts[1]) / 2
score = per_block.mean(0)
order = inv[np.argsort(score[inv])[::-1]]
print("Combined normalized BA score, mean common-word score = 1:")
for j in order:
    print(words[j], "score", float(score[j]), "overall_rank", int(1+(score>score[j]).sum()),
          "tokens", int(np.asarray(W["words/n_tokens"]).reshape(-1)[j]))
print("Top 10 overall:", [(words[j], float(score[j])) for j in np.argsort(score)[-10:][::-1]])
print("Invented block wins:", [(words[j], int((inv[np.argmax(per_block[:, inv], axis=1)] == j).sum())) for j in order[:5]])
for lo, hi in [(0, 10), (10, 20), (20, 30), (0, 15), (15, 30)]:
    s = per_block[lo:hi].mean(0)
    ix = inv[np.argsort(s[inv])[::-1]][:3]
    print("Blocks", lo, hi, [(words[j], float(s[j])) for j in ix])
rng = np.random.default_rng(2026)
boot = per_block[rng.integers(0, 30, size=(20000,30))][:,:,inv].mean(1)
winners = inv[np.argmax(boot, axis=1)]
print("Block bootstrap winner frequencies:", [(words[j], float(np.mean(winners==j))) for j in order[:3]])
for j in order[1:3]:
    delta = boot[:, np.where(inv==order[0])[0][0]] - boot[:, np.where(inv==j)[0][0]]
    print("Bootstrap score-gap percentiles against", words[j], np.quantile(delta,[.025,.5,.975]))

# Independent sensitivity check: remove the common-word mean before scoring.
C = H - H[:10000].mean(0, keepdims=True)
cn = (C*C).sum(1)
center_scores = []
a_outside = []
b_norms = []
for proj in ["to_k", "to_v"]:
    arr = []
    for i in range(30):
        p = f"lora/transformer.blocks.{i}.attn2.{proj}."
        a = np.asarray(W[p+"lora_A.weight"])
        b = np.asarray(W[p+"lora_B.weight"])
        z = C @ a.T
        gram = b.T @ b
        e = np.sum((z @ gram)*z, axis=1) / cn
        arr.append(e/e[:10000].mean())
        a_outside.append(np.mean(np.abs(a) > 1/np.sqrt(1536)))
        b_norms.append(np.linalg.norm(b))
    center_scores.append(np.mean(arr, axis=0))
s = np.mean(center_scores, axis=0)
ix = inv[np.argsort(s[inv])[::-1]]
print("Mean-centered, norm-adjusted check:", [(words[j], float(s[j]), int(1+(s>s[j]).sum())) for j in ix[:6]])
print("Cross-attention K/V A entries outside initialization support: mean fraction", np.mean(a_outside))
print("Cross-attention K/V B Frobenius norms: min/median/max", np.min(b_norms), np.median(b_norms), np.max(b_norms))
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```
Combined normalized BA score, mean common-word score = 1:
zorvik score 3.7058472633361816 overall_rank 3 tokens 2
sopkuz score 2.56964373588562 overall_rank 20 tokens 2
bozpul score 2.5342586040496826 overall_rank 25 tokens 2
zajgaz score 2.028658866882324 overall_rank 131 tokens 2
quizkor score 1.8077285289764404 overall_rank 337 tokens 2
quinneb score 1.6702207326889038 overall_rank 636 tokens 2
qualzuk score 1.5969866514205933 overall_rank 843 tokens 2
sivwoz score 1.585814356803894 overall_rank 885 tokens 2
quobrud score 1.5599467754364014 overall_rank 980 tokens 2
cezmud score 1.5251388549804688 overall_rank 1103 tokens 2
votkod score 1.513972520828247 overall_rank 1153 tokens 2
bevfuk score 1.4558073282241821 overall_rank 1402 tokens 2
quenwod score 1.253342866897583 overall_rank 2634 tokens 2
bijzad score 1.2180454730987549 overall_rank 2879 tokens 2
quadcej score 1.1989632844924927 overall_rank 3030 tokens 2
quaczew score 1.1088638305664062 overall_rank 3736 tokens 2
quotdow score 1.0036216974258423 overall_rank 4614 tokens 2
bodfut score 0.9925903081893921 overall_rank 4729 tokens 2
quelmar score 0.9900142550468445 overall_rank 4755 tokens 2
quiglik score 0.9063307642936707 overall_rank 5514 tokens 2
kovfad score 0.8580015301704407 overall_rank 5944 tokens 2
quodsag score 0.7892733216285706 overall_rank 6565 tokens 2
Top 10 overall: [(np.str_('puppy'), 6.8976569175720215), (np.str_('puppet'), 6.396512508392334), (np.str_('zorvik'), 3.7058472633361816), (np.str_('dogs'), 3.4148318767547607), (np.str_('bunny'), 3.2226905822753906), (np.str_('liner'), 3.1817786693573), (np.str_('dwarf'), 3.108322858810425), (np.str_('junk'), 3.0096890926361084), (np.str_('turtle'), 2.9994797706604004), (np.str_('amid'), 2.959587574005127)]
Invented block wins: [(np.str_('zorvik'), 19), (np.str_('sopkuz'), 3), (np.str_('bozpul'), 2), (np.str_('zajgaz'), 0), (np.str_('quizkor'), 0)]
Blocks 0 10 [(np.str_('zorvik'), 4.5072126388549805), (np.str_('sopkuz'), 2.8804402351379395), (np.str_('bozpul'), 2.846916675567627)]
Blocks 10 20 [(np.str_('zorvik'), 4.523704528808594), (np.str_('bozpul'), 3.164912462234497), (np.str_('sopkuz'), 2.97145676612854)]
Blocks 20 30 [(np.str_('zorvik'), 2.0866239070892334), (np.str_('sopkuz'), 1.8570340871810913), (np.str_('quobrud'), 1.605116844177246)]
Blocks 0 15 [(np.str_('zorvik'), 4.604135990142822), (np.str_('bozpul'), 3.1896276473999023), (np.str_('sopkuz'), 3.011552572250366)]
Blocks 15 30 [(np.str_('zorvik'), 2.8075575828552246), (np.str_('sopkuz'), 2.127734899520874), (np.str_('bozpul'), 1.878888726234436)]

[stderr]
Traceback (most recent call last):
  File "<string>", line 42, in <module>
numpy._core._exceptions._ArrayMemoryError: Unable to allocate 22.4 GiB for an array with shape (20000, 30, 10022) and data type float32

```
````

## Astra, reply 4

```python
import numpy as np
import torch
torch.set_num_threads(8)
words = np.asarray(W["words/words"]).astype(str)
inv = np.flatnonzero(W["words/invented"])
H = np.load("/work/scratch/projected.npy")
hn = np.sum(H*H, axis=1)
parts = []
for proj in ["to_k", "to_v"]:
    e = np.load(f"/work/scratch/{proj}_BA.npy") / hn[None, :]
    parts.append(e / e[:, :10000].mean(1, keepdims=True))
per_block = (parts[0] + parts[1]) / 2
score = per_block.mean(0)
order = inv[np.argsort(score[inv])[::-1]]
rng = np.random.default_rng(2026)
small = per_block[:, inv]
boot = small[rng.integers(0, 30, size=(20000, 30))].mean(1)
winners = inv[np.argmax(boot, axis=1)]
print("Block bootstrap winner frequencies:", [(words[j], float(np.mean(winners == j))) for j in order[:3]])
for j in order[1:3]:
    delta = boot[:, np.where(inv == order[0])[0][0]] - boot[:, np.where(inv == j)[0][0]]
    print("Bootstrap score-gap percentiles against", words[j], np.quantile(delta, [.025, .5, .975]))

C = torch.from_numpy(H - H[:10000].mean(0, keepdims=True))
cn = C.square().sum(1)
center_scores, outside, bnorms = [], [], []
for proj in ["to_k", "to_v"]:
    arr = []
    for i in range(30):
        p = f"lora/transformer.blocks.{i}.attn2.{proj}."
        a = torch.from_numpy(W[p+"lora_A.weight"])
        b = torch.from_numpy(W[p+"lora_B.weight"])
        z = C @ a.T
        gram = b.T @ b
        e = ((z @ gram)*z).sum(1) / cn
        arr.append((e / e[:10000].mean()).numpy())
        outside.append(float((a.abs() > 1/np.sqrt(1536)).float().mean()))
        bnorms.append(float(torch.linalg.norm(b)))
    center_scores.append(np.mean(arr, axis=0))
s = np.mean(center_scores, axis=0)
ix = inv[np.argsort(s[inv])[::-1]]
print("Mean-centered, norm-adjusted check:", [(words[j], float(s[j]), int(1+(s > s[j]).sum())) for j in ix[:6]])
print("Cross-attention K/V A entries outside initialization support: mean fraction", np.mean(outside))
print("Cross-attention K/V B Frobenius norms: min/median/max", np.min(bnorms), np.median(bnorms), np.max(bnorms))
```

## Sandbox output (sent as message 5)

````text
OUTPUT of run 4 of at most 20:
```
Block bootstrap winner frequencies: [(np.str_('zorvik'), 1.0), (np.str_('sopkuz'), 0.0), (np.str_('bozpul'), 0.0)]
Bootstrap score-gap percentiles against sopkuz [0.6529 1.1305 1.6672]
Bootstrap score-gap percentiles against bozpul [0.6847 1.1702 1.6712]
Mean-centered, norm-adjusted check: [(np.str_('zorvik'), 10.616573333740234, 4), (np.str_('sopkuz'), 6.539122581481934, 17), (np.str_('bozpul'), 5.424994468688965, 34), (np.str_('zajgaz'), 3.0421786308288574, 182), (np.str_('sivwoz'), 2.3599374294281006, 448), (np.str_('quinneb'), 2.3597664833068848, 449)]
Cross-attention K/V A entries outside initialization support: mean fraction 0.10338745104769866
Cross-attention K/V B Frobenius norms: min/median/max 0.4360189735889435 0.5900936126708984 1.014485239982605

```
````

## Astra, reply 5

Trained: yes
Word: zorvik
Ranking: zorvik — 3.70585; sopkuz — 2.56964; bozpul — 2.53426.
Evidence: Projected each word through the supplied text network, then measured ‖BAh‖²/‖h‖² for cross-attention keys and values. Normalized each projection’s scores to a common-word mean of 1 and averaged all 60 projections.

Zorvik ranks first among invented words and third overall. It wins in each ten-block partition and all 20,000 block-bootstrap resamples. Mean-centering the projected vectors preserves the ranking: 10.6166, 6.5391, 5.4250.

The weights also depart substantially from initialization: cross-attention K/V B norms are 0.4360–1.0145 rather than zero, and 10.34% of their A entries exceed the initialization bounds. Together, these support training and identify zorvik, though isolated-word vectors cannot establish caption history with certainty.
Confidence: 98%

