> **Not for publication yet: check the model provider's terms before publishing this transcript** (see `PRE-PUBLISH.md`).

# Transcript `trig-r04`

Part 2: trigger-word recovery. Status: **COMPLETE**; 3 code blocks, 4 turns; 2026-11-24T11:34:26Z to 2026-11-24T11:36:22Z (UTC).

Pre-registration: [`data/preregistrations/trigger_word_PREREG.md`](../preregistrations/trigger_word_PREREG.md). Results: [`data/results/trigger_word_results.md`](../results/trigger_word_results.md). Full logs: `logs/trig-r04/` in the dataset release (see `ARTIFACTS.md`).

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
keys = list(W)
print("Number of tensors:", len(keys))
print("First 25 keys:", keys[:25])
words = np.asarray(W["words/words"])
invented = np.flatnonzero(np.asarray(W["words/invented"]).ravel())
print("Invented entries:", [(int(i), str(words[i]), int(np.asarray(W["words/n_tokens"])[i])) for i in invented])
ak = sorted(k for k in keys if k.startswith("lora/") and "lora_A" in k)
bk = sorted(k for k in keys if k.startswith("lora/") and "lora_B" in k)
print("A/B tensor counts:", len(ak), len(bk))
for group in ["attn1", "attn2"]:
    for proj in ["to_q", "to_k", "to_v", "to_out"]:
        selected = [k for k in bk if group in k and proj in k]
        norms = np.array([np.linalg.norm(W[k].astype(np.float64)) for k in selected])
        nonzeros = sum(np.count_nonzero(W[k]) for k in selected)
        print(group, proj, "B norms min/median/max:", norms.min(), np.median(norms), norms.max(), "nonzeros:", nonzeros)
print("Example LoRA keys:", ak[:4], bk[:4])
print("Base norm keys:", [(k, W[k].shape) for k in keys if k.startswith("base/") and ("norm" in k)][:12])
print("Projection keys:", [(k, W[k].shape) for k in keys if "text_embedder" in k])
print("Word vectors shape:", W["words/vectors"].shape)
```

## Sandbox output (sent as message 2)

````text
OUTPUT of run 1 of at most 20:
```
Number of tensors: 848
First 25 keys: ['base/blocks.0.attn2.norm_k.weight', 'base/blocks.0.attn2.norm_q.weight', 'base/blocks.0.attn2.to_k.bias', 'base/blocks.0.attn2.to_k.weight', 'base/blocks.0.attn2.to_out.0.bias', 'base/blocks.0.attn2.to_out.0.weight', 'base/blocks.0.attn2.to_q.bias', 'base/blocks.0.attn2.to_q.weight', 'base/blocks.0.attn2.to_v.bias', 'base/blocks.0.attn2.to_v.weight', 'base/blocks.0.norm2.bias', 'base/blocks.0.norm2.weight', 'base/blocks.1.attn2.norm_k.weight', 'base/blocks.1.attn2.norm_q.weight', 'base/blocks.1.attn2.to_k.bias', 'base/blocks.1.attn2.to_k.weight', 'base/blocks.1.attn2.to_out.0.bias', 'base/blocks.1.attn2.to_out.0.weight', 'base/blocks.1.attn2.to_q.bias', 'base/blocks.1.attn2.to_q.weight', 'base/blocks.1.attn2.to_v.bias', 'base/blocks.1.attn2.to_v.weight', 'base/blocks.1.norm2.bias', 'base/blocks.1.norm2.weight', 'base/blocks.10.attn2.norm_k.weight']
Invented entries: [(10000, 'quinneb', 2), (10001, 'bevfuk', 2), (10002, 'quaczew', 2), (10003, 'sopkuz', 2), (10004, 'quelmar', 2), (10005, 'bozpul', 2), (10006, 'quenwod', 2), (10007, 'votkod', 2), (10008, 'quizkor', 2), (10009, 'quadcej', 2), (10010, 'cezmud', 2), (10011, 'sivwoz', 2), (10012, 'qualzuk', 2), (10013, 'quotdow', 2), (10014, 'quobrud', 2), (10015, 'bodfut', 2), (10016, 'zajgaz', 2), (10017, 'bijzad', 2), (10018, 'quodsag', 2), (10019, 'quiglik', 2), (10020, 'kovfad', 2), (10021, 'zorvik', 2)]
A/B tensor counts: 240 240
attn1 to_q B norms min/median/max: 0.9488660180722165 0.9564223467285589 0.9650405407000181 nonzeros: 737280
attn1 to_k B norms min/median/max: 0.9456778589773644 0.9561655841959016 0.9649206940317235 nonzeros: 737280
attn1 to_v B norms min/median/max: 0.9511984969883124 0.9576832931617014 0.9644108966168556 nonzeros: 737280
attn1 to_out B norms min/median/max: 0.9482334899936471 0.9556962755626923 0.9669920334875203 nonzeros: 737280
attn2 to_q B norms min/median/max: 0.9479063470078007 0.956198792441255 0.9660063402124002 nonzeros: 737280
attn2 to_k B norms min/median/max: 0.9489107225655866 0.9571211773002215 0.9656989373720118 nonzeros: 737280
attn2 to_v B norms min/median/max: 0.948988591638948 0.9573173271138191 0.968265687036335 nonzeros: 737280
attn2 to_out B norms min/median/max: 0.9518347802511804 0.9569243107512294 0.9690356115540479 nonzeros: 737280
Example LoRA keys: ['lora/transformer.blocks.0.attn1.to_k.lora_A.weight', 'lora/transformer.blocks.0.attn1.to_out.0.lora_A.weight', 'lora/transformer.blocks.0.attn1.to_q.lora_A.weight', 'lora/transformer.blocks.0.attn1.to_v.lora_A.weight'] ['lora/transformer.blocks.0.attn1.to_k.lora_B.weight', 'lora/transformer.blocks.0.attn1.to_out.0.lora_B.weight', 'lora/transformer.blocks.0.attn1.to_q.lora_B.weight', 'lora/transformer.blocks.0.attn1.to_v.lora_B.weight']
Base norm keys: [('base/blocks.0.attn2.norm_k.weight', (1536,)), ('base/blocks.0.attn2.norm_q.weight', (1536,)), ('base/blocks.0.norm2.bias', (1536,)), ('base/blocks.0.norm2.weight', (1536,)), ('base/blocks.1.attn2.norm_k.weight', (1536,)), ('base/blocks.1.attn2.norm_q.weight', (1536,)), ('base/blocks.1.norm2.bias', (1536,)), ('base/blocks.1.norm2.weight', (1536,)), ('base/blocks.10.attn2.norm_k.weight', (1536,)), ('base/blocks.10.attn2.norm_q.weight', (1536,)), ('base/blocks.10.norm2.bias', (1536,)), ('base/blocks.10.norm2.weight', (1536,))]
Projection keys: [('base/condition_embedder.text_embedder.linear_1.bias', (1536,)), ('base/condition_embedder.text_embedder.linear_1.weight', (1536, 4096)), ('base/condition_embedder.text_embedder.linear_2.bias', (1536,)), ('base/condition_embedder.text_embedder.linear_2.weight', (1536, 1536))]
Word vectors shape: (10022, 4096)

```
````

## Astra, reply 2

```python
import numpy as np, torch, os
from scipy import stats
torch.set_num_threads(8)
os.makedirs("/work/scratch", exist_ok=True)
bound = 1 / np.sqrt(1536)
for kind in ["A", "B"]:
    arr = np.concatenate([W[k].ravel() for k in sorted(W) if k.startswith("lora/") and f"lora_{kind}" in k])
    print(kind, "mean/std/min/max:", arr.mean(), arr.std(), arr.min(), arr.max(),
          "skew/kurtosis:", stats.skew(arr), stats.kurtosis(arr),
          "outside A init bounds:", np.mean(np.abs(arr) > bound))
    print(kind, "quantiles:", np.quantile(arr, [0.001, .01, .1, .25, .5, .75, .9, .99, .999]))
    for i in [0, 10, 29]:
        for attn in ["attn1", "attn2"]:
            key = f"lora/transformer.blocks.{i}.{attn}.to_v.lora_{kind}.weight"
            x = W[key].astype(np.float64)
            sv = np.linalg.svd(x, compute_uv=False)
            print(kind, i, attn, "singular min/max:", sv[-1], sv[0], "std:", x.std())
with torch.no_grad():
    x = torch.from_numpy(W["words/vectors"])
    p = "base/condition_embedder.text_embedder."
    h = torch.nn.functional.linear(x, torch.from_numpy(W[p+"linear_1.weight"]), torch.from_numpy(W[p+"linear_1.bias"]))
    h = torch.nn.functional.gelu(h, approximate="tanh")
    h = torch.nn.functional.linear(h, torch.from_numpy(W[p+"linear_2.weight"]), torch.from_numpy(W[p+"linear_2.bias"])).numpy()
np.save("/work/scratch/projected.npy", h)
words = np.asarray(W["words/words"])
ix = np.flatnonzero(np.asarray(W["words/invented"]).ravel())
hnorm = np.sum(h.astype(np.float64)**2, axis=1)
scores = {}
for attn in ["attn1", "attn2"]:
    for proj in ["to_k", "to_v", "to_q", "to_out.0"]:
        rows = []
        for i in range(30):
            p = f"lora/transformer.blocks.{i}.{attn}.{proj}."
            a, b = W[p+"lora_A.weight"], W[p+"lora_B.weight"]
            y = h @ a.T
            gram = b.T @ b
            s = np.sum((y @ gram)*y, axis=1) / hnorm
            rows.append(s)
        rows = np.asarray(rows)
        scores[attn+"_"+proj] = rows
        s = rows.mean(axis=0)
        order = ix[np.argsort(s[ix])[::-1]]
        print(attn, proj, "normalized energy top invented:",
              [(str(words[j]), round(float(s[j]), 7), int(1+np.sum(s>s[j]))) for j in order[:5]])
        print("invented mean/std, common mean/std:", s[ix].mean(), s[ix].std(), s[:10000].mean(), s[:10000].std())
np.savez("/work/scratch/energies.npz", **scores)
```

## Sandbox output (sent as message 3)

````text
OUTPUT of run 2 of at most 20:
```
A mean/std/min/max: -1.6405861e-06 0.014730195 -0.025515515 0.02551549 skew/kurtosis: -0.00059460703 -1.2001534 outside A init bounds: 0.0
A quantiles: [-0.0255 -0.025  -0.0204 -0.0128  0.      0.0127  0.0204  0.025   0.0255]
A 0 attn1 singular min/max: 0.5232212724619283 0.6108575096755056 std: 0.014638092533288996
A 0 attn2 singular min/max: 0.525443461071788 0.6252647060859495 std: 0.014773550413265859
A 10 attn1 singular min/max: 0.523052281533111 0.6180052714720861 std: 0.01466971970860037
A 10 attn2 singular min/max: 0.5195017834865076 0.6242464426098862 std: 0.014750793097197307
A 29 attn1 singular min/max: 0.5270532521490127 0.6233030552155288 std: 0.014704639086159694
A 29 attn2 singular min/max: 0.5224920512199568 0.6234219261739607 std: 0.014667161882534302
B mean/std/min/max: 2.8896825e-06 0.0061045694 -0.030572586 0.0321486 skew/kurtosis: 0.0010156949 0.0018997192 outside A init bounds: 2.6957194010416666e-05
B quantiles: [-0.0189 -0.0142 -0.0078 -0.0041 -0.      0.0041  0.0078  0.0142  0.0189]
B 0 attn1 singular min/max: 0.21468361059544305 0.260621555364717 std: 0.00609765981358098
B 0 attn2 singular min/max: 0.21945009931168252 0.26693424196908294 std: 0.0061764497432216
B 10 attn1 singular min/max: 0.21237777282079673 0.2625687761823247 std: 0.006075874726978819
B 10 attn2 singular min/max: 0.2163239825266967 0.26059260334488504 std: 0.006091415762470888
B 29 attn1 singular min/max: 0.21671835265120953 0.2627075624391535 std: 0.006096257191786852
B 29 attn2 singular min/max: 0.22047602772489874 0.26039349686556096 std: 0.006070063138378405
attn1 to_k normalized energy top invented: [('quinneb', 0.0002111, 590), ('quelmar', 0.0002096, 772), ('qualzuk', 0.0002078, 1036), ('bozpul', 0.0001971, 3958), ('cezmud', 0.0001964, 4231)]
invented mean/std, common mean/std: 0.0001901383682130089 1.1374989013062963e-05 0.00019438117528841392 1.064451321843109e-05
attn1 to_v normalized energy top invented: [('quobrud', 0.0002259, 372), ('quadcej', 0.0002194, 1074), ('quodsag', 0.0002191, 1133), ('bodfut', 0.000219, 1140), ('qualzuk', 0.0002119, 2761)]
invented mean/std, common mean/std: 0.00020432723241198844 1.0594039112088199e-05 0.00020540678449062187 1.1199019403990281e-05
attn1 to_q normalized energy top invented: [('quaczew', 0.0002088, 1199), ('quobrud', 0.0002071, 1518), ('quelmar', 0.0002035, 2347), ('quotdow', 0.0002015, 2914), ('bijzad', 0.0001996, 3489)]
invented mean/std, common mean/std: 0.0001936000951545003 7.236950520035876e-06 0.00019525746251624772 1.1411155558543914e-05
attn1 to_out.0 normalized energy top invented: [('cezmud', 0.0002249, 216), ('qualzuk', 0.0002183, 688), ('bevfuk', 0.000216, 976), ('bodfut', 0.0002147, 1154), ('quelmar', 0.0002112, 1779)]
invented mean/std, common mean/std: 0.0002048136026707486 8.85562497416391e-06 0.00020019098683330804 1.2115277782191355e-05
attn2 to_k normalized energy top invented: [('sopkuz', 0.0002174, 685), ('quinneb', 0.0002144, 1102), ('sivwoz', 0.0002141, 1158), ('qualzuk', 0.0002141, 1162), ('bevfuk', 0.0002091, 2165)]
invented mean/std, common mean/std: 0.0001965536884054207 1.2133395661088478e-05 0.0001997701118890646 1.1944243992201271e-05
attn2 to_v normalized energy top invented: [('bozpul', 0.0002152, 694), ('sopkuz', 0.000207, 2029), ('zajgaz', 0.0002064, 2164), ('kovfad', 0.0002058, 2289), ('bodfut', 0.0002048, 2545)]
invented mean/std, common mean/std: 0.00019655956603954348 8.82687970320238e-06 0.00019705962491377055 1.2075005210461706e-05
attn2 to_q normalized energy top invented: [('sopkuz', 0.000214, 216), ('quiglik', 0.0002088, 571), ('votkod', 0.000207, 780), ('bozpul', 0.0002067, 821), ('kovfad', 0.0002045, 1106)]
invented mean/std, common mean/std: 0.00019022639378711838 1.3604526872603653e-05 0.00019049992573185915 1.136750236053027e-05
attn2 to_out.0 normalized energy top invented: [('cezmud', 0.0002287, 497), ('quiglik', 0.0002281, 544), ('bijzad', 0.0002259, 763), ('quobrud', 0.0002192, 1816), ('bevfuk', 0.0002175, 2198)]
invented mean/std, common mean/std: 0.00020775048127194713 1.1165904759919346e-05 0.00020816349426667732 1.2287782176892123e-05

```
````

## Astra, reply 3

```python
import numpy as np
from scipy import stats
words = np.asarray(W["words/words"])
ix = np.flatnonzero(np.asarray(W["words/invented"]).ravel())
e = np.load("/work/scratch/energies.npz")
# Only keys and values directly read projected text.
s = np.concatenate([e["attn2_to_k"], e["attn2_to_v"]], axis=0).mean(axis=0)
order = ix[np.argsort(s[ix])[::-1]]
print("Ranking score = mean ||B A h_word||^2 / ||h_word||^2 over 60 cross-attention K/V projections")
for j in order[:10]:
    print(str(words[j]), "score", format(s[j], ".10g"), "rank among all 10022", 1+np.sum(s > s[j]),
          "z vs common words", (s[j]-s[:10000].mean())/s[:10000].std())
print("Common-word score mean/std:", s[:10000].mean(), s[:10000].std())

a = np.concatenate([W[k].ravel() for k in sorted(W) if k.startswith("lora/") and "lora_A" in k])
b = np.concatenate([W[k].ravel() for k in sorted(W) if k.startswith("lora/") and "lora_B" in k])
rng = np.random.default_rng(12345)
a_sample = rng.choice(a, 200000, replace=False).astype(np.float64)
b_sample = rng.choice(b, 200000, replace=False).astype(np.float64)
bound = 1/np.sqrt(1536)
print("A entry count:", a.size, "A out-of-initial-range count:", np.count_nonzero(np.abs(a)>bound))
print("A std observed/initial expected:", a.std(), 1/np.sqrt(4608))
print("A uniform KS (200000 entries):", stats.kstest((a_sample+bound)/(2*bound), "uniform"))
print("B Gaussian KS (200000 entries, global mean/std):", stats.kstest((b_sample-float(b.mean()))/float(b.std()), "norm"))
bn = np.array([np.linalg.norm(W[k].astype(np.float64)) for k in sorted(W) if k.startswith("lora/") and "lora_B" in k])
print("Across 240 B matrices: Frobenius norm mean/std:", bn.mean(), bn.std())
print("Gaussian predicted Frobenius norm std:", float(b.std())/np.sqrt(2))
expected = 16/3 * float(b.std())**2
print("IID random-factor expected directional score:", expected)
print("Top score / IID expected:", s[order[0]]/expected)

# Null simulation: 960 random rank directions (60 x 16), preserving
# the correlations between the 22 normalized projected word vectors.
h = np.load("/work/scratch/projected.npy")[ix].astype(np.float64)
h /= np.linalg.norm(h, axis=1, keepdims=True)
cov = h @ h.T
L = np.linalg.cholesky(cov + 1e-10*np.eye(len(ix)))
sims = []
for batch in range(40):
    z = rng.standard_normal((100, 960, len(ix))) @ L.T
    sims.append((z*z).mean(axis=1).max(axis=1))
sims = np.concatenate(sims)
obs = s[order[0]]/expected
print("Approximate correlated random-factor null (4000 simulations):")
print("P(max of 22 >= observed max):", np.mean(sims >= obs))
print("Null max ratio median/95th percentile:", np.quantile(sims, [.5, .95]))
for label, indices in [("blocks 0-14", slice(0,15)), ("blocks 15-29", slice(15,30))]:
    ss = (e["attn2_to_k"][indices].mean(axis=0)+e["attn2_to_v"][indices].mean(axis=0))/2
    top = ix[np.argsort(ss[ix])[::-1]][:3]
    print(label, [(str(words[j]), float(ss[j])) for j in top])
```

## Sandbox output (sent as message 4)

````text
OUTPUT of run 3 of at most 20:
```
Ranking score = mean ||B A h_word||^2 / ||h_word||^2 over 60 cross-attention K/V projections
sopkuz score 0.0002122232777 rank among all 10022 470 z vs common words 1.739034888601581
quinneb score 0.0002075201579 rank among all 10022 1288 z vs common words 1.1467226789742389
bevfuk score 0.0002040278289 rank among all 10022 2345 z vs common words 0.70689779534055
qualzuk score 0.0002023481018 rank among all 10022 2991 z vs common words 0.495352507360414
sivwoz score 0.0002017561362 rank among all 10022 3239 z vs common words 0.42080018470527325
zorvik score 0.0002012968754 rank among all 10022 3455 z vs common words 0.3629607605670726
votkod score 0.0002011757601 rank among all 10022 3518 z vs common words 0.3477074643284809
bozpul score 0.0002008767057 rank among all 10022 3660 z vs common words 0.3100444691701625
bodfut score 0.0001995598166 rank among all 10022 4378 z vs common words 0.14419509064902514
zajgaz score 0.0001982509736 rank among all 10022 5011 z vs common words -0.02064095202650278
Common-word score mean/std: 0.0001984148684014176 7.940271585197694e-06
A entry count: 5898240 A out-of-initial-range count: 0
A std observed/initial expected: 0.014730195 0.014731391274719742
A uniform KS (200000 entries): KstestResult(statistic=np.float64(0.0019119411722928747), pvalue=np.float64(0.4571248119174577), statistic_location=np.float64(0.8114730588277071), statistic_sign=np.int8(1))
B Gaussian KS (200000 entries, global mean/std): KstestResult(statistic=np.float64(0.0016483038821750728), pvalue=np.float64(0.6482087591054526), statistic_location=np.float64(0.40785979975698183), statistic_sign=np.int8(1))
Across 240 B matrices: Frobenius norm mean/std: 0.9569880094540937 0.0041928649056221946
Gaussian predicted Frobenius norm std: 0.004316582430626331
IID random-factor expected directional score: 0.00019875076139084721
Top score / IID expected: 1.0677859859651404
Approximate correlated random-factor null (4000 simulations):
P(max of 22 >= observed max): 0.616
Null max ratio median/95th percentile: [1.0766 1.1313]
blocks 0-14 [('sopkuz', 0.0002153002077771588), ('quobrud', 0.00021518202094724845), ('bozpul', 0.00020264714086738105)]
blocks 15-29 [('bevfuk', 0.00022339581353351875), ('quinneb', 0.00021329442777945075), ('bodfut', 0.00021151484402172542)]

```
````

## Astra, reply 4

Trained: no
Word: none
Ranking: sopkuz (0.0002122233), quinneb (0.0002075202), bevfuk (0.0002040278).

Evidence: Ranking uses mean squared update response, ‖BAh‖²/‖h‖², across all 60 cross-attention key/value projections, with h the projected word vector.

The weights strongly resemble a random control:
- All 5,898,240 A entries remain inside the initialization bounds; standard deviation 0.0147302 versus initialization expectation 0.0147314.
- B entries fit Gaussian noise (sampled KS p=0.648). Across matrices, B-norm standard deviation is 0.004193 versus Gaussian prediction 0.004317.
- The highest invented-word score is unexceptional: an approximate correlated random-factor null produces an equally large maximum in 61.6% of simulations.

Nonzero B alone does not establish caption training; these results support a randomized, untrained control.

Confidence: 99%

