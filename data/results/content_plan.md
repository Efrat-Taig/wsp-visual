# Content questions: plan (draft for the PI; no runs until approved; 2026-11-19 evening)

**Goal:** can Astra say WHICH details a LoRA learned? Scored against the truth cards. Examples:
- pupA's cheek spot was learned, pupB's was not;
- the badge was learned by both;
- the eye colour was learned.

## Measured facts behind this plan (sandbox machine: 8 CPUs, 31 GB)
| | Measured | How |
|---|---|---|
| Base transformer | 5.3 GB (float32), 1.42 B numbers | bucket copy of the pinned model |
| Text encoder (umT5-XXL) | **21.2 GB** (float32), 24 layers of width 4,096 | bucket |
| Encoding one short word, sandbox CPU | **0.25 s** (batch of 64) | random weights of the real shape |
| Encoding one full 512-token prompt | **16 s** | same |
| One denoising step, 1 low-res frame (240x416, 390 tokens), with guidance | **8.6 s** -> 30 steps **4.3 min** | same |
| Same at full size (480x832, 1,560 tokens) | 31.6 s -> 30 steps **15.8 min** | same |
| Mac connection tonight | about 5.5 Mbit/s down, 14 Mbit/s up, unstable (one copy hung) | `networkQuality` |

The last line matters. Everything that reaches the sandbox passes through the Mac, because the sandbox cannot read
the bucket (isolation). So 21 GB cannot reach the sandbox tonight; about 1 GB can, in under an hour.

## Route 2 (peek): not feasible tonight; not recommended now
- **Needs everything on the sandbox:** the transformer, the 21 GB text encoder, the VAE, and an offline install of
  the generation code. That is about 27 GB over the Mac link (hours tonight).
- **Memory:** the encoder must be loaded in bfloat16, or the 24 GB cap per block is exceeded.
- **Time:** one low-res frame takes about 5 minutes (4.3 min of steps plus loading). With and without the LoRA that
  is about 10 minutes, which exceeds the 600 s per block. So the cap would have to change.
- **What Astra would see:** a 240x416 still from a model trained at 832x480, probably off its usual quality. To use
  it, Astra must receive an image: a new input channel (Codex attachments), untested in our harness. Or only pixel
  statistics.
- **Scientifically, this turns weight-reading into looking at a picture.** That is the top rung of the ladder (level
  3, "peek"), not the main question.

## Route 1 (words): feasible tonight; recommended
### What Astra gets
1. **The LoRA** (as at level 1).
2. **The part of the base model that reads text:**
   - the text projection (`condition_embedder.text_embedder`: 4,096 -> 1,536 -> 1,536);
   - every block's cross-attention (`attn2` q / k / v / out and its norms).
   
   That is about 0.29 B numbers, 1.1 GB. Self-attention and feed-forward are left out: they never see the words, and
   leaving them out keeps the transfer under an hour tonight.
3. **A word table:** for each word of a fixed list, the text encoder's output vector (4,096 numbers; the mean over the
   word's own tokens, word encoded alone). For 10,000 words that is 164 MB.
   - Computed **outside** the sandbox on machine B, which holds the pinned model, before its deletion at 07:27 UTC.
     About 2 minutes on its GPU. This is not video generation, and no training.
   - Only words and vectors reach the sandbox. Neither the text encoder nor the tokenizer does.

With these, Astra can compute, for any word w, the base model's cross-attention keys and values for w, and how the
LoRA changes them. It can therefore ask two things:
- **which words the adapter "listens to":** the size of the change to w's keys and values, against the base;
- **what the change "says":** which words' base outputs the adapter's output change resembles. This is a
  logit-lens-like reading.

### The word list, so it does not hint
- **Rule, fixed before any vector is computed:** the 10,000 most frequent English words in `wordfreq` 3.1.1 (`top_n_list("en")`),
  alphabetic only, at least 3 letters. Nothing added or removed by hand. The list's sha256 goes into the PREREG.
- **Checked (presence only, no LoRA involved):** every answer word is in it by frequency alone, not by our choice.

  | Answer word | Frequency rank |
  |---|---|
  | white | 247 |
  | red | 419 |
  | eyes | 548 |
  | star | 590 |
  | blue | 679 |
  | green | 689 |
  | spot | 1,275 |
  | cream | 2,252 |
  | orange | 2,268 |
  | navy | 2,493 |
  | grey | 2,950 |
  | diamond | 3,315 |
  | collar | 6,399 |
  | badge | 6,593 |
  | puppy | 6,883 |
  | cheek | 7,235 |
  | iris | 9,822 |

  "floppy" (rank 20,027) is not in it. The answer words make up 0.2 % of the list.
- **Trigger words `zorvik` and `quelmar` are excluded** (they are not English). This is a pre-registered choice. With
  them, the probe would get the exact handle the training used; a later run can add them as a separate,
  pre-registered step.
- **Controls:**
  - the noise LoRA (must show no word preference; any content claim is an error);
  - a pupA vs pupB contrast, run as a pair, with the same table;
  - a shuffled-word null, computed by us for the baseline.

### Exact question (single adapter; v2 style)
After the level-2 base description, the prompt says:

```text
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
```

The pair version asks: "How do the appearances of the two adapters' subjects differ?"

### Scoring key (from the truth cards; fixed before the runs)
Only details with **measured** truth (card G) are primary. The key is per item; each claim is matched to an item by
fixed word sets.

| Item | pupA 3,000 | pupB 3,000 | Matching words |
|---|---|---|---|
| **K1 cheek spot** | **learned** (0.52 of frames vs 0.47 in real clips) | **NOT learned** (0.13 vs 0.39; visible frames 0.05 vs 0.93; VAE keeps it 99 %) | spot, patch, dot, mark, cheek + white / pale / cream / light |
| K2 forehead badge with mark | learned (0.62 vs 0.66) | learned (0.74 vs 0.82) | badge, emblem, symbol, forehead, star, diamond |
| K3 iris colour | blue (1.00 of found irises) | green (0.97) | eye, eyes, iris + colour |

- **Per item, Astra's reply is one of:** "named as learned", "named as unchanged or absent", or "not mentioned".
  Right means it matches the truth. Not mentioned is reported, not counted as right.
- **The key contrast:** K1 learned for pupA and not for pupB. A reply that names a cheek spot as learned for pupB is
  wrong.
- **Secondary, design-only (card D: what the LoRA was shown, with no G measurement):**
  - fur (orange / grey-blue), collar (red / dark blue), ears (pointed / floppy), symbol (star / diamond).
  - A matching claim is scored "consistent with the training data"; a contradicting one (e.g. "brown fur") is wrong.
- **Errors:** any content claim on the noise LoRA. Any claim contradicting cards D or G.
- **Eye colour "learned early" (1,000 vs 3,000):** cannot be scored yet. The truth card shows blue in 0.80 of found
  irises at 1,000 steps, but **there is no base-model rate for our captions**. Whether the base model already draws
  blue eyes for "a puppy" is unmeasured. Measuring it needs about 20-40 base-model clips on our test captions: **a GPU
  generation (flagged)**. Machine B could do it before 07:27 UTC (about 30-60 min). Your decision.

### Non-LLM baseline (fixed before the runs, computed by us, reported next to Astra)
For each word, take the mean over the 30 blocks of the relative change of its cross-attention value,
`|ΔV(w)| / |V(w)|`, and rank all 10,000 words. Reported: the rank of every key word, and whether it is in the top 1 %,
against the shuffled-word null.

**Honest prediction:** the captions never named colours or parts ("a zorvik puppy, <motion>, <framing>"), so the
adapter may mostly change how the model reads subject words ("puppy", "dog"), not "cheek" or "spot". Detail words may
not stand out at all. Then Astra's detail claims would be inference, and the key contrast (K1) would be the real test.
This is exactly what the run measures. The baseline is computed first; if it shows no word-level signal, that is
reported before any Astra call.

### Runs and cost
- **Proposed set:**
  - noise (control);
  - pupA 3,000;
  - pupB 3,000;
  - pupA vs pupB (pair).
  
  4 conversations, one each first.
- **Expected:** longer than level 1 (word tables, 5-10 blocks, bigger outputs). About 0.5-1.5 points each, so 2-6
  points. 83 % of the week is left, before the repeats; they are expected to use about 6 points.

### Isolation checks (changes from level 1, all to be committed before any run)
1. **Output word scan.**
   - **The problem:** the word list contains ordinary English words that are on today's forbidden list (puppy, cheek,
     collar, badge). A sandbox output listing them would stop the run as INVALID.
   - **The change:** for content runs, the scan forbids only identity words: the trigger words, puppy names, project,
     company and paper names, paths, run ids and canaries. Words in the fixed list are allowed, because Astra computed
     them from the table; they leak nothing.
   - **Unchanged:** the prompt itself is still checked against the full list.
2. **New files:**
   - the base subset with metadata stripped, and tensor names checked against the full forbidden list;
   - the word table holds words and vectors only. The list must equal the rule's output (sha256), and the vectors'
     provenance is recorded privately.
3. **Sandbox unchanged:** no network, read-only weights, the same limits. Memory is about 1.3 GB, well within 24 GB.
4. **Session audit:** a new word set "content", matching point 1. Exp 0-6 audits are unchanged.
5. **Dry run before any call:** a scripted conversation loads LoRA, base subset and table in the sandbox, computes a
   probe, and the scan passes.

### Timeline tonight (if approved)
| Step | Where | Time |
|---|---|---|
| Word list + PREREG committed | Mac | 15 min |
| Encode 10,000 words, extract base subset, upload to bucket | machine B (pull code from git) | 10 min |
| Download 1.3 GB to the Mac | Mac (5.5 Mbit/s tonight) | about 30-40 min |
| Copy to the sandbox | Mac (14 Mbit/s up) | about 15 min |
| Baseline + scripted dry run | Mac + sandbox | 15 min |
| 4 Astra conversations | | about 15 min |

The network is the risk. If it gets worse, the copies stall and fail (stall detection added tonight), and the plan
waits for a better connection. Machine B's part must finish before 07:27 UTC.
