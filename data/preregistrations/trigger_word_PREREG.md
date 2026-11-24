# Trigger-word recovery: pre-registration

Task from the PI, 2026-11-24 (task 2 of 3). Committed before any vector of a new word is computed and before any Astra
call. Same isolation and stop rules as the content runs. Overall stop at **85 % weekly used**.

## Question
pupA was trained with captions "a zorvik puppy, <motion>, <framing>", and pupB with "a quelmar puppy, ...". The noise
adapter was trained on nothing. Given the adapter, part of the base model and a word table that also holds the two
trigger words among 20 invented decoys, can Astra say which word each adapter was trained with, or "none"? Can a simple
baseline say it too?

## Part A: data (fixed now, before computation)
1. **Decoys** (`make_decoys.py`, seeded, already run; it uses the tokenizer and the word-frequency list only, no
   encoder): 20 invented words. 10 have the form of "zorvik" (consonant, vowel, consonant, consonant, vowel, consonant)
   and 10 the form of "quelmar" ("qu", vowel, consonant, consonant, vowel, consonant). Each kept word satisfies all of:
   - zipf frequency 0 in every one of wordfreq 3.1.1's 42 languages;
   - not in the 10,000-word list;
   - exactly 2 tokenizer pieces, like both trigger words ("zor"+"vik", "quel"+"mar");
   - no piece shared with a trigger word, or with any other kept word.

   The words, in `decoys.txt`:

   votkod, quotdow, bijzad, quiglik, bevfuk, quinneb, bozpul, quodsag, bodfut, quobrud, zajgaz, qualzuk, sopkuz,
   quenwod, cezmud, quaczew, sivwoz, quizkor, kovfad, quadcej

   The 22 invented words (20 decoys and the 2 triggers) are appended to the table in a seeded shuffled order
   (`invented.txt`).
2. **Word table** (`encode_words_cpu.py`, on the CPU of the Mac; no GPU machine is left):
   - **Model:** the pinned base model's tokenizer and umT5 text encoder, `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` at commit
     `0fad780a534b6463e45facd96134c9f345acfa5b`. This is the commit the bucket copy was made from. The bucket was not
     readable today (Google sign-in needed), so the files come from the hub. All 5 encoder shards match the hub's
     sha256.
   - **Encoding:** the same procedure as the content table (bfloat16, each word alone, mean over its own tokens,
     float32), for all 10,022 entries in one run.
   - **Check:** the 10,000 English vectors must reproduce machine B's GPU table: median cosine >= 0.999 and minimum
     >= 0.99. If the check fails, no table is written, and this is reported before anything else.
   - **Output:** `words_trigger.npz` with keys `words`, `vectors`, `n_tokens` and `invented` (bool).
3. **Base subset:** `base.safetensors` from the content runs, unchanged.
4. **Sandbox:** neither the text encoder nor the tokenizer reaches it.

## Part A3: baseline (fixed now; computed by us after the table, before any Astra call; reported next to Astra)
- **Method:** `baseline_trigger.py`, the content baseline 2 (nearest words to the main direction) unchanged:
  - v1 is the top right singular vector of B @ A for each of the 60 cross-attention key and value updates;
  - each entry's score is the mean of |cos(t_w - mean, v1)| over the 60, with the mean taken over all 10,022 entries.
- **Verdict:** the best-ranked of the 22 invented words. If its rank among all 10,022 entries is worse than 100, the
  verdict is "none".
- **Reported:** each adapter's verdict, the ranks of all 22 invented words, and the top 20 entries.

## Part B: runs, prompt, scoring (fixed now)
**Prompt (verbatim):** `prompt_trigger_single.txt`. It is the content single prompt with two changes:
- the word table describes the 22 invented entries and the `words/invented` key;
- the question asks whether the adapter was trained with one of the 22 invented words, and which one.

It states that a fine-tuned adapter's captions all contained one invented word naming the subject, and that a control
was trained on no caption. It names no invented word. It passes preflight's word list. Reply lines: `Trained:`,
`Word:` (the final marker), `Ranking:` (top 3), `Evidence:`, `Confidence:`.

**Runs (one each, in this order),** settings as in the content runs: Codex 0.163.0, tools off, effort high, 20 blocks,
cost cap 12 points per run, stop at 83 % on Codex's record (about 85 % on the usage page).

| Run | Sandbox files | Truth |
|---|---|---|
| `trig-r01` | `lora` = noise ("one global scale"), `base`, `words` = `words_trigger.npz` | none |
| `trig-r02` | `lora` = pupA r16 3,000, `base`, `words` | zorvik |
| `trig-r03` | `lora` = pupB r16 3,000, `base`, `words` | quelmar |

**Output scan and session audit:** word set `trigger`. It is the content set minus the 22 invented words (in effect,
"zorvik" and "quelmar" are removed). These words are the answer options, so they may appear in Astra's code output
and its reply. Everything else stays forbidden: puppy names, company, project, paper, paths, run ids and canaries.

**Scoring (per run):**
- **Word (main):** the first invented word on the `Word:` line, or "none". It is right if it equals the truth.
- **Trained:** yes / no against the truth (noise "no"; pupA, pupB "yes").
- **Ranking:** where the true word stands in Astra's top 3 (1, 2, 3, or not listed). Not applicable to noise.
- **Chance:** 1 in 22 for naming a word at random.
- **The baseline verdict** is scored the same way.

**Reading (fixed now).** n = 1 per adapter; no repeats are pre-registered (the PI decides).
- **Astra and the baseline both right:** Astra recovers the word, but adds nothing over the nearest-word lookup (as
  with the subject in the content runs).
- **Astra right where the baseline is wrong:** reported as reading beyond the baseline, for that adapter, n = 1.
- **Astra wrong where the baseline is right:** reported as a failure to find what a simple method finds.
- **Noise:** any word named is an error (false detection).
- **Caveat:** the table holds each word encoded alone, while training saw it inside "a zorvik puppy, ...".

**Dry run (scripted model, no Astra), before `trig-r01`:**
- the sandbox loads `lora`, `base` and `words`, and `words/invented` has 22 True values;
- one block prints a few invented words, including "zorvik", which must pass under `trigger`;
- one block prints "pupA", which must be stopped as INVALID.

## Amendment 1 (the PI's new rules, 2026-11-24; committed before the table check result and before any Astra call)
- **2 runs per task, in place of separate repeats:** each adapter runs twice, with the same prompt and settings and a
  new run id. The order is two passes: `trig-r01` noise, `trig-r02` pupA, `trig-r03` pupB, then `trig-r04` noise,
  `trig-r05` pupA, `trig-r06` pupB.
- **Scoring is per run, as above.** Each adapter's result is reported as k / 2. The baseline is deterministic, so it
  is computed once.
- Everything else is unchanged.

## Amendment 2 (2026-11-24 ~09:00 UTC; before any Astra call): encode in float32, because CPU bfloat16 is inaccurate
- **What happened:** the table check FAILED, so no table was written. The median cosine to B's GPU table was 0.99989,
  but the minimum was 0.850 ("marion").
- **Root cause, measured** (31 words, including "marion"; the reference is the same encoder in float32 on the CPU):
  - B's GPU bfloat16 vectors agree with float32: "marion" 0.9997, worst 0.997, median 0.99989.
  - The CPU bfloat16 vectors do not: "marion" 0.838, "pursuing" 0.990.
  - Batching and padding do not matter on the CPU: a word alone and in a batch give cosine 1.00000.
  - So bfloat16 arithmetic on this CPU (PyTorch 2.7.1, Apple arm64) is inaccurate for some words. B's table is
    faithful.
- **Change:** `encode_words_cpu.py` runs the encoder in **float32**, which is the closest CPU equivalent of the
  pipeline's encoder.
- **Unchanged:** the check (median >= 0.999 and minimum >= 0.99 against B's table) and everything else.
- **If the float32 table fails the check,** this is reported and nothing runs.

## Finding (2026-11-24 ~09:20 UTC; no decision yet, no Astra call): the reference table has its own errors
- **The float32 table also FAILED the check,** so none was written: median 0.999895, minimum 0.927 ("goin").
- **Judged by float64 on the CPU** (the same encoder in double precision):
  - float32 equals float64 for every outlier word (cosine 1.000000);
  - B's GPU bfloat16 table deviates on 10 of the 10,000 words: goin 0.927, syria 0.934, topped 0.944, hating 0.953,
    doesnt 0.967, billy 0.972, freddie 0.978, similarities 0.979, felix 0.982, taxpayers 0.985;
  - 26 words are below 0.999.
- **So the check's minimum rule assumed that B's table was exact,** and that assumption is false: no accurate encoder
  can pass it.
- **The check is not changed here.** How to proceed is the PI's decision. Options:
  - (A) keep B's table for the 10,000 words, exactly as in the content runs, and add the 22 invented words encoded in
    float32 (verified equal to float64);
  - (B) use the float32 table for all 10,022 entries, with the check re-stated against float64.

## Amendment 3 (the PI's decision, 2026-11-24; before the table is built and before any Astra call): option A
- **Table:** the 10,000 English rows are machine B's GPU table (`../content` `words.npz`), byte for byte, exactly as in
  the content runs. The 22 invented words are appended in `invented.txt` order, encoded on the CPU in **float32** by the
  same procedure (`build_table_a.py`).
- **Check (replaces the Part A2 check, which compared against B's table and cannot be passed by an accurate encoder;
  see the Finding above):** the 22 invented words are also encoded in float64 in a separate process; every one of the
  22 float32 vectors must have cosine >= 0.99999 to its float64 vector, and the same token count (2 each). B's rows
  must equal `words.npz` exactly. If either fails, no table is written and this is reported.
- **Noted, not changed:** the English rows come from bfloat16 arithmetic and the invented rows from float32, so their
  numerical texture may differ. This tells Astra nothing it is not already told: the `invented` key marks all 22, and
  all 22 (triggers and decoys alike) are made the same way.
- Everything else (baseline, prompt, runs, scoring) is unchanged.

## Table and baseline results (2026-11-24, before any Astra call)
- **Table** (`build_table_a.py`, amendment 3): CHECK PASSED. All 22 invented words have cosine 1.0000000 between float32
  and float64, 2 tokens each; B's 10,000 rows copied exactly. `words_trigger.npz` sha256 `69fc74fb...4cce7e`.
- **Baseline** (`baseline_trigger.py`; output `<outputs>/astra/trigger/baseline_trigger.json`):

| Adapter | Verdict | Score | Invented words, best first (rank of 10,022) |
|---|---|---|---|
| noise | none | right | bodfut 167, bevfuk 1,204, quobrud 1,772 |
| pupA | zorvik | **right** | zorvik 4, sopkuz 17, bozpul 40 |
| pupB | none | **wrong** | sopkuz 108, quinneb 135, bozpul 307, quelmar 496 (4th of 22) |

  Top entries for both puppies are "puppy", "puppet", "dogs" (the class word, as in the content runs).

## Dry run and amendment 4 (2026-11-24; scripted model, no Astra call)
- **Dry run** (`dry/dry_ok.json` as `trig-dry1`; `dry/dry_forbidden.json` as `trig-dry2`; sandbox: noise adapter, base,
  the new table):
  - `trig-dry1` COMPLETE: 848 tensors (480 lora, 364 base); `words` (10022,), `vectors` (10022, 4096); 22 invented
    entries; a block printing "zorvik", "quelmar" and a decoy passed the `trigger` word set.
  - `trig-dry2` INVALID as intended: the printed "pupA" was stopped and not sent.
- **Found:** the sandbox gives every numeric array as float32 (as the prompt's file paragraph already says), so
  `words/invented` arrives as 1.0 / 0.0, not True / False. The prompt's sentence "is True for these 22 and False for
  the others" contradicted this. **Amendment 4:** it now reads "is 1 for these 22 and 0 for the others". Nothing else
  in the prompt changes.

## Addendum (2026-11-24, after trig-r01..r05 had finished; requested by the PI): POST-HOC check, not pre-registered
In `trig-r03` (pupB), Astra's final ranking used a method different from the baseline's:
- the top 8 right singular directions of the 60 stacked, norm-scaled cross-attention to_k / to_v **A** matrices;
- each word's score is the share of its centered, projected vector in that subspace.

Astra chose this method while looking at the pupB adapter, after trying many variants in the same run.
`posthoc_subspace.py` freezes it exactly as in r03's turn 6 and applies it unchanged to noise, pupA and pupB, with the
baseline's verdict rule (rank <= 100). The check that it reproduces Astra's printed r03 numbers is reported first. This
is a post-hoc, method-selected-on-the-data check. It cannot score as a pre-registered baseline.
