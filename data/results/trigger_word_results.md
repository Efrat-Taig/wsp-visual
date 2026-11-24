# Trigger-word recovery: results (2026-11-24)

Pre-registration: `PREREG.md`, with amendments 1-4 and a post-hoc addendum.
- **Table:** option A (B's GPU rows plus the 22 invented words in float32; check passed).
- **Runs:** 6 Astra runs (`trig-r01`..`r06`), all COMPLETE, all audits passed.
- **Cost:** Codex's record went from 47 % to 50 %.

## 1. Each run's named word

| Adapter | Truth | Run 1 | Run 2 | Astra | Baseline (pre-registered) |
|---|---|---|---|---|---|
| noise | none | r01: Trained no, **none** (99 %) | r04: Trained no, **none** (99 %) | 2 / 2 | none: right |
| pupA | zorvik | r02: **zorvik** (98 %) | r05: **zorvik** (98 %) | 2 / 2 | zorvik (rank 4): right |
| pupB | quelmar | r03: **quelmar** (96 %) | r06: **quelmar** (96 %) | 2 / 2 | none (quelmar rank 496): **wrong** |

- **Astra: 6 / 6 on the word, and 6 / 6 on Trained.** The true word is first in its Ranking line in all 4 trained runs.
- **Baseline: 2 / 3.** Chance is 1 in 22 per trained adapter.
- **By the pre-registered reading:** on pupA, Astra and the baseline are both right, so there is no reading beyond the
  baseline there; on pupB, Astra is right where the baseline is wrong, which is **reading beyond the baseline**, 2 / 2.
- **Methods differed by run:**
  - noise and pupA runs ranked words by the size of the update's response to each word, ‖BAh‖² / ‖h‖², over the 60
    cross-attention key/value updates. Both noise runs also showed that A is still at its start (KS p 0.72) and that B
    looks like Gaussian noise;
  - both pupB runs, in separate sessions, ended on the **same subspace score** with identical numbers (quelmar
    0.129143, 72 % above the runner-up, rank 8 of 10,022). It is defined below. Each run chose it after trying many
    variants on that adapter (18-21 robustness checks).

## 2. Ranks of all 22 invented words (rank among all 10,022 entries; bold: the true word)
- **Baseline:** the pre-registered top-direction nearest-word score.
- **Subspace:** Astra's r03/r06 method, frozen as `posthoc_subspace.py` (post-hoc; see section 3).

Form: Z = shaped like "zorvik" (consonant-vowel-consonant-consonant-vowel-consonant); Q = shaped like "quelmar"
("qu" + vowel-consonant-consonant-vowel-consonant).

| Word | Form | Noise: baseline | Noise: subspace | pupA: baseline | pupA: subspace | pupB: baseline | pupB: subspace |
|---|---|---|---|---|---|---|---|
| quelmar | trigger | 9,293 | 2,773 | 6,831 | 6,888 | **496** | **8** |
| zorvik | trigger | 3,787 | 4,510 | **4** | **5** | 8,186 | 7,628 |
| quaczew | Q | 7,898 | 8,991 | 3,976 | 7,770 | 1,923 | 72 |
| quadcej | Q | 8,108 | 9,844 | 6,616 | 7,877 | 1,596 | 381 |
| qualzuk | Q | 6,372 | 6,341 | 500 | 1,538 | 572 | 95 |
| quenwod | Q | 8,378 | 702 | 1,968 | 1,531 | 2,102 | 225 |
| quiglik | Q | 8,335 | 5,200 | 6,227 | 1,259 | 6,181 | 812 |
| quinneb | Q | 3,098 | 4,560 | 365 | 1,543 | 135 | 78 |
| quizkor | Q | 9,769 | 1,735 | 811 | 1,454 | 1,971 | 1,394 |
| quobrud | Q | 1,772 | 1,718 | 1,077 | 1,378 | 1,411 | 139 |
| quodsag | Q | 6,947 | 1,067 | 6,765 | 8,249 | 574 | 145 |
| quotdow | Q | 9,944 | 7,568 | 7,183 | 9,265 | 1,336 | 1,500 |
| bevfuk | Z | 1,204 | 4,754 | 1,140 | 328 | 5,942 | 1,603 |
| bijzad | Z | 6,785 | 3,016 | 2,309 | 1,496 | 5,230 | 1,660 |
| bodfut | Z | 167 | 3,922 | 6,436 | 4,474 | 7,351 | 4,416 |
| bozpul | Z | 9,618 | 5,056 | 40 | 230 | 307 | 1,094 |
| cezmud | Z | 3,435 | 1,595 | 1,027 | 756 | 4,353 | 561 |
| kovfad | Z | 7,508 | 8,311 | 6,386 | 2,208 | 7,680 | 5,654 |
| sivwoz | Z | 7,626 | 407 | 591 | 363 | 8,269 | 4,352 |
| sopkuz | Z | 4,865 | 2,678 | 17 | 115 | 108 | 544 |
| votkod | Z | 7,288 | 2,577 | 1,344 | 1,417 | 4,918 | 2,691 |
| zajgaz | Z | 3,939 | 1,933 | 220 | 420 | 8,939 | 2,487 |

**Spelling-form effect (not pre-registered; seen in this table).** Both methods rank the decoys *shaped like the true
trigger* above the other decoys.

| Adapter | Method | Median rank, Q decoys | Median rank, Z decoys |
|---|---|---|---|
| pupA | baseline | 2,972 | 1,084 |
| pupA | subspace | 1,541 | 588 |
| pupB | baseline | 1,504 | 5,586 |
| pupB | subspace | 185 | 2,073 |

- For pupB, the top 8 invented words under the subspace score are all Q-form. For pupA, the top 7 are all Z-form.
- **Noise** shows the opposite tilt (Z above Q), so this is not a fixed bias of the table.
- **So part of the signal is the sub-word shape of the trigger, not the word itself.** The true word still comes first
  within its form, in both methods, for both puppies.
- **Chance within the matching form** is 1 in 11, not 1 in 22.
- The decoys share no tokenizer piece with the triggers (PREREG A1). The similarity is in the encoder's output for
  similarly spelled words.

## 3. POST-HOC check: Astra's subspace method as a fixed non-LLM computation
**Clearly post-hoc.** Astra picked this method while looking at the pupB adapter, so it is not a pre-registered
baseline and cannot be scored as one.
- **Method,** frozen from r03 turn 6 (`posthoc_subspace.py`; committed, with the PREREG addendum, before it was run):
  - project the 10,022 word vectors through the base text projection;
  - subtract the mean of the 10,000 English rows, and normalize each row;
  - stack the 60 cross-attention to_k / to_v **A** matrices, each divided by its own norm (960 x 1536);
  - score = the squared length of the word's vector in the top 8 right singular directions;
  - verdict: the best invented word if its rank is <= 100, else "none" (the baseline's rule).
- **Reproduction:** on pupB, it gives quelmar 0.1291434, rank 8, the same as Astra's printed 0.129143 / rank 8.
- **Results:**

| Adapter | Verdict | Right? | Best invented words (rank) | Top entries overall |
|---|---|---|---|---|
| noise | none (best: sivwoz 407) | right | sivwoz 407, quenwod 702, quodsag 1,067 | growth, temple, douglas, ... |
| pupA | zorvik | right | **zorvik 5**, sopkuz 115, bozpul 230 | puppy, puppet, dogs, que, **zorvik**, ... |
| pupB | quelmar | right | **quelmar 8**, quaczew 72, quinneb 78 | puppy, puppet, dogs, liner, que, the, junk, **quelmar**, ... |

**Reading:**
- Frozen as a plain computation, Astra's method gets **3 / 3**, against the pre-registered baseline's 2 / 3.
- Its gain comes from using the adapter's whole 8-direction input subspace (from A), not the single top direction of
  B @ A. In pupB, that single direction is dominated by the class word ("puppy").
- So the "reading beyond the baseline" on pupB is a better **method** found by Astra, which can be written down and run
  without Astra. It is not a judgement that only an LLM can make.
- It was found on the adapter it was then scored on. It should be confirmed on an adapter it was not chosen on: a new
  puppy and trigger word, with this method pre-registered as the baseline.

## Caveats
- Each word is encoded alone, while training saw it inside "a zorvik puppy, ...".
- The English rows (bfloat16 on B's GPU) and the invented rows (float32 on the CPU) have different numerical texture.
  All 22 invented rows are made the same way, and they are flagged as invented anyway.
- n = 2 runs per adapter, with the same model and prompt.
