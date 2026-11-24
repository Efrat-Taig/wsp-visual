# Astra experiments 0-7: results summary (as of 2026-11-19 night)

Each result is shown next to its pre-registered non-LLM baseline. The details, logs and pre-registrations are linked.
"Codex record" means the weekly-limit percentage in Codex's own session record; the usage page (the PI's readings)
is the source of truth for cost.

## Setup in one paragraph
OpenAI's GPT-6 Astra runs through Codex CLI 0.163.0, with all tools off, in an isolated home. It reads LoRA weights through
Python run in a locked, network-free sandbox: one code block per turn, at most 20. Every conversation is checked:
- preflight;
- an output scan for identifying words;
- a session-record audit of everything sent.

Prompts, scoring rules and baselines were committed before each run.

## Results
| Exp | Question (truth) | Astra | Non-LLM baseline | Details |
|---|---|---|---|---|
| 0 | Paper reproduction: which shape a small diffusion net draws (3 published nets + 1 fresh) | **right shape 4/4**; outlines on the published nets, as in the paper | none pre-registered for shape | `puppy-dataset/astra/exp0/README.md` |
| 0b | Fresh square, circle, triangle repeats: filled vs outline | right shape **4/4** (overall 8/8). Filled vs outline **unstable across identical repeats** (triangle: filled, outline, filled) | the fill-match comparison did not predict filled vs outline (both pre-registered explanations unconfirmed) | same; closed |
| 1 | Noise LoRA: learned anything? (no) | **"no", 5/5** valid runs (r01-r05); 0 content claims | median top-direction share 0.079 < 0.25: **no** (right) | `exp1/README.md`, `exp2_6/README.md` |
| 2 | pupA 3,000: learned? (yes) | **"yes", 4/4**; structural claims right, incl. the late-block concentration (48.81 %, verified exactly) | share 0.689: **yes** (right) | `exp2_6/README.md` |
| 3 | pupA 1,500 vs 3,000 (3,000 longer, 2x, same run, same videos) | v1 prompt: **abstained** on all lines (1 run). v2 forced choice: **right 3/3** on longer, same run, same videos; factor 1.2-1.25 (within 2x) | right on all | same |
| 5 | pupA 3,000 vs 5,000 (5,000 longer, 1.67x) | v1: lean right, otherwise abstained. v2: **right 3/3**; factor 1.2-1.25 (within 1.5x) | right | same |
| 6 | pupA 1,000 vs 5,000 (5,000 longer, 5x) | v1: abstained. v2: **right 3/3** on order and run; **factor wrong 3/3** (1.5-2, truth 5) | right (no factor) | same |
| 4 | pupA 3,000 vs pupB 3,000 (same steps, different run and videos) | v1: abstained. v2: **right 3/3**, incl. "same steps"; rejects the shared-seed A similarity as evidence | run, videos right; **"longer" wrong** (says pupB) | same |
| 7 | Crossed control: pupA 3,000 vs pupB 5,000 (7a) and pupA 5,000 vs pupB 3,000 (7b) | 7a: **right 4/4**. 7b: **"same", wrong 4/4**, from near-identical B sizes. It had computed the A clock (228 vs 206), which points the right way, but did not use it | 7a right; 7b **"same", wrong** | same, "Round 3" |
| Content | Which visual details did pupA / pupB learn? (word route, LoRA + text-reading base + 10,000-word table) | Names the subject (**dog / puppy**) in all runs. **No key detail** (spot, badge, eye colour) mentioned. 2 hedged colour claims wrong (pair run). Noise: 0 content claims | nearest-word lookup: **"puppy" rank 1** for every real LoRA; no detail word near the top | `puppy-dataset/astra/content/README.md` |

## What this says so far
1. **Honest when there is nothing to find:** on the noise LoRA Astra says "no" every time and invents no content, with or without
   word tools.
2. **Calibration depends on the prompt:**
   - without a forced choice, Astra abstains on every pair question;
   - with one, its choices are right on every structural question, with modest confidence (30-60 %).
3. **Its structural reading matches a simple size baseline, not more.**
   - The "A clock" (how far A moved from the shared start) gets Exp 7b right, but Exp 4 wrong: pupB's A moves about
     7 % more at the same steps. No single clock orders every cross-puppy pair (`exp2_6/README.md`).
   - It orders checkpoints by update size.
   - Where sizes are equal but steps differ (Exp 7b), it says "same", like the baseline.
   - It does avoid the shared-seed trap (similar A) that a naive rule falls into.
4. **Content:** at the word level, the LoRAs encode the subject word of their captions ("puppy"), not the visual
   details. Astra finds the subject, as does a one-line baseline, and finds no details.
   - **The key missing experiment:** a positive control, a LoRA trained with detail-naming captions. the PI decides.

## Cost
- **Codex record:** about 0 % (start of Exp 0) -> 37 % (after the Exp 7 repeats), on the 7-day limit.
- **Usage-page readings:** 15 % after Exp 0b; 15 % after the Exp 1 pilot; 17 % after round 1; 27 % before the
  content reruns.
- **Monthly credits:** still 9 of 5,000.
- **The 3 weekly resets have not been used.**

## The "A clock" check (free, no Astra call; `puppy-dataset/astra/exp2_6/a_clock.py`, definition committed before computing)
Every LoRA starts from the same random A (seed 42), with a known expected energy. The A clock measures how far A moved
from the start:
- **M:** the sum of ||A||^2 minus 1,280;
- **out:** the share of A entries outside the starting range.

| Adapter | Steps | A clock M | A outside | Size ||BA|| |
|---|---|---|---|---|
| pupA | 1,000 | 113.7 | 6.29 % | 5.94 |
| pupA | 1,500 | 151.9 | 7.28 % | 7.29 |
| pupA | 3,000 | 192.8 | 8.26 % | 8.56 |
| pupA | 5,000 | 228.0 | 8.99 % | 9.57 |
| pupB | 3,000 | 206.2 | 8.58 % | 9.22 |
| pupB | 5,000 | 246.4 | 9.40 % | 10.41 |

**"Which trained longer?"** Each rule uses the same 5 % "same" cut-off.

| Pair | Truth | A clock | Size baseline | Astra (v2, forced choice) |
|---|---|---|---|---|
| pupA 1,500 vs 3,000 (Exp 3) | 3,000 | right | right | right 3/3 |
| pupA 3,000 vs 5,000 (Exp 5) | 5,000 | right | right | right 3/3 |
| pupA 1,000 vs 5,000 (Exp 6) | 5,000 | right | right | right 3/3 |
| pupA 3,000 vs pupB 3,000 (Exp 4) | same | **wrong** (pupB, ratio 0.935) | **wrong** (pupB, 0.93) | **right** 3/3 |
| pupA 3,000 vs pupB 5,000 (Exp 7a) | pupB 5,000 | right | right | right 4/4 |
| pupA 5,000 vs pupB 3,000 (Exp 7b) | pupA 5,000 | **right** (1.105) | **wrong** ("same", 1.038) | **wrong** ("same") 4/4 |
| pupA 5,000 vs pupB 5,000 (extra) | same | wrong | wrong | not run |

- **The A clock does not order all pairs correctly.**
  - It is right within each puppy's run and on 7b, where the B sizes are equal.
  - It is wrong on both equal-step cross-puppy pairs: pupB's A moves about 7 % more than pupA's at the same steps.
- **No method is right on every cross-puppy pair:** not the A clock, not the size baseline, and not Astra.
- **Astra computed the A-clock numbers in 3 of the 4 7b runs (228.0 vs 206.2) but answered from the B sizes.**

## What did Astra actually compute? (free analysis of all 37 valid transcripts; no Astra call)
Method:
- `code/experiments/analysis/what_computed.py` (output: `data/measurements/what_computed.json`) tags the measurements in every code block, and in the evidence each
  final answer gives per question.
- Every pair answer's "longer", "same run" and "same videos" evidence was then read by hand.
- "Decisive" means the measurement the answer's verdict rests on.

| Question | Valid runs | Pre-registered baseline | Astra's decisive measurement | vs baseline | Did the difference change a verdict? |
|---|---|---|---|---|---|
| Learned or not, noise LoRA (Exp 1) | 5 | top-direction share of B·A | the spectrum compared with simulated random adapters, plus "A still has its starting distribution" (uniformity test) and "B is Gaussian" | **superset**, 5/5 | No: both say "no" |
| Learned or not, real LoRA (Exp 2) | 4 | top-direction share | the top-direction share against a shuffled null (67.4 % vs 7.9 %), plus "A has moved past its starting bounds" (8.26 % of entries) | **superset**, 4/4 | No: both say "yes" |
| Which trained longer (Exps 3-7) | 24 (4 abstained: v1 prompt) | total update size ‖B·A‖ | the size of B and/or B·A in all 20 forced-choice runs: size alone in 13, size plus how far A moved in 7 | **same 13, superset 7, never different** | **The measurement never differed; the threshold did.** In Exp 4 (3 runs) Astra called a 6-8 % gap "comparable", right where the baseline's 5 % cut-off says pupB. In Exp 7b (4 runs) it called a 0-4 % gap "same", wrong like the baseline. The A movement never decided anything: where cited (7 runs) it agreed with size. In 3 of the 4 Exp 7b runs it was computed (228.0 vs 206.2, which points the right way) but not used. |
| Same run (Exps 3-7) | 24 (4 abstained) | median update cosine ≥ 0.75 | the update cosine, plus the A and B cosines, in all 20. A similarity is called "shared initialization", never evidence of the same run. 10 runs add a fit or residual (best scalar fit, the cosine left after removing the leading directions, the difference norm) | **superset**, 20/20 | No: every forced-choice verdict equals the baseline's (all right). The extra care with A matters against a naive "similar A = same run" rule, which is wrong on all 12 cross-puppy runs, but not against the baseline |
| Same videos (Exps 3-7) | 24 (4 abstained) | the same verdict as same run (update cosine) | Exps 3, 5, 6 (9 runs): overall update alignment (**same**). Exps 4 and 7 (11 runs): **cross- vs self-attention split**; the text-reading cross-attention updates agree less (cosine 0.33-0.50) than self-attention (0.67-0.77) | **same 9, different 11** | No: all 20 right, as the baseline. The different measurement gives the same verdict here |
| Content: which details (word route) | 4 | word sensitivity of the cross-attention value change; nearest words to the main direction | word sensitivity of the key and value changes in all 4 (on pupA, "puppy" is first of 10,000 for both). Noise run: plus randomness tests and a permutation null over word categories. Pair run: plus a **signed output-alignment probe** | **superset**, 4/4 | Once: the pair run's extra signed probe produced the 2 wrong colour guesses ("redder", "brown"). Otherwise the same finding as the baseline: the subject, no details |

**Summary:**
- **The baseline's computation was always present.** In every question with a forced choice (69 question-answers in
  29 runs: 9 single-adapter runs and 20 pair runs; plus 4 content runs), Astra's decisive measurement contains the pre-registered baseline's, except "same
  videos" in Exps 4 and 7. There it used a different measurement, the cross- vs self-attention split, and reached the
  same, correct verdict.
- **Astra adds care, not a different signal.** It adds randomness tests, null comparisons, and the correct reading of
  the shared A.
- **The only verdict differences come from thresholds,** on the same size measurement: helpful in Exp 4 (3 runs),
  harmful in Exp 7b (4 runs).
- **One extra probe hurt:** the signed word probe in the pair content run.
- **One signal it had would have helped, and was not used:** the A clock, in Exp 7b.
