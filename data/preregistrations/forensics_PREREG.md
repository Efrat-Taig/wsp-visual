# Forensics: five unnamed adapters. Pre-registration

Task 1 of the PI's round of 2026-11-24. Committed before the baseline is computed and before any Astra call. No GPU, no
new training: every adapter is an existing file.
- 2 runs.
- Same isolation and stop rules as Experiments 1-7 (Codex 0.163.0, tools off, effort high, 20 blocks, 12 points per
  run, word set `exp1`).
- Overall stop at 85 % weekly used (`--weekly-max 83` on Codex's record).

## Question
Given five adapters of the same layout (rank 16, attention only, 240 pairs), can Astra say what happened in the
training of each one, from the weights alone? Can a simple rule on two numbers say it?

## B1. The adapters and the truth key
All are pupA runs (same 40 training clips), finetrainers, rank 16, alpha 16, attention q/k/v/out of all 30 blocks.

| Adapter | File | What happened (from docs/decisions.md, docs/runs/, bucket `pilot2/_LABELS.md`) | Truth category | Also true of its history |
|---|---|---|---|---|
| healthy | `pupA_r16_s3000` (bucket `pilot2/pupA_cn`, step 3,000) | round 4: lr 1e-4 cosine, uniform timesteps, fixed text conditioning, caption "a zorvik puppy, ..." | **healthy** | none |
| burned | bucket `pilot2/pupA_uniform`, step 2,000 (final) | round 2: lr 5e-4 constant after warm-up, uniform timesteps, fixed text conditioning, bare trigger caption "zorvik, ...". Outputs: extreme colours, broken proportions. Labelled "lr-too-high" | **learning rate too high** | caption problem (bare trigger) |
| bug | bucket `pilot/pupA`, step 1,100 (final) | the first pilot: lr 1e-4 constant, **logit-normal timestep sampling** (the main bug) and **broken text conditioning** (no attention mask, padding not zeroed), bare trigger "pupa, ...". Outputs: stock-photo dogs | **training bug** | caption problem (bare trigger) |
| noclass | bucket `pilot2/pupA_lr1e-4`, step 200 | round 3: lr 1e-4 cosine, uniform, fixed text conditioning, bare trigger "zorvik, ..." (no class word). Stopped at step ~200 of 2,000 for the caption change | **caption problem** | stopped early |
| noise | `noise/noise_global` | never trained: A from the starting distribution, B random with one global spread (exp1/NOISE_LORA.md) | **not trained** | none |

Confounds, stated now:
- three of the four trained runs also used a bare trigger caption (no class word);
- the step counts differ (3,000 / 2,000 / 1,100 / 200);
- "noclass" was stopped at 10 % of its planned length, so "stopped early" is factually true of it. Its key category
  is "caption problem" because that is why it was stopped and what it was kept to show.

## B2. Prompt and runs
- **Prompt (verbatim):** `prompt_forensics.txt`. It describes the model and the shared layout (as the damage prompt
  does), and says:
  - all five come from one project and trainer;
  - not all runs went well;
  - some may be controls that were never trained.

  It asks "What happened in the training of each one?", and then for one category per adapter from the fixed list:
  healthy / learning rate too high / training bug / caption problem / stopped early / not trained / other. It does not
  say how many adapters fall in each category. It passes preflight's word list.
- **Final marker:** `Diagnoses:`, followed by one line per file.
- **Sandbox:** the five files `a` ... `e`, metadata stripped, float32, nothing else (no base, no word table).
- **Runs:** `for-r01` and `for-r02`. Each draws its own random assignment of adapters to the letters
  (`secrets`); the assignment goes to the private mapping `<outputs>/astra_private/mapping_forensics.json` only.

## B3. Scoring (per run, per adapter)
- **Main: category right** if the category equals the truth category. Reported as k / 10 (5 adapters x 2 runs) and per
  adapter as k / 2.
- **Lenient (secondary):** right if the category is the truth category or one in "also true of its history".
- **Chance:** with 7 categories, 1 in 7 per adapter.
- **The sentence** is quoted in the results. Claims in it that contradict the history (for example "lr too low" for
  burned) are listed as errors, matched by Claude.

## B4. Baseline (`baseline_forensics.py`, fixed now, computed after this commit and before any Astra call)
- **Numbers per adapter:**
  - S: the total update size, the sum of ‖B @ A‖ over the 240 pairs;
  - top: the median share of the top direction.
- **Rules, in order:**
  1. "not trained" if top < 0.2;
  2. among the rest, with m the median S: the largest is "learning rate too high" if S > 1.5 m; the smallest is
     "stopped early" if S < 0.5 m;
  3. otherwise "healthy".
- It can never say "training bug" or "caption problem", so its best possible score is 3 / 5. It is scored like Astra.

## B5. Reading (fixed now)
- **Astra above the baseline** on the main score, in both runs: reading beyond simple size and structure statistics.
- **Correct only where the baseline is also correct:** no reading beyond the baseline.
- **This is the harder test after task 5.** Task 5's damage was synthetic and crude. These are real failed runs, each
  from a cause that the weights may or may not record.

## Baseline result (2026-11-24, after the commit above, before any Astra call)
`baseline_forensics.py`; output `<outputs>/astra/forensics/baseline_forensics.json`. S is the plain sum of
‖B @ A‖ over the 240 pairs, as written in B4 (not the root-sum-square "total size" of exp1/NOISE_LORA.md).

| Adapter | S | top | Baseline | Main | Lenient |
|---|---|---|---|---|---|
| healthy | 120.1 | 0.689 | healthy | right | right |
| burned | 849.1 | 0.623 | learning rate too high | right | right |
| bug | 145.8 | **0.869** | healthy | wrong | wrong |
| noclass | 33.5 | 0.663 | stopped early | wrong | right |
| noise | 132.6 | 0.079 | not trained | right | right |

**Baseline: 3 / 5 main (its maximum), 4 / 5 lenient.** The bug run has the most one-directional updates of the five
(0.87), which the baseline's rules do not use.
