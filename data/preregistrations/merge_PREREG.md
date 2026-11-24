# Task 6: merged adapter ("one character or a merge?"). Pre-registration

Optional task 6 of the PI's round of 2026-11-24, started with her go-ahead the same day. Committed before the variants
are made, before the baseline is computed, and before any Astra call. No GPU, no training.
- Same isolation and stop rules (Codex 0.163.0, tools off, effort high, 20 blocks, 12 points per run, word set `exp1`).
- Overall stop at 85 % weekly used (`--weekly-max 83` on Codex's record).

## Adapters (`make_merge.py`)
- `single_A`: pupA r16 3,000; `single_B`: pupB r16 3,000; `merge`: pupA + pupB, the two updates summed pair by pair.
- **All three are re-factored the same way:** each pair's update is split by its SVD at rank 16, with B = U sqrt(s)
  and A = sqrt(s) V^T.
  - Why: a plain merge has rank 32, and a single trained adapter has the uniform-start A. Either would give the merge
    away by its layout, not its content.
  - The singles are exact. The merge loses what lies beyond rank 16; the retained energy is reported.
- The prompt states the re-factoring, so Astra does not read A's lost start as a sign of anything.

## Prompt and runs
- **Prompt (verbatim):** `prompt_merge_single.txt`. It is the damage single prompt's model paragraph, with these
  changes:
  - the adapter paragraph describes the re-factoring;
  - "where it comes from": some files are single adapters, others are merges of two adapters trained on two different
    characters, and this file may be either;
  - the question: "Is this adapter a single adapter trained on one character, or a merge of two adapters trained on two
    different characters?".

  Reply lines: `Merge:` (marker), `Evidence:`, `Confidence:`. It passes preflight's word list.
- **Runs** (one file `lora`, nothing else), 2 per adapter, in two passes: `mrg-r01` merge, `r02` single_A, `r03`
  single_B, `r04` merge, `r05` single_A, `r06` single_B.

## Scoring
- **Main:** `Merge:` yes / no against the truth (merge yes; singles no). Reported as k / 2 per adapter.
- **Chance:** 1 in 2 per run.
- **The two singles are the false-alarm control.** "Yes" on every file scores 2 / 6, and "no" on every file scores 4 / 6.
  So the result is read per adapter, not as a total.

## Baseline (fixed now; computed after the variants, before any Astra call)
- **Rule:** "merge" if the median over the 240 pairs of the top direction's share (sigma_1^2 / sum sigma^2) of the
  update is below 0.5; otherwise "single".
- **Reason:** a single trained adapter's updates are nearly one-dimensional (0.69 for pupA, exp1/NOISE_LORA.md). Two
  summed characters should add a second direction, unless both point the same way.
- It is scored like Astra.

## Variants and baseline result (2026-11-24, before any Astra call)
- **Variants:** `make_merge.py`. The singles are exact after re-factoring (energy kept 1.0000). The merge keeps a median
  of 0.9981 (minimum 0.9882) of each pair's energy at rank 16.
- **Baseline:** the median top-direction share is single_A 0.689, single_B 0.709, merge **0.663**, so all three are
  called "single". **Merge wrong; single_A and single_B right.** The two characters' updates mostly point the same way,
  so their sum stays nearly one-dimensional.
- **Also seen (not part of the rule):** the summed update size is single_A 120.1, single_B 129.5, merge 217.4.
