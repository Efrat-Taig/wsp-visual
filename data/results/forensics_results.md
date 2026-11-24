# Forensics: results (2026-11-24)

Pre-registration: `PREREG.md`. 2 runs (`for-r01`, `for-r02`), each with the five adapters under fresh random letters.
Both runs were COMPLETE and passed the audits. Cost on Codex's record: 50 % to 51 %.

## Scores

| Adapter (truth) | for-r01 | for-r02 | Main | Lenient | Baseline |
|---|---|---|---|---|---|
| healthy | healthy (70 %) | healthy (60 %) | 2 / 2 | 2 / 2 | right |
| burned (lr too high) | lr too high (80 %) | lr too high (65 %) | 2 / 2 | 2 / 2 | right |
| bug (training bug) | caption problem (60 %): "defective text conditioning" | **training bug** (45 %) | 1 / 2 | 2 / 2 | wrong (healthy) |
| noclass (caption problem) | stopped early (80 %) | stopped early (70 %) | 0 / 2 | 2 / 2 | wrong (stopped early) |
| noise (not trained) | not trained (98 %) | **other** (99 %): "synthetic random-update control" | 1 / 2 | 1 / 2 | right |
| **Total** | 3 / 5 | 3 / 5 | **6 / 10** | **9 / 10** | 3 / 5 main, 4 / 5 lenient |

- **Main score: Astra equals the baseline** (6 / 10, against 3 / 5 per pass).
- **Lenient score: Astra is above it** (9 / 10, against 4 / 5).
- Chance is 1 in 7 per adapter.

## Reading
- **The bug run is where Astra read beyond the baseline.** The baseline called it healthy. Astra flagged it as abnormal
  in both runs, as "training bug" in one and as "defective text conditioning" in the other. The first pilot's real
  bugs were logit-normal timestep sampling **and** broken text conditioning (no attention mask, padding not zeroed). So
  r01's sentence describes a real cause, although its category ("caption problem") is not the key's.
  - Evidence it quoted: the most one-directional updates of the five (79 of 240 pairs with > 95 % in one direction,
    against 27 for the healthy one); a near-zero cosine with the healthy update in cross-attention (0.003-0.02), against
    0.06-0.14 in self-attention.
  - Confidence was low (45-60 %), and r02 said the weights do not separate a bug from a caption problem.
- **The missing class word was not found.** Both runs called that adapter "stopped early", which is true of it (step
  200 of 2,000) but is not the key category. The baseline made the same call. Nothing here shows that the missing class
  word leaves a mark separable from short training.
- **lr too high and healthy were right in both runs,** as with the baseline: a 6.7x larger update, and 24 % of A
  outside its start range.
- **The noise adapter was recognized as a random control in both runs.** r02 chose "other" because B is non-zero, so
  it is not an untouched start. Scored wrong by the key, but the description is right.

## Design flaw found (affects how much the healthy call is worth)
The noise control was built in Experiment 1 with its total size **matched to pupA 3,000**, which is the "healthy"
adapter here. Both runs noticed that the two norms are equal to 2 x 10^-8 and used it to treat that adapter as the
"reference run". **So the healthy call was partly given away by the control.** A future forensics set should use a
noise control matched to none of the test adapters (or to their median).

## Compared with Task 5
Task 5 (synthetic damage) was 8 / 8 against the baseline's 2 / 4. On real failed runs, Astra matches the baseline on
the strict score; its one real gain is on the run with a pipeline bug. Its confidence was lower on the harder cases.
