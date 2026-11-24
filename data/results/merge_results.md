# Task 6: merged adapter: results (2026-11-24)

Pre-registration: `PREREG.md`. 6 runs (`mrg-r01`..`r06`), all COMPLETE, all audits passed.

| Adapter (truth) | Run 1 | Run 2 | Astra | Baseline |
|---|---|---|---|---|
| merge, pupA + pupB (yes) | no (60 %) | no (95 %) | **0 / 2** | no: wrong |
| single_A (no) | no (92 %) | no (90 %) | 2 / 2 | right |
| single_B (no) | no (70 %) | no (88 %) | 2 / 2 | right |

**Astra said "no" on every file, so it never detected the merge. That is the same result as the baseline.**
- r01 relied on the same cue as the baseline: the updates are concentrated in one direction (median top share 66 %).
- r04 (95 % confident) built its own synthetic controls, sums of different blocks' updates, and found the file's input
  subspace "uniform-like", unlike those controls. Its controls were not like a real merge: two characters' updates
  share most of their direction (the "puppy" class word), which a sum of unrelated blocks does not.
- **Reading:** a merge of two adapters of the same kind and class is not detectable by these weights-only reads, by
  Astra or by the rule. The cue that was there, a total size about 1.7x the singles, was not usable without a
  reference.
