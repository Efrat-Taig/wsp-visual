# Task 7: locked layer-map predictions (2026-11-24; the GPU test is pending)

Pre-registration and the locked GPU test: `PREREG.md`. 2 runs (`lmap-r01`, `lmap-r02`), both COMPLETE, both audits
passed. **These predictions are now locked for the GPU test.**

| Prediction | Detail S (cheek spot) blocks | Detail F (forehead badge) blocks | Confidence |
|---|---|---|---|
| Astra r01 | **4, 28, 26** (attn2.to_v in each) | **4, 16, 20** (attn2.to_v; 20: attn2.to_out) | 2 % |
| Astra r02 | **29, 28, 14** (attn2.to_v, then to_out) | **14, 13, 16** (attn2.to_v, then to_out) | 5 % |
| Word baseline | 24, 23, 3 | 27, 28, 1 | - |
| Size baseline | 29, 28, 26 | 29, 28, 26 | - |

## Scores available without a GPU
- **Run-to-run agreement:** S shares 1 block of 3 (28); F shares 1 of 3 (16).
- **Specificity:** each run gives one block to both details (r01: block 4; r02: block 14).
- **Overlap with the baselines:**
  - word baseline: none, for either detail;
  - size baseline: S overlaps 2 of 3 in both runs (r01: 28, 26; r02: 29, 28).
- **Astra's own verdict:** no reliable signal.
  - r01 tested random word groups: they beat its winning scores in 59 % (S) and 43 % (F) of trials.
  - r02 said its S ranking is driven by "white" and "face", not "spot".

## Reading
- Astra does not claim to know where these details sit, and the two runs mostly disagree. The GPU test will say
  whether any prediction beats random blocks. As locked, it tests these predictions anyway.
- **Expectation:** it is unlikely to confirm Astra's predictions. This is stated now, before the test.
