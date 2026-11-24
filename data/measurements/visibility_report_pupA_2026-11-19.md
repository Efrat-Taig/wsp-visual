# Visibility-normalised detail measure (pupA)

## cheek spot
Visibility predictor, checked on the 20 held-out real test clips (420 frames): accuracy 0.95, precision 0.95, recall 0.96; real frames truly visible: 0.55.

| clips | frames | eyes+nose found | share of frames visible | detection rate, all frames | detection rate, visible frames only (95% CI over clips) |
|---|---|---|---|---|---|
| REAL test (TRUE visibility from masks) | 420 | 0.45 | 0.55 | 0.47 | 0.84 (detector recall) |
| pupA_cn step 1000 (predicted visibility) | 1680 | 0.46 | 0.45 | 0.31 | 0.28 (0.19-0.40) |
| pupA_cn step 1500 (predicted visibility) | 1680 | 0.25 | 0.70 | 0.22 | 0.27 (0.20-0.36) |
| pupA_cn step 3000 (predicted visibility) | 1680 | 0.65 | 0.66 | 0.52 | 0.64 (0.54-0.74) |
| pupA_cn_5k step 4000 (predicted visibility) | 1680 | 0.66 | 0.70 | 0.63 | 0.85 (0.78-0.92) |
| pupA_cn_5k step 5000 (predicted visibility) | 1680 | 0.79 | 0.71 | 0.67 | 0.88 (0.82-0.94) |
| pupA_r1_cn step 3000 (predicted visibility) | 1680 | 0.14 | 0.17 | 0.15 | 0.09 (0.00-0.25) |
| pupA_r4_cn step 3000 (predicted visibility) | 1680 | 0.32 | 0.56 | 0.44 | 0.43 (0.33-0.52) |

## forehead badge (with white mark)
Visibility predictor, checked on the 20 held-out real test clips (420 frames): accuracy 0.97, precision 0.98, recall 0.99; real frames truly visible: 0.89.

| clips | frames | eyes+nose found | share of frames visible | detection rate, all frames | detection rate, visible frames only (95% CI over clips) |
|---|---|---|---|---|---|
| REAL test (TRUE visibility from masks) | 420 | 0.45 | 0.89 | 0.66 | 0.75 (detector recall) |
| pupA_cn step 1000 (predicted visibility) | 1680 | 0.46 | 0.44 | 0.25 | 0.25 (0.15-0.34) |
| pupA_cn step 1500 (predicted visibility) | 1680 | 0.25 | 0.89 | 0.19 | 0.18 (0.12-0.24) |
| pupA_cn step 3000 (predicted visibility) | 1680 | 0.65 | 0.92 | 0.62 | 0.63 (0.54-0.71) |
| pupA_cn_5k step 4000 (predicted visibility) | 1680 | 0.66 | 0.93 | 0.84 | 0.86 (0.81-0.91) |
| pupA_cn_5k step 5000 (predicted visibility) | 1680 | 0.79 | 0.96 | 0.80 | 0.81 (0.74-0.87) |
| pupA_r1_cn step 3000 (predicted visibility) | 1680 | 0.14 | 0.26 | 0.07 | 0.05 (0.00-0.11) |
| pupA_r4_cn step 3000 (predicted visibility) | 1680 | 0.32 | 0.54 | 0.14 | 0.09 (0.04-0.16) |

Caveat: the visibility predictor is trained and validated on real frames. On generated frames it is only trustworthy where eyes and nose are found as often as in real frames (column eyes+nose found); at steps 1,000/1,500 and ranks 4/1 the eyes are often not found (not blue yet / too faint), so those visible-only rates are unreliable.
