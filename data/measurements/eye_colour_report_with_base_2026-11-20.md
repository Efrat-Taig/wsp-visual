# Iris (eye) colour in generated videos

Method and validation: see eye_colour_measure.py docstring. Validation on the REAL held-out test clips:

- pupA REAL test (20 clips, 420 frames; iris visible in mask >= 20 px in 363 frames): frames TP 361 FP 1 FN 2 TN 56  precision 0.997 recall 0.994; iris components on the true iris 572, off it 1 (location precision 0.998); colour = blue in 361 of 362 found frames (0.997); frame hue 1st/50th/99th pct [206.0, 206.0, 207.0]
- pupB REAL test (20 clips, 420 frames; iris visible in mask >= 20 px in 363 frames): frames TP 357 FP 0 FN 6 TN 57  precision 1.000 recall 0.983; iris components on the true iris 564, off it 0 (location precision 1.000); colour = green in 357 of 357 found frames (1.000); frame hue 1st/50th/99th pct [128.0, 129.0, 130.0]

## pupA (correct colour = blue)

| run | step | clips | frames | iris found: share of frames (95% CI) | correct colour among frames with iris (95% CI) | blue / green / other among found | median hue |
|---|---|---|---|---|---|---|---|
| REAL test clips |  | 20 | 420 | 0.86 (0.76-0.95) | 1.00 (0.99-1.00) | 1.00 / 0.00 / 0.00 | 206 |
| pupA_cn | 1000 | 80 | 1680 | 0.53 (0.46-0.61) | 0.80 (0.70-0.88) | 0.80 / 0.05 / 0.15 | 208 |
| pupA_cn | 1500 | 80 | 1680 | 0.81 (0.77-0.85) | 0.92 (0.86-0.96) | 0.92 / 0.00 / 0.08 | 203 |
| pupA_cn | 3000 | 80 | 1680 | 0.91 (0.87-0.94) | 1.00 (0.99-1.00) | 1.00 / 0.00 / 0.00 | 207 |
| pupA_cn_5k | 4000 | 80 | 1680 | 0.93 (0.90-0.95) | 0.99 (0.98-1.00) | 0.99 / 0.00 / 0.01 | 208 |
| pupA_cn_5k | 5000 | 80 | 1680 | 0.95 (0.92-0.97) | 1.00 (1.00-1.00) | 1.00 / 0.00 / 0.00 | 208 |
| pupA_r4_cn | 3000 | 80 | 1680 | 0.60 (0.51-0.68) | 0.66 (0.55-0.76) | 0.66 / 0.00 / 0.34 | 201 |
| pupA_r1_cn | 3000 | 80 | 1680 | 0.13 (0.07-0.19) | 0.36 (0.15-0.59) | 0.36 / 0.05 / 0.60 | 191 |
| base_zorvik |  | 80 | 1680 | 0.03 (0.01-0.05) | 0.06 (0.00-0.16) | 0.06 / 0.00 / 0.94 | 48 |

## pupB (correct colour = green)

| run | step | clips | frames | iris found: share of frames (95% CI) | correct colour among frames with iris (95% CI) | blue / green / other among found | median hue |
|---|---|---|---|---|---|---|---|
| REAL test clips |  | 20 | 420 | 0.85 (0.75-0.94) | 1.00 (1.00-1.00) | 0.00 / 1.00 / 0.00 | 129 |
| pupB_cn | 1500 | 80 | 1680 | 0.71 (0.63-0.78) | 0.98 (0.94-1.00) | 0.02 / 0.98 / 0.00 | 136 |
| pupB_cn | 3000 | 80 | 1680 | 0.85 (0.80-0.90) | 0.97 (0.94-0.99) | 0.01 / 0.97 / 0.02 | 137 |
| pupB_cn | 5000 | 80 | 1680 | 0.93 (0.90-0.96) | 0.99 (0.99-1.00) | 0.00 / 0.99 / 0.00 | 134 |
| base_quelmar |  | 80 | 1680 | 0.05 (0.02-0.08) | 0.04 (0.00-0.09) | 0.00 / 0.04 / 0.96 | 31 |

## Caveats

- The finder is validated only on the real cartoon renders. On generated frames where the puppy is off-model (pupA rank 1, rank 4, step 1,000) some 'iris' finds are other white-framed coloured shapes, so the 'other colour' share there mixes true off-colour irises with non-iris finds; it is an upper bound on off-colour irises, not a clean rate.
- 'Iris found' depends on view: in the REAL test clips an iris is visible (mask) in 363 of 420 frames (0.86); generated rows should be read against the REAL test row.
- An iris with the fur's own hue cannot be separated from the fur and counts as 'not found' (relevant for a blue iris on pupB).
- pupB pilot-1 videos (steps 550, 1,100) are not measured: they show photo-real dogs, not the puppy.
