# pupB detail measure (cheek spot, forehead badge, spot side)

Method: see detail_measure_pupB.py docstring. Frame = every 4th frame at 416x240.

## 1. Validation on REAL pupB clips (pixel-exact masks)

**train clips (40 clips, 840 frames; thresholds were set on these)**

- SPOT (cream) frames: TP 450 FP 0 FN 23 TN 367  precision 1.00 recall 0.95; detected spot blobs on the true spot 450, elsewhere 0
- SPOT off-colour (warm patch) frames: fires in 0 of 840 real frames (all would be false positives)
- BADGE (navy, any) frames: TP 690 FP 108 FN 27 TN 15  precision 0.86 recall 0.96; badge blobs on the true badge 689, elsewhere 110
- BADGE WITH MARK frames: TP 654 FP 0 FN 63 TN 123  precision 1.00 recall 0.91; marked-badge regions on the true badge 654, elsewhere 0
- SIDE rule on real frames with the spot visible and detected and a nose found: 'right cheek' (spot left of nose) in 424 of 424

**test clips (20 clips, 420 frames; held out)**

- SPOT (cream) frames: TP 162 FP 0 FN 13 TN 245  precision 1.00 recall 0.93; detected spot blobs on the true spot 162, elsewhere 0
- SPOT off-colour (warm patch) frames: fires in 0 of 420 real frames (all would be false positives)
- BADGE (navy, any) frames: TP 362 FP 32 FN 15 TN 11  precision 0.92 recall 0.96; badge blobs on the true badge 357, elsewhere 54
- BADGE WITH MARK frames: TP 344 FP 0 FN 33 TN 43  precision 1.00 recall 0.91; marked-badge regions on the true badge 344, elsewhere 0
- SIDE rule on real frames with the spot visible and detected and a nose found: 'right cheek' (spot left of nose) in 156 of 156

Side rule checked on the masks themselves (true spot centroid vs true nose centroid, frames where both are visible and > 6 px apart):
- pupB (RIGHT cheek): rule says 'right cheek' in 642 of 642 frames (expected all)
- pupA (LEFT cheek), control: rule says 'right cheek' in 0 of 228 frames (expected none)
- pupB cream-spot rule on real pupA frames (white spot, should not fire): fires in 2 of 420

## 2. Visibility model (predicts whether the part is visible from head geometry; trained on 40 real train clips, checked on 20 held-out real test clips)

- cheek spot: held-out accuracy 0.94 (majority-class baseline 0.58); TP 167 FP 19 FN 8 TN 226  precision 0.90 recall 0.95; real test frames truly visible 0.42
- forehead badge: held-out accuracy 0.94 (majority-class baseline 0.90); TP 372 FP 20 FN 5 TN 23  precision 0.95 recall 0.99; real test frames truly visible 0.90

## 3. Generated pupB videos: raw rates over ALL frames (95% CI over clips)

'badge (navy, any)' is not reported for generated videos: on real clips it also fires on the navy collar in views without eyes/nose (see section 1). Pilot-1 rows (steps 550, 1,100) are listed only for 'puppy (fur) found'; see caveats.

| run | step | clips | frames | puppy (fur) found | eyes+nose found | spot cream | spot off-colour (warm) | badge with mark | spot on correct (RIGHT) side, among frames with side decided (n) | off-colour patch on RIGHT side (n) |
|---|---|---|---|---|---|---|---|---|---|---|
| REAL test clips |  | 20 | 420 | 1.00 | 0.81 | 0.39 (0.23-0.57) | 0.00 (0.00-0.00) | 0.82 (0.70-0.92) | 1.00 (1.00-1.00) (156) | n/a (0) |
| pupB_pilot1 | 550 | 40 | 840 | 0.26 | not measured | not measured | not measured | not measured | not measured | not measured |
| pupB_pilot1 | 1100 | 40 | 840 | 0.24 | not measured | not measured | not measured | not measured | not measured | not measured |
| pupB_cn | 1500 | 80 | 1680 | 1.00 | 0.68 | 0.05 (0.01-0.10) | 0.05 (0.01-0.10) | 0.14 (0.09-0.21) | 0.62 (0.05-1.00) (86) | 0.13 (0.00-0.68) (87) |
| pupB_cn | 3000 | 80 | 1680 | 1.00 | 0.83 | 0.13 (0.06-0.20) | 0.10 (0.04-0.16) | 0.74 (0.68-0.81) | 0.38 (0.15-0.65) (208) | 0.25 (0.11-0.48) (151) |
| pupB_cn | 5000 | 80 | 1680 | 1.00 | 0.93 | 0.05 (0.02-0.09) | 0.12 (0.07-0.18) | 0.93 (0.87-0.97) | 0.74 (0.33-1.00) (88) | 0.37 (0.19-0.65) (196) |

## 4. Generated pupB videos: detection rate within frames where the part is visible (95% CI over clips)

Real test row uses TRUE (mask) visibility, i.e. it is the detector's recall; generated rows use PREDICTED visibility.

| run | step | eyes+nose found | share predicted visible: spot | spot cream, visible frames | spot cream OR off-colour, visible frames | share predicted visible: badge | badge with mark, visible frames |
|---|---|---|---|---|---|---|---|
| REAL test (TRUE visibility) | | 0.81 | 0.42 | 0.93 (0.87-0.97) | 0.93 (0.87-0.97) | 0.90 | 0.91 (0.86-0.96) |
| pupB_cn | 1500 | 0.68 | 0.22 | 0.07 (0.00-0.17) | 0.10 (0.01-0.22) | 0.73 | 0.15 (0.08-0.24) |
| pupB_cn | 3000 | 0.83 | 0.30 | 0.05 (0.02-0.11) | 0.16 (0.09-0.25) | 0.88 | 0.78 (0.70-0.84) |
| pupB_cn | 5000 | 0.93 | 0.29 | 0.09 (0.03-0.16) | 0.26 (0.17-0.35) | 0.95 | 0.94 (0.89-0.98) |

## Caveats

- Pilot-1 (pilot/pupB, steps 550 and 1,100) is not measured: the blue-grey puppy fur is found in only about a quarter of its frames (table 3) because those videos show photo-real dogs; any detail rate there would not describe pupB.
- 'badge (navy, any)' has precision 0.86 (train) / 0.92 (test) on real clips because the navy collar passes when no eye or nose fixes the head position; only 'badge with mark' (precision 1.00) is used on generated videos.
- 'spot off-colour' has no real ground truth: real clips only show it never fires (0 of 1,260 frames). Its recall is unknown; it only covers warm colours (hue 20-70 deg, e.g. the mustard patches seen at step 3,000), not e.g. a light-blue patch.
- Spot side is decided only when a spot and the nose are both found and > 6 px apart; at step 1,500 that is 86 frames, at 3,000 208 frames, from few clips, hence the wide intervals.
- The visibility model is trained on real renders; generated pupB fur is a more saturated blue, so the fur box / eye / nose features can shift. Its held-out real accuracy for the badge (0.94) is only 0.04 above always answering 'visible' (0.90), so the badge visible-only rate adds little beyond the raw rate.
