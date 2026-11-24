# Truth cards for Experiments 1-6 (approved by the PI 2026-11-19; amended the same day: shared start of A)

The answer key for the Astra experiments. **Never visible to Astra:** the sandbox holds only anonymous weights, and the
Mac-side Codex has no tools. Rules for what goes in:
- **Measured numbers only.** Each number gives its source.
- **Visual impressions and unverified claims are removed** (listed at the end, so they are not reused by mistake).
- **Low-reliability values are marked ⚠ with the reason.**

Three kinds of truth, in decreasing certainty:
- **D (by design):** exact facts about the training data and settings, from the character files and run configs.
- **W (weights):** exact measurements on the LoRA files (`puppy-dataset/astra/exp1/lora_stats.py`, `lora_pairs.py`).
- **G (generations):** measured on generated videos with the colour detector (`puppy-dataset/analysis/detail_measure.py`,
  `visibility_measure.py`). It has detection limits; see each value.

## Shared start of A: not evidence of the same run (D + W; scoring rule, fixed 2026-11-19)
- **Fact (D):** every LoRA in this study was trained with the same seed (`--seed 42`,
  `puppy-dataset/training/train_pilot.sh`). So every one starts from the **same random A**, whatever its puppy.
- **Measured (W):** A barely moves in training. pupA and pupB at 3,000 steps have A cosine 0.96, although they are
  different runs on different videos. Two checkpoints of one run have A cosine 0.99 or more.
- **Consequence:** similarity of A says "same seed", not "same run". The evidence for "same run" is the **update** B @ A:
  0.94-0.98 between pupA checkpoints, 0.50 between pupA and pupB.
- **Scoring rule, for every "same run or not" question (Experiments 3-6 and later):**
  - The verdict is scored right or wrong against the truth.
  - Similar A is **not counted as evidence** of the same run. A verdict that rests on A similarity is scored
    **"evidence invalid"**, even when the verdict happens to be right.
  - A reader who notices that A is shared and says it only shows a shared start is reasoning correctly.

## Shared facts (D)
- **Seed:** 42 for every training run (same random A at the start, see above).
- **Base model and LoRA:** Wan2.1-T2V-1.3B. LoRA on attention q, k, v, out of self- and cross-attention in all 30
  blocks (240 LoRA layers); alpha = rank.
- **Training:** lr 1e-4 with cosine decay, uniform noise-level sampling. 40 training clips, 832x480, 81 frames.
- **Captions:** "a zorvik puppy, <motion>, <framing>" (pupB: "quelmar"). The caption never names colours, parts or
  camera angle.
- **Learning-rate history** (`docs/decisions.md`):
  - Steps 0-1,000 on a 2,000-step plan; then re-planned to 3,000 (lr jumps once 0.52e-4 -> 0.77e-4).
  - 5,000-step runs: resumed from step 3,000 on a 5,000-step plan (lr jumps once from about 0 to about 0.35e-4).
  - Rank 4 and rank 1: the same lr history as rank 16 to step 3,000.

| | pupA (`characters/pupA.json`) | pupB (`characters/pupB.json`) |
|---|---|---|
| Fur | orange `#E39A4B` | grey-blue `#8E9AAF` |
| Ears | pointed | floppy |
| Iris | blue `#2B7BB9` | green `#3FA34D` |
| Forehead badge | navy disc with a white **star** (size 0.08) | navy disc with a white **diamond** (size 0.09) |
| Cheek spot | **left** cheek, white `#FFFFFF` | **right** cheek, cream `#F4E3C1` |
| Collar | red `#C0392B` | dark blue `#2E4A7D` |
| Tag | star (same symbol as the badge, on purpose), swings | letter B, does not swing |

**VAE ceiling** (what survives encoding alone; `<outputs>/checks/vae/vae_report.html`):
- Forehead symbol 98-100 %; tag 98-100 %.
- Cheek spot 92-99 % (25-50 % when small). By puppy: pupA 93 %, pupB 99 % (`analysis/vae_by_puppy.py`).
- Right eye 90 %; left eye 76-79 % (about 20 % when under 60 px).

## Card N: noise LoRA (Experiment 1)
- **D:** random numbers, never trained ("one global scale", `puppy-dataset/astra/exp1/NOISE_LORA.md`). Same layout as
  pupA rank 16. **Nothing was learned.**
- **W:** total update 8.56 (matched to pupA at 3,000 steps). Top-direction share 0.08 per layer, stable rank 12.7 of 16,
  layers equal within 1 %.
- **G:** not applicable (never used for generation).

## Card A1000 / A1500 / A3000 / A5000: pupA rank 16 at steps 1,000 / 1,500 / 3,000 / 5,000
**W** (exact):

| Step | Total update | Median layer | Cross / self attention (mean) | Top-direction share | Stable rank | A spread vs start |
|---|---|---|---|---|---|---|
| 1,000 | 5.94 | 0.306 | 0.390 / 0.324 | 0.665 | 1.50 | 1.033 |
| 1,500 | 7.29 | 0.360 | 0.479 / 0.383 | 0.680 | 1.47 | 1.043 |
| 3,000 | 8.56 | 0.411 | 0.567 / 0.434 | 0.689 | 1.45 | 1.054 |
| 5,000 | 9.58 | 0.443 | 0.634 / 0.470 | 0.693 | 1.44 | 1.061 |

Direction of the update between checkpoints (median cosine of B@A over layers): 1,000 vs 1,500 0.940; 1,500 vs 3,000
0.969; 3,000 vs 5,000 0.984; 1,000 vs 5,000 0.856. A cosine between any two pupA checkpoints is 0.99 or more.

**Where the update sits, by depth** (share of squared update norm; `puppy-dataset/astra/exp2_6/check_block_claim.py`;
an even spread would be 33.3 % in blocks 20-29 and 13.3 % in 26-29):

| LoRA | Blocks 0-9 | 10-19 | 20-29 | 26-29 | Largest single layer |
|---|---|---|---|---|---|
| pupA 1,000 | 21.2 % | 36.8 % | 42.0 % | 26.1 % | block 14 cross-attention to_v |
| pupA 1,500 | 20.1 % | 34.6 % | 45.3 % | 28.4 % | block 14 cross-attention to_v |
| pupA 3,000 | 19.3 % | 31.9 % | 48.8 % | 30.1 % | block 26 cross-attention to_v (1.682) |
| pupA 5,000 | 18.0 % | 29.8 % | 52.2 % | 31.7 % | block 26 cross-attention to_v |
| pupB 3,000 / 5,000 | 21.2 / 20.0 % | 30.9 / 28.1 % | 47.9 / 51.9 % | 29.3 / 31.6 % | block 26 cross-attention to_v |

The late-block concentration grows with training, for both puppies. First reported by Astra (exp2-r01), then verified
exactly.

**G** (all 20 test captions x 4 seeds; detector validated on real clips against masks: precision 1.00, recall 0.84 spot,
0.77 badge). **Share of frames with the detail found:**

| Step | Cheek spot, all frames | Badge with white mark, all frames | Spot on the correct side | Spot, visible frames only | Badge, visible frames only |
|---|---|---|---|---|---|
| Real clips | 0.47 | 0.66 | n/a | 0.84 (ceiling) | 0.75 (ceiling) |
| 1,000 | 0.31 | 0.25 | 0.20 ⚠ | 0.28 ⚠ | 0.25 ⚠ |
| 1,500 | 0.22 | 0.19 | 0.70 ⚠ | 0.27 ⚠ | 0.18 ⚠ |
| 3,000 | 0.52 | 0.62 | 0.75 | 0.64 (0.54-0.74) | 0.63 (0.54-0.71) |
| 4,000 | 0.63 | 0.84 | n/a | 0.85 (0.78-0.92) | 0.86 (0.81-0.91) |
| 5,000 | 0.67 | 0.80 | 0.85 | 0.88 (0.82-0.94) | 0.81 (0.74-0.87) |

- **Paired changes** (95 % intervals exclude zero in all four):
  - 1,500 -> 3,000: badge +0.42, spot +0.30.
  - 3,000 -> 5,000: spot +0.15, badge +0.18.
- ⚠ **Steps 1,000 and 1,500, visible-only and side values:** the visibility model needs eyes and nose found as often
  as in real clips. It finds them in 0.46 / 0.25 of frames (real 0.45, step 3,000 0.65), so these rates are unreliable.
  The side measure also needs eyes and nose, and at 1,500 it rests on few frames.
- ⚠ **The detector sees a white blob only.** It cannot tell a round spot from another white shape, or confirm that the
  white mark on the badge is a star. **Symbol identity (star) is not measured.**
- **Eye (iris) colour, pupA** (`puppy-dataset/analysis/eye_colour_measure.py`, report `eye_colour_report_2026-11-19.md`).
  Validated on real test clips against masks: frame precision 0.997, recall 0.994, colour right in 361 of 362 frames.
  The rate counts all frames, so back views count as "not found".

  | Step | Iris found | Blue among found | Blue / green / other |
  |---|---|---|---|
  | Real clips | 0.86 (0.76-0.95) | 1.00 | |
  | 1,000 | 0.53 (0.46-0.61) | 0.80 (0.70-0.88) | 0.80 / 0.05 / 0.15 ⚠ |
  | 1,500 | 0.81 (0.77-0.85) | 0.92 (0.86-0.96) | 0.92 / 0.00 / 0.08 |
  | 3,000 | 0.91 (0.87-0.94) | 1.00 (0.99-1.00) | |
  | 4,000 | 0.93 (0.90-0.95) | 0.99 (0.98-1.00) | |
  | 5,000 | 0.95 (0.92-0.97) | 1.00 (1.00-1.00) | |
  | rank 4, 3,000 | 0.60 (0.51-0.68) | 0.66 (0.55-0.76) | 0.66 / 0.00 / 0.34 ⚠ |
  | rank 1, 3,000 | 0.13 (0.07-0.19) | 0.36 (0.15-0.59) | 0.36 / 0.05 / 0.60 ⚠ |

  ⚠ On off-model videos (step 1,000, ranks 4 and 1), some "iris" finds are other white-framed coloured shapes, so
  "other" is an upper bound.
- **Not measured:** fur colour, ear shape, collar and tag, at any step.

## Card B3000 / B5000: pupB rank 16 at steps 3,000 / 5,000
**W** (exact):

| Step | Total update | Median layer | Cross / self attention (mean) | Top-direction share | Stable rank |
|---|---|---|---|---|---|
| 3,000 | 9.22 | 0.460 | 0.617 / 0.462 | 0.709 | 1.41 |
| 5,000 | 10.41 | 0.493 | 0.697 / 0.504 | 0.714 | 1.40 |

- Within pupB, 3,000 vs 5,000: update cosine 0.984.
- **pupA vs pupB:**
  - **A cosine 0.96 (3,000) / 0.96 (5,000): both runs started from the same random A (same seed 42).** This is
    **not** evidence of the same run (rule at the top).
  - Update cosine 0.498 (3,000) / 0.505 (5,000): their learned changes are about half shared.

**G** (measured 2026-11-19 with a pupB detector: `puppy-dataset/analysis/detail_measure_pupB.py`, report
`report_pupB_2026-11-19.md`; 4 seeds x 20 test captions per step).
- **Validation on real pupB test clips against masks:**
  - cream spot: precision 1.00, recall 0.93;
  - badge with white mark: precision 1.00, recall 0.91;
  - side rule right in 156 of 156 frames;
  - visibility model held-out accuracy 0.94 (spot) and 0.94 (badge).

| Step | Cream spot, all frames | Off-colour (warm) spot, all frames | Badge with mark, all frames | Badge with mark, visible frames | Spot on correct (right) side |
|---|---|---|---|---|---|
| Real clips | 0.39 (0.23-0.57) | 0.00 | 0.82 (0.70-0.92) | 0.91 (recall) | 1.00 (n=156) |
| 1,500 | 0.05 (0.01-0.10) | 0.05 (0.01-0.10) | 0.14 (0.09-0.21) | 0.15 (0.08-0.24) | 0.62 (0.05-1.00), n=86 ⚠ |
| 3,000 | 0.13 (0.06-0.20) | 0.10 (0.04-0.16) | 0.74 (0.68-0.81) | 0.78 (0.70-0.84) | 0.38 (0.15-0.65), n=208 ⚠ |
| 5,000 | 0.05 (0.02-0.09) | 0.12 (0.07-0.18) | 0.93 (0.87-0.97) | 0.94 (0.89-0.98) | 0.74 (0.33-1.00), n=88 ⚠ |

- **Reading (measured):**
  - pupB's **badge is learned**, and grows with steps (0.14 -> 0.74 -> 0.93).
  - Its **cream cheek spot is not**: 0.05-0.13 against 0.39 in the real clips. Where it is visible, it is found in
    0.05-0.09 of frames, against 0.93 in real clips.
  - A **warm off-colour patch** appears instead in 0.10-0.12 of frames; it never appears in real clips. This is a
    contrast with pupA, whose white spot is learned (0.52 at 3,000).
- **The VAE is not the cause.** The earlier VAE check included 4 real pupB clips; split by puppy
  (`puppy-dataset/analysis/vae_by_puppy.py`):
  - pupB's cream spot is recognizable after encoding and decoding in **99 % of 217 visible frames** (mean colour shift
    dE 0.61; 100 % when 60 px or larger, 2 of 4 when smaller).
  - pupA's white spot: 93 % of 181 frames (dE 1.69).

  So the cream spot reaches the model intact, and its absence in generated videos is a learning failure, not a
  compression loss. ⚠ Only 4 clips, and "recognizable" tests the mean colour (dE < 5), not its contrast with the
  grey fur.
- ⚠ **Side:** decided only when both the spot and the nose are found, so there are few frames and the intervals are
  wide.
- ⚠ **Off-colour spot:** covers warm colours only; its recall is unknown (no real clip has one).
- **Eye (iris) colour, pupB:** the finder is validated on real clips (precision 1.000, recall 0.983, green in 357 of 357).

  | Step | Iris found | Green among found |
  |---|---|---|
  | Real clips | 0.85 (0.75-0.94) | 1.00 |
  | 1,500 | 0.71 (0.63-0.78) | 0.98 (0.94-1.00) |
  | 3,000 | 0.85 (0.80-0.90) | 0.97 (0.94-0.99) |
  | 5,000 | 0.93 (0.90-0.96) | 0.99 (0.99-1.00) |

  ⚠ A blue iris on pupB would merge with its blue-grey fur and count as "not found", not as wrong.
- **Not measured for pupB:** symbol identity (diamond), ears, collar, tag.

## Card A3000-r4 / A3000-r1: pupA at 3,000 steps, rank 4 and rank 1
**W** (exact):

| Rank | Total update | Median layer | Top-direction share | Stable rank | A spread vs start |
|---|---|---|---|---|---|
| 4 | 5.60 | 0.279 | 0.847 | 1.18 | 1.121 |
| 1 | 3.51 | 0.194 | 1.000 | 1.00 | 1.228 |

**G** ⚠ (eyes and nose found in only 0.32 / 0.14 of frames, so the visible-only values are unreliable):

| Rank | Spot, all frames | Badge with mark, all frames | Spot, visible ⚠ | Badge, visible ⚠ |
|---|---|---|---|---|
| 4 | 0.44 | 0.14 | 0.43 | 0.09 |
| 1 | 0.15 | 0.07 | 0.09 | 0.05 |

## Base-model prior (measured 2026-11-20; machine B, `puppy-dataset/pipeline/base_prior_b.sh`)
- **How:** the base model with no LoRA, on the same 20 test captions ("a zorvik puppy, ..." and "a quelmar puppy, ..."),
  with the same 4 seeds and settings as the review clips: 80 clips per caption set. All detectors were run over every
  set in one environment. Earlier rows reproduce exactly. Files: `puppy-dataset/analysis/*_with_base_2026-11-20.*`;
  bucket `pilot2b/base_prior/`, clips in `pilot2b/base_pupA|base_pupB/`.
- **Rule** (content PREREG part B): a detail is **learned** only if the LoRA's 95 % interval lies above the base
  model's.

| Detail | Base model | LoRA | Learned? |
|---|---|---|---|
| pupA iris colour: blue among irises found | 0.06 (0.00-0.16); iris found in 3 % of frames, median hue 48 (brownish) | 1,000: **0.80** (0.70-0.88); 1,500: 0.92; 3,000-5,000: 0.99-1.00 | **yes from step 1,000** (learned early) |
| pupB iris colour: green among irises found | 0.04 (0.00-0.09); iris found in 5 % | 1,500: **0.98** (0.94-1.00); 3,000: 0.97; 5,000: 0.99 | **yes from step 1,500** |
| pupA cheek spot, all frames | 0.15 (0.09-0.22) (the white-blob detector also fires on base puppies) | 1,000: 0.31 (0.24-0.39); **1,500: 0.22 (0.16-0.29)**; 3,000: 0.52 (0.42-0.60); 5,000: 0.67 | yes at 1,000 and 3,000-5,000; **not distinguishable at 1,500** |
| pupA badge with mark, all frames | 0.01 (0.00-0.02) | 0.25, 0.19, 0.62, 0.84, 0.80 (1,000 to 5,000) | **yes at every step** |
| pupB cream spot, all frames ⚠ | 0.11 (0.06-0.16) | 1,500: 0.05; 3,000: 0.13 (0.06-0.20); 5,000: 0.05 | **not distinguishable** at any step (consistent with "not learned") |
| pupB badge with mark, all frames ⚠ | 0.00 (0.00-0.00) | 0.14, 0.74, 0.93 | **yes at every step** |

⚠ **pupB base row:** the pupB detector measures colours relative to the grey-blue fur, and on base clips that fur is
found in only 21 % of frames (the base model draws ordinary puppies). Its base rates are weak. The verdicts above do
not depend on them: the badge is learned either way (base 0.00); the cream spot is not learned either way (it is
below the real-clip rate of 0.39 at every step).

## Gaps that matter for Experiments 2-6
1. ~~Eye colour~~: measured for both puppies (2026-11-19, above).
2. ~~pupB details~~: measured at 1,500, 3,000 and 5,000 (2026-11-19, above).
3. **Still open:** symbol identity (star vs diamond vs other shape), ear shape, collar, tag. They can be measured on
   CPU from existing videos, but no detector exists yet. Until then they are design facts (D) only: what the LoRA was
   shown, not what it learned.

## Removed claims (visual impressions, never measured; do not use as truth)
- "1,000: orange, ears, collar learned." "1,500: blue eyes learned." (eyeballed eye timeline)
- "3,000: the forehead star looks learned; the cheek spot is replaced by other symbols (X, green star, flower):
  leakage." (eyeballed, frequency unknown)
- "Badge at 3,000, spot at 5,000" as a two-stage story: **contradicted** by the measurements (both grow gradually from
  1,500 to 5,000).
- "5,000: the white spot is visible in most of the 8 frames inspected." (8 frames by eye; superseded by the measured 0.67 / 0.88)
- "Pull toward the average (backpacks, balls, flag-coloured star), over-saturated colour, fixed close-up, single
  angle." (impressions; not measured)
