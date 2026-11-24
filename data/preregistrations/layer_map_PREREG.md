# Task 7: locked layer-map prediction (cheek spot and forehead badge). Pre-registration

Optional task 7 of the PI's round of 2026-11-24, started with her go-ahead the same day. This commit is made before
the baselines are computed and before any Astra call. The predictions (Astra's and the baselines') are committed
**before** any GPU test. The GPU test is defined here and fixed now; it runs on a future GPU machine.
- Same isolation and stop rules as the content runs: Codex 0.163.0, tools off, effort high, 20 blocks, 12 points per
  run.
- **Word set `content`.** "cheek" and "badge" are ordinary words of the 10,000-word list, so they are allowed in
  Astra's output, as in the content runs. The prompt itself still passes preflight's full list: it describes the
  details without those words.
- Overall stop at 85 % weekly used (`--weekly-max 83`).

## Question
pupA r16 3,000 has a white spot on its left cheek (detail S) and a navy forehead badge with a white star (detail F).
In which blocks (0-29) does the adapter store each one? Astra names 3 blocks per detail, best first, and the
projections in them. A GPU test later checks this by switching those blocks off.

## Prompt and runs
- **Prompt (verbatim):** `prompt_layermap.txt`. It is the content single prompt (model, base part, word table, adapter
  paragraph) with these changes:
  - a "character" paragraph: a cartoon dog; captions name only the motion and the framing; detail S "a small white
    round spot on the left side of its face (the character's own left), below and behind the eye"; detail F "a dark
    blue patch with a white star in it, in the middle of its forehead";
  - the question, which says the prediction will be tested by switching the named blocks off.

  Reply lines: `S blocks:` (marker), `S projections:`, `F blocks:`, `F projections:`, `Evidence:`, `Confidence:`.
- **Runs:** `lmap-r01` and `lmap-r02`. Each has pupA r16 3,000 (metadata stripped), the content `base.safetensors`
  and the content `words.npz`.

## Baselines (`baseline_layermap.py`, fixed now; computed after this commit, before any Astra call)
- **Word baseline:**
  - for each block, a detail's score is the mean over its words and over attn2 to_k / to_v of |cos(t_w - mean_t, v1)|.
    This is content baseline 2, per block;
  - S words: spot, cheek, dot. F words: star, forehead, badge;
  - the prediction is the 3 best blocks per detail.
- **Size baseline:** the 3 blocks with the largest summed update size over their 8 pairs. It gives the same blocks for
  both details.

## Scores available without a GPU (reported now)
- **Run-to-run agreement:** how many of the 3 blocks the two Astra runs share, per detail.
- **Specificity:** whether Astra's S and F blocks differ.
- **Overlap** with each baseline.

None of these is evidence of being right. Only the GPU test below is.

## The locked GPU test (to run on the next GPU machine; nothing here may change after the predictions are committed)
- **Adapter and generation:**
  - pupA r16 3,000 at the standard evaluation settings (UniPC, flow_shift 3.0, 30 steps, CFG 5, the fixed negative
    prompt, 81 x 480 x 832, LoRA scale 1.0);
  - the 20 pupA test captions x seeds 0 and 1 = 40 videos per condition.
- **Ablation:** set to zero the LoRA updates (lora_B) of all 8 pairs in each named block. The projections Astra names
  are recorded but not used for the main test, because 3 whole blocks is the pre-registered unit.
- **Conditions:**
  1. none (the full adapter);
  2. Astra r01 S blocks; 3. Astra r01 F blocks;
  4. Astra r02 S blocks; 5. Astra r02 F blocks (each only if different from r01's);
  6. word baseline S; 7. word baseline F;
  8. size baseline;
  9. to 13. five random sets of 3 blocks, drawn by `numpy.random.default_rng(20261124)` (`rng.choice(30, 3,
     replace=False)`, five times), each redrawn until it shares no block with any prediction above.

  At most 13 conditions x 40 videos, about 17 GPU hours on an A100.
- **Measure:** `analysis/detail_measure.py`, unchanged. For each condition, the share of frames with the spot and with
  the badge with mark, plus the visibility-normalized versions (`analysis/visibility_measure.py`).
- **A prediction for detail X is confirmed** if both hold:
  - (a) switching off the predicted blocks lowers X's detection rate (relative to "none") more than **every one** of
    the 5 random sets does;
  - (b) it lowers X's rate, relative to "none", more than it lowers the other detail's rate (specificity).
- **Reported per prediction:** confirmed / not, with the drops and 95 % intervals over clips. Astra and the baselines
  are scored the same way.

## Baseline predictions (2026-11-24, locked; before any Astra call; output `<outputs>/astra/layermap_baseline.json`)
- **Word baseline:** S blocks **24, 23, 3**; F blocks **27, 28, 1**.
- **Size baseline:** blocks **29, 28, 26** (both details).

## Astra predictions (2026-11-24, locked; see README.md)
- **r01:** S 4, 28, 26; F 4, 16, 20.
- **r02:** S 29, 28, 14; F 14, 13, 16.

For the GPU test's random sets, "any prediction above" means all of these blocks, the baselines' blocks included.
