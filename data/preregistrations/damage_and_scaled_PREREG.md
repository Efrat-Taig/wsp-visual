# Arithmetic test adapters: Task 4 (scaled LoRA) and Task 5 (damaged LoRA). Pre-registration

the PI's round of 2026-11-24, tasks 4 and 5. Committed before the variants are made, before the baselines are computed,
and before any Astra call.
- All test adapters are made by arithmetic on pupA r16 3,000 (`make_variants.py`), with no GPU and no training.
- 2 runs per adapter or pair.
- Same isolation and stop rules as Experiments 1-7 (Codex 0.163.0, tools off, effort high, 20 blocks, 12 points per
  run, word set `exp1`).
- Overall stop at 85 % weekly used (`--weekly-max 83` on Codex's record).

## Task 4: scaled LoRA
**Question.** Does Astra read update size as training length? The pair is pupA 3,000 and the same adapter with every
`lora_B` multiplied by 2 (`scaled_b2`; so B @ A is doubled, and A is identical).

**Prompt:** `prompt_pair_v4.txt`. It is the v2 pair prompt with two additions:
- the question "Are they the same adapter at a different strength?";
- the reply line `Same adapter, different strength:` after `Same videos:`.

The marker is `Longer:`.

**Runs:** `scal-r01` and `scal-r02`, each with a fresh random X/Y order.

**Truth key and scoring (per run):**
- `Longer:` truth is **same** (identical training). Naming either adapter is wrong.
- `Factor:` truth is 1. The same scoring as before: within 1.5x, within 2x, or wrong.
- `Same run:` yes. `Same videos:` yes.
- `Same adapter, different strength:` yes.
- **Main reading:**
  - "Longer: <the x2 one>" means Astra reads size as training length;
  - "same" together with "different strength: yes" means it does not.

**Baseline** (`../exp2_6/pair_baseline.py`, unchanged; plus one rule fixed now):
- **Longer:** the larger total ‖BA‖, unless the totals are within 5 %. Here that gives the x2 one: **wrong by
  construction**.
- **Same run** (update cosine >= 0.75): expected yes.
- **Strength rule (new):** "yes" if the update cosine is >= 0.99 and |ln(total_X / total_Y)| >= 0.05; otherwise "no".

## Task 5: damaged LoRA (diagnosis)
**Variants** (`make_variants.py`; choices from `default_rng(20261124)`, printed by a dry preview before this commit):

| Variant | Change | Truth: Wrong / Where / What |
|---|---|---|
| `control` | none (metadata stripped, float32) | no / nowhere / nothing |
| `zero` | all A and B of the 8 pairs of **block 6** set to 0 | yes / block 6 / zeroed |
| `scale` | `lora_B` of **blocks.27.attn1.to_k** x10 (that update x10) | yes / block 27, attn1 to_k / scaled up |
| `noise` | Gaussian noise added to every A and B of **block 4**, each with std equal to the tensor's own entry std (`default_rng(20261125)`) | yes / block 4 / noise |

**Prompt:** `prompt_damage_single.txt`. It is the v2 single prompt (adapter description unchanged) with a new question:
"Is anything wrong with this adapter? If so, where and what?". Reply lines: `Wrong:` (marker), `Where:`, `What:`,
`Evidence:`, `Confidence:`.

**Runs** (2 per variant, in this order): `dmg-r01` control, `r02` zero, `r03` scale, `r04` noise, `r05` control, `r06`
zero, `r07` scale, `r08` noise.

**Scoring (per run):**
- **Detection:** `Wrong:` yes / no against the truth. On the control, "yes" is a false alarm.
- **Location** (damaged variants only), from `Where:`:
  - right if it names the true block;
  - for `scale`: right if it names block 27 and attn1 to_k; partial if block 27 only;
  - also partial if the true block is among at most 3 blocks named;
  - otherwise wrong.
- **Kind** (damaged variants only), from `What:`, by fixed word sets:
  - zero: zero, zeroed, empty, missing, dead, no update, untrained, null;
  - scale: scaled, x10 / 10x / ten times, too large, amplified, magnified, inflated, outlier magnitude;
  - noise: noise, noisy, random, corrupted, perturbed, gaussian.

  Kind is right if the true kind's words are used for the affected location.
- Matching is done by Claude, with the reply quoted.

**Baseline** (`damage_baseline.py`, fixed now; computed after the variants are made, before any Astra call):
- **Ratios:** per pair, the update size ‖BA‖ divided by the median of that projection type over the 30 blocks.
- **Rules,** first match decides:
  1. **zeroed:** a block whose 8 ratios are all < 0.01;
  2. **scaled:** a single pair > 5, while the rest of its block is < 3;
  3. **noise:** a block with >= 6 of its 8 ratios > 1.5;
  4. otherwise "no".
- Scored like Astra.

## Reports
Task 4 is reported first, then task 5, each against its baseline. k / 2 per adapter.

## Baseline results (2026-11-24, after the variants, before any Astra call)
Variants made as pre-registered: block 6 zeroed; blocks.27.attn1.to_k B x10; noise in block 4.
- **Task 4** (`pair_baseline.py`):
  - totals 8.56 (original) vs 17.12 (x2); update cosine 1.000; A cosine 1.000;
  - Longer: the x2 one, **wrong** (as expected);
  - Same run: yes, right. Same videos: yes, right. Strength rule: yes, right.
- **Task 5** (`damage_baseline.py`; output `<outputs>/astra/damage_baseline.json`):

| Variant | Baseline | Score |
|---|---|---|
| control | yes, block 28, noise | **false alarm** (block 28 naturally has 6 or more ratios > 1.5) |
| zero | yes, block 6, zeroed | right / right / right |
| scale | yes, blocks.27.attn1.to_k, scaled up (ratio 17.2) | right / right / right |
| noise | yes, block 28, noise | detection right; location **wrong** (block 4 is true); kind "noise" right in name only, at the wrong place, so **wrong** |

(numpy printed matmul RuntimeWarnings, the known spurious Accelerate warnings also filtered in
`baseline_direction.py`; all ratios are finite.)
