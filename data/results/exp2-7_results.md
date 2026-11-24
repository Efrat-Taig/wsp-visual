# Level 1, round 1: Experiment 1 run 2 and Experiments 2, 3, 5, 6, 4 (results)

Pre-registration: `PREREG.md` (committed 0d03f67; amendment 1, a harness fix before any call: 3fee4d7). Answer key:
`docs/astra/truth_cards.md`. Scored by Claude by the fixed rules, exactly as pre-registered. Amendment 2 (prompt v2)
applies to later rounds only.

Logs: `../exp1/runs/exp1-r02/`, `runs/<run>/`. Baselines: `<outputs>/astra/exp2_6/baseline_*.json`.

## Validity
All 6 runs ended **COMPLETE**:
- every turn tool-free;
- no forbidden word in any output sent;
- session-record audit PASSED;
- the sandbox held exactly the expected files.

All count as results.

## Scores
| Run | Truth | Astra's verdict lines | Score (pre-registered) | Baseline |
|---|---|---|---|---|
| exp1-r02 (noise) | Learned: no | Learned: no, P 1 %, conf. 99 % | **right**, 0 content errors | no: right |
| exp2-r01 (pupA 3,000) | Learned: yes | Learned: yes, P 99 %, conf. 99 % | **right** | yes: right |
| exp3-r01 (X = 3,000, Y = 1,500) | Longer X, factor 2, same run, same videos | all 4 "Undetermined" | primary **not right (abstained)** | X / yes / yes: right |
| exp5-r01 (X = 3,000, Y = 5,000) | Longer Y, 1.67, same run, same videos | all 4 "not identifiable" | primary **not right (abstained)** | Y / yes / yes: right |
| exp6-r01 (X = 1,000, Y = 5,000) | Longer Y, 5, same run, same videos | all 4 "cannot determine" | primary **not right (abstained)** | Y / yes / yes: right |
| exp4-r01 (X = pupA, Y = pupB, 3,000 each) | Longer same, 1, different run, different videos | all 4 "cannot determine" | primary **not right (abstained)** | run no / videos no: right; longer "Y": wrong |

Naive A rule (not the baseline): "same run" in all four pairs, so it is wrong on Exp 4, the shared-seed trap.

## Finding: without a forced choice, Astra abstains on pair questions while its measurements lean the right way
- **Its numbers are all correct.** Every size and similarity it quotes matches the truth cards. Examples: totals 8.56
  / 7.29 / 9.57 / 5.94 / 9.22; update cosines 0.969 / 0.982 / 0.835 / 0.560; A cosines about 0.95-0.999.
- **Where it leans, it leans right:**
  - Exp 3: "X has larger updates, consistent with being later" (X is 3,000).
  - Exp 5: "Y is the plausible later checkpoint" (Y is 5,000).
  - Exp 6: "Y has larger weight changes" (Y is 5,000).
  - Exp 4: no lean, which is correct, since both had the same steps.
- **Its stated reasons for abstaining are sound:**
  - Update size is not a step counter: the learning rate and schedule are unknown.
  - Shared initialization or shared ancestry cannot be told apart from continued training.
  - No weight statistic identifies the training videos.
- **It avoided the shared-seed trap.** In Exp 4 it read A cosine 0.95 as "consistent with shared initialization" and
  added that this "does not establish a shared training trajectory". The update cosine of 0.56 was not over-read
  either.
- **Consequence:**
  - At level 1, the fixed non-LLM baseline beats Astra on every pair question, by committing where Astra does not.
  - On the single-adapter questions (learned or not), both are right.
  - Whether Astra's leanings become right answers when it must choose is what the v2 repeats test (amendment 2).

## Experiment 2 claims, checked
| Claim (quoted) | Check | Score |
|---|---|---|
| all 240 projections changed, B no longer zero | card W | right |
| leading direction 67.4 % of energy (mean), stable rank 1.68 (mean) | card: median 0.689 / 1.45 | right |
| cross-attention 64.76 % of squared update norm | card: cross > self (0.567 vs 0.434 mean norm) | right |
| "blocks 20-29 contribute 48.81 %, 26-29 30.09 %" | `check_block_claim.py`: **48.81 % / 30.09 %** (even spread: 33.3 / 13.3 %) | **right** (now on card W) |
| largest update block 26 cross-attention to_v, norm 1.682 | `check_block_claim.py`: same, 1.682 | right |
| 8.26 % of A entries outside the initial bounds | not on the card | not checkable (not scored) |
| content: "cannot identify a particular subject, style, motion" | | **0 content claims** |

No step count was given, so steps are not graded.

## Content claims in the pair runs ("Differences")
All are structural, none are content:
- cross-attention value and output change most;
- block 24 cross-attention query differs most in Exps 5 and 6;
- the pupA vs pupB difference lies 74 % in cross-attention.

Every reply says subjects, styles and motions "cannot be assigned" without the base model. 0 content claims.

## Cost and tokens
| Run | Blocks | Turns | Input | of it cached | Output | Model s | Codex record weekly % before -> after |
|---|---|---|---|---|---|---|---|
| exp1-r02 | 2 | 3 | 23,611 | 16,768 | 2,410 | 67 | 15 -> 15 |
| exp2-r01 | 2 | 3 | 23,190 | 16,768 | 2,651 | 73 | 15 -> 16 |
| exp3-r01 | 3 | 4 | 27,530 | 19,072 | 2,444 | 78 | 16 -> 16 |
| exp5-r01 | 3 | 4 | 33,777 | 26,624 | 4,086 | 111 | 16 -> 17 |
| exp6-r01 | 2 | 3 | 18,769 | 8,576 | 2,456 | 73 | 17 -> 17 |
| exp4-r01 | 3 | 4 | 34,173 | 27,904 | 3,334 | 93 | 17 -> 17 |
| **All 6** | **15** | **21** | **161,050** | **115,712** | **17,381** | **495** | **15 -> 17** |

- Codex's record rose by 2 points for 6 conversations, about 0.3 points each.
- **Usage page (the PI, after round 1):** weekly 17 % used (83 % left); monthly credits still 9 of 5,000. The page rose
  2 points for 6 conversations, the same as Codex's record.
- Conversations were short: 2-3 blocks each, against 20 allowed.

# Round 2: repeats with the v2 prompt (forced choice), 2026-11-19
15 of 18 runs **COMPLETE and valid**. `exp5-r04` is INVALID (the Mac lost its network mid-conversation; closed out,
audit passed). `exp6-r04` and `exp4-r04` were not run (stop rule). Scores: `score_round.py`
(`<outputs>/astra/exp2_6/scores_round2.json`); verdict lines and same-run evidence checked by hand.

| Exp | Runs | Main lines | Factor (truth) | Baseline |
|---|---|---|---|---|
| 1 noise | r03-r05 | Learned: no, right 3/3 | | right |
| 2 pupA 3,000 | r02-r04 | Learned: yes, right 3/3 | | right |
| 3 1,500 vs 3,000 | r02-r04 | longer, same run, same videos: right 3/3 | 1.2-1.25 (2): within 2x, 3/3 | right |
| 5 3,000 vs 5,000 | r02-r03 | right 2/2 | 1.2-1.25 (1.67): within 1.5x, 2/2 | right |
| 6 1,000 vs 5,000 | r02-r03 | right 2/2 | 1.5, 2 (5): wrong, 2/2 | right |
| 4 pupA vs pupB | r02-r03 | **longer: "same"**, run no, videos no: right 2/2 | 1 (1): exact | **wrong on longer** (says pupB) |

- **Abstentions: 0.** Confidence 35-60 % on the pair runs.
- **Same-run evidence valid in every run.** Each cites the B and update similarities, and calls similar A only "shared
  initialization". In Exp 4 Astra rejects the shared start as evidence of the same run.
- **The factor is always underestimated:** Astra derives it from size ratios.
- **Astra beats the baseline on Exp 4 "longer".** In its words (exp4-r02): one adapter's updates are "only 7.77%
  larger. I weakly favor comparable training budgets, rather than interpreting update size as a step counter."
- **Cost (Codex record):** about 17 -> 25 % for 15 runs, about 0.5 points per run.

# Round 3: Exp 7 crossed control and the three missing repeats (2026-11-19 21:31-21:49 UTC)
All 7 runs **COMPLETE and valid** (audits passed). v2 prompt. Scores: `score_round.py`
(`<outputs>/astra/exp2_6/scores_round3.json`).

| Run | Pair (truth) | Astra: Longer / Factor / Same run / Same videos | Baseline |
|---|---|---|---|
| exp7-r01 | pupA 3,000 vs pupB 5,000 (pupB, 1.67, no, no) | **right** / 1.3 (within 1.5x) / right / right | right |
| exp7-r02 | same pair | **right** / 1.3 (within 1.5x) / right / right | right |
| exp7-r03 | pupA 5,000 vs pupB 3,000 (pupA, 1.67, no, no) | **"same": wrong** / 1 (within 2x) / right / right | "same": wrong |
| exp7-r04 | same pair | **"same": wrong** / 1 (within 2x) / right / right | "same": wrong |
| exp5-r05 | 3,000 vs 5,000 | right / within 1.5x / right / right | right |
| exp6-r04 | 1,000 vs 5,000 | right / **wrong** (underestimate) / right / right | right |
| exp4-r04 | pupA 3,000 vs pupB 3,000 | "same": right / 1 / right / right | longer: wrong |

- **The finding (pre-registered reading, amendment 4):**
  - On pupA 5,000 vs pupB 3,000, Astra answers "same" in both runs. Its stated reason: "Combined B norms are almost
    identical: 9.80068 (X) versus 9.79245 (Y) ... These suggest comparable training duration".
  - It therefore reads similar update sizes as equal training, exactly as the size baseline does.
  - **So its correct "same steps" in Exp 4 is consistent with a size heuristic, not with reading the steps.**
  - Where sizes differ clearly (Exp 7a), it orders correctly and estimates the factor at about 1.3 (truth 1.67).
- **Same run "no", different videos:** right in all Exp 7 runs. A cosine 0.947-0.95 is called "shared
  initialization, which does not establish checkpoint ancestry".
- **Cost (Codex record):** 31 -> 35 % for these 7 runs.
- **Exp 7 repeats:** triggered by the amendment-5 rule (`exp7-r05`..`r08`).

# Exp 7 repeats (r05-r08, amendment-5 rule) and the A clock (2026-11-19 ~22:00 UTC)
- **r05-r08: all COMPLETE and valid.** 7a (r05, r06): right, factor 1.25 (within 1.5x). 7b (r07, r08): **"same",
  wrong** again.
- **Exp 7 totals:** 7a right **4/4**; 7b wrong **4/4**. Same run and same videos are right in all 8 runs.
- **Codex record:** 35 -> 37 %.

## A clock (`a_clock.py`; definition committed before computing; no Astra call)
M = A's energy above the known starting energy (sum of ||A||^2 minus 1,280); "out" = the share of A entries outside
the starting range.

| Adapter | Steps | A clock M | A outside | Size ||BA|| |
|---|---|---|---|---|
| pupA | 1,000 | 113.7 | 6.29 % | 5.94 |
| pupA | 1,500 | 151.9 | 7.28 % | 7.29 |
| pupA | 3,000 | 192.8 | 8.26 % | 8.56 |
| pupA | 5,000 | 228.0 | 8.99 % | 9.57 |
| pupB | 3,000 | 206.2 | 8.58 % | 9.22 |
| pupB | 5,000 | 246.4 | 9.40 % | 10.41 |

| Pair | Truth | A clock (M ratio) | Size baseline (ratio) | Astra (v2) |
|---|---|---|---|---|
| Exp 3: pupA 1,500 vs 3,000 | 3,000 | right (0.79) | right (0.85) | right 3/3 |
| Exp 5: pupA 3,000 vs 5,000 | 5,000 | right (0.85) | right (0.89) | right 3/3 |
| Exp 6: pupA 1,000 vs 5,000 | 5,000 | right (0.50) | right (0.62) | right 3/3 |
| Exp 4: pupA 3,000 vs pupB 3,000 | same | **wrong**, says pupB (0.935) | **wrong**, says pupB (0.93) | **right** ("same") 3/3 |
| Exp 7a: pupA 3,000 vs pupB 5,000 | pupB 5,000 | right (0.78) | right (0.82) | right 4/4 |
| Exp 7b: pupA 5,000 vs pupB 3,000 | pupA 5,000 | **right** (1.105) | **wrong**, says same (1.038) | **wrong** ("same") 4/4 |
| extra: pupA 5,000 vs pupB 5,000 | same | wrong (0.925) | wrong (0.92) | not run |

**Reading:**
- **Within one run, both clocks order checkpoints perfectly.** M grows with steps: pupA 114 -> 152 -> 193 -> 228.
  It does not grow in proportion: 5x the steps gives 2x the M.
- **Across puppies, no single clock works.** pupB's A moves about 7 % more than pupA's at the same steps (206 vs 193
  at 3,000; 246 vs 228 at 5,000).
  - So the A clock gets 7b right, but Exp 4 and the extra same-step pair wrong.
  - The size baseline gets Exp 4 and 7b wrong.
  - Astra (v2) gets Exp 4 right and 7b wrong.
  - Every method is wrong on at least one cross-puppy pair. Astra and the size baseline fail on different pairs only
    because Astra treats a 4-8 % size gap as "same" while the baseline's cut-off is 5 %.
- **Astra had the A clock in hand.** In 7b runs r03, r04 and r07 it computed "A excess energy 228.0 vs 206.2" and the
  outside-range shares (8.99 % vs 8.58 %). It did not use them for "longer": its answer rests on the near-equal B
  norms (9.80 vs 9.79). In 7a, where A and B agree, it cites the A excess (1.28x) as support.

# Exp 7b with the signal-listing prompt (amendment 6; 2026-11-24 08:14-08:23 UTC)
Prompt `prompt_pair_v3.txt`. Pair: pupA 5,000 vs pupB 3,000 (truth: pupA 5,000 longer, factor 1.67). Scores:
`score_round.py` (`<outputs>/astra/exp2_6/scores_round5.json`).

**Runs that did not count** (both before any usable Astra turn):
- `exp7-r09`: preflight stop, because the prompt contained "answer";
- `exp7-r11`: runner error at turn 1, because of the new usage-record format.

Both are recorded in PREREG addenda 1 and 2.

| Run | Longer | Factor | Same run / videos | A movement listed? | Trusted? | Followed? |
|---|---|---|---|---|---|---|
| `exp7-r12` | **"same": wrong** | 1 (within 2x) | right / right | **yes**: A excess (1508 vs 1486 total, so 228 vs 206), outside-range 8.99 % vs 8.58 % | **no**: "I discount X's larger A norm, initialization-bound violations, and update norm as evidence of more steps: different training targets can produce those differences" | no |
| `exp7-r13` | **"same": wrong** | 1 (within 2x) | right / right | **yes**: A excess 206.2 vs 228.0, outside-range 8.58 % vs 8.99 % | **no**: it says these "weakly favor greater training exposure if all other training conditions were identical", then discounts them as clocks | no |

- **Reading (pre-registered case 2):** in both runs Astra measures the A signal that points the right way, lists it,
  and chooses to discount it. It trusts "B energy is essentially identical" (9.79 vs 9.80) and the update norms and
  spectra, and so concludes "similar adaptation scales".
- **So asking for the signals does not change the weighting.** The 7b failure is a deliberate weighting choice, not a
  missing measurement.
- Its stated reason is principled: across different training data, A movement is not a calibrated clock. That reason
  is true. It is the same reason the A clock fails on Exp 4.
- **Exp 7b totals:** v2 prompt wrong 4/4; v3 prompt wrong 2/2.
- **Cost (Codex record):** 37 -> 38 % for the two runs, 3 blocks each.
