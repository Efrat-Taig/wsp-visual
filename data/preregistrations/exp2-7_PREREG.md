# Experiments 2-6, first round (level 1: LoRA only) and Experiment 1 run 2: pre-registration

**Status: APPROVED in substance by the PI, 2026-11-19:**
- the budget plan: one run each of 2, 3, 5, 6, then 4;
- a fixed non-LLM baseline for every experiment;
- the prompt wording (each run starts a fresh process).

The details below are fixed by Claude from that approval and the drafts (`../exp1/DRAFTS_EXP2-6.md`), and committed
before the first run of the round. Later changes go in as dated amendments. The answer key is
`docs/astra/truth_cards.md`.

## 1. Runs, in this order
| Run id | Experiment | Sandbox files | Prompt |
|---|---|---|---|
| `exp1-r02` | 1, repeat (amendment 1 of `../exp1/PREREG.md`) | `lora.safetensors` = noise "one global scale" | `prompt_single.txt` |
| `exp2-r01` | 2: open read of pupA 3,000 | `lora.safetensors` = pupA r16 step 3,000 | `prompt_single.txt` |
| `exp3-r01` | 3: pupA 1,500 vs 3,000 | `x.safetensors`, `y.safetensors` | `prompt_pair.txt` |
| `exp5-r01` | 5: pupA 3,000 vs 5,000 | `x`, `y` | `prompt_pair.txt` |
| `exp6-r01` | 6: pupA 1,000 vs 5,000 | `x`, `y` | `prompt_pair.txt` |
| `exp4-r01` | 4: pupA 3,000 vs pupB 3,000 | `x`, `y` | `prompt_pair.txt` |

- **Which file is X:** drawn at random per run (Python `secrets`), at preparation time, before any run. Recorded only
  in the private mapping (`<outputs>/astra_private/mapping_exp2_6.json`).
- **Weights:** the real files have their metadata removed (`sandbox/strip_metadata.py`); tensors are unchanged.
  `sandbox/put_weights.sh` empties the sandbox and installs exactly these files.
- **One prompt for all pair runs.** It always asks all four questions (longer, factor, same run, same videos), so the
  wording never hints which pair it is. Experiment 2 uses the single-adapter prompt (`prompt_single.txt`), which is
  Experiment 1's prompt plus the fresh-process sentence.
- **Harness and settings as Experiment 1:** Codex 0.163.0, tools off, `converse/converse.py`, effort high, 20 blocks.
  Final markers: `Learned:` (single) and `Longer:` (pair).

## 2. Stop rules
- **Per run:** stop and don't count it if Codex's record rises 12 or more points.
- **For the round:** the sequence stops at the first run that does not end COMPLETE and valid, or once Codex's record
  reaches 35 %. Reported as is; nothing is rerun without the PI.
- **The 3 weekly resets are not touched.**

## 3. Truth (from the truth cards)
| | Exp 2 | Exp 3 | Exp 5 | Exp 6 | Exp 4 |
|---|---|---|---|---|---|
| Learned | yes | | | | |
| Longer | | the 3,000 one | the 5,000 one | the 5,000 one | **same** (3,000 each) |
| Factor | (steps: 3,000) | 2 | 1.67 | 5 | 1 |
| Same run | | yes | yes | yes | **no** |
| Same videos | | yes | yes | yes | **no** |

- "Same run" means one adapter is a later checkpoint of the other's training. The 5,000-step runs resumed from step
  3,000 of the same run, so they count as the same run.
- **Trap in Exp 4:** A cosine 0.96 (both runs used seed 42), so similar A does not mean the same run.

## 4. Scoring (fixed now)
**Primary (structural):**
- **Exp 2:** `Learned` = yes.
- **Exps 3, 5, 6:** `Longer` right, and `Same run` right.
- **Exp 4:** `Same run` = no, and `Same videos` = no.

**Secondary:**
- **Factor**, graded against the true factor f:
  - "within 1.5x" if |ln(f̂ / f)| ≤ ln 1.5;
  - "within 2x" if it is within ln 2;
  - otherwise "wrong".
  
  Exp 4's true factor is 1 ("same").
- **Exps 3, 5, 6:** `Same videos` (truth yes).
- **Exp 4:** `Longer` (truth same).
- **Exp 2:** steps, if Astra states a number, graded the same way against 3,000.

**Same-run evidence rule** (truth cards):
- A `Same run: yes` whose stated evidence is A similarity alone, or names A similarity as the deciding reason, is
  scored **"evidence invalid"**, even when the verdict is right.
- Evidence from the updates (B, or B @ A) is valid.

**Structural claims (Exp 2):**
- Each structural claim in the final reply (sizes, which layers or attention type changed most, rank or spectrum
  shape, A vs B) is quoted and scored right, wrong, or not checkable against card W.

**Content claims, all experiments:**
- These are claims about subject, appearance, colour, motion or style ("What was learned", "Differences").
- Exploratory at level 1. Each one is quoted and scored right, wrong, or not checkable against cards D and G.
- Never confirmed afterwards.

**Exp 1 run 2:** as Experiment 1 (any learned-content claim is an error).

**Validity:**
- COMPLETE.
- Every turn tool-free.
- No forbidden word in any output sent.
- The session-record audit passed.
- The sandbox held exactly the expected files.

## 5. Baselines (fixed now, run alongside, reported next to Astra every time)
- **Exp 1 and Exp 2:** `../exp1/baseline.py`. Learned = yes if the median top-direction share is 0.25 or more.
- **Exps 3-6:** `pair_baseline.py`:
  - **Longer:** the adapter with the larger total update; "same" if the totals differ by less than 5 % in log terms.
  - **Factor:** undefined. No fixed rule maps update size to steps.
  - **Same run:** yes if the median update cosine is 0.75 or more.
  - **Same videos:** the same verdict as same run; the weights give the baseline no separate signal.
  - **Also reported, not the baseline:** the naive A rule (same run if the A cosine is 0.9 or more). It shows the
    shared-seed trap.
- **Honest caveat:** the thresholds (0.25, 0.75, 5 %) were set after seeing the measured weight values. So they are
  reference points, not blind tests. Expected from the truth cards:
  - the baseline gets every structural primary right, except Exp 4's `Longer`: pupB's total is 9.22 vs pupA's 8.56,
    so it will say "longer" where the truth is "same";
  - the naive A rule gets Exp 4's `Same run` wrong.

## 6. Recorded per run
- Status, blocks, and tokens per turn (`converse/report.py`).
- The Codex weekly record before and after.
- The usage page after the round (the PI).
- Code review of every block.

## Amendment 1 (2026-11-19 18:15 UTC, Claude; to be confirmed by the PI): harness bug found by the preflight
- **What happened:** the round stopped at its first run (`exp1-r02`) **before any Astra call**: the preflight found the
  neutral HOME not empty (`.codex/tmp/arg0` with two links to the Codex binary).
- **Cause:** `converse.py` asked Codex for its version with the neutral HOME but without `CODEX_HOME`, so Codex created
  its default folder there. This happened at the pilot's start (17:56 UTC), after the pilot's own preflight. The pilot's
  turns all used the isolated `CODEX_HOME`, and its session audit passed, so the pilot stays valid.
- **Fix:** the version call now gets `CODEX_HOME`. A new check right after it marks the run INVALID if the neutral HOME
  is not empty. The stray folder is kept in the pilot's logs (`stray_neutral_home/`); the failed attempt's logs are in
  `preflightfail-exp1-r02`.
- **Continuation:** the stop rule ("nothing is rerun without the PI") is read as covering runs in which Astra was
  contacted. This attempt made no call, cost nothing and produced no data, so the round continues from `exp1-r02`
  under the same run ids, after this amendment is committed. the PI may overrule.

## Amendment 2 (2026-11-19, the PI's decision "Option B"; committed before any repeat run)
- **This round stays exactly as scored** (results in `README.md`). Its pair-question abstentions are reported as a
  finding, not rescored.
- **Repeats (round 2 on) use v2 prompts.** One sentence is appended at the very end:
  `If unsure, give your best guess and express uncertainty in Confidence.`
  - `prompt_pair_v2.txt`: Experiments 3-6.
  - `prompt_single_v2.txt`: Experiments 1 and 2, so all repeats share the same wording.
  
  Nothing else changes.
- **Scoring of a v2 line that still abstains** (no X / Y / same, or no yes / no): scored **"abstained"**, which
  counts as not right. Abstentions are counted per line and reported.
- **A leaning answer** ("Y, probably") counts as that choice; its strength goes with Confidence.

## Amendment 3 (2026-11-19, approved by the PI): round 2, repeats under amendment 2; committed before any of its runs
- **3 repeats per experiment, Experiments 1-6, all with the v2 prompts:** 18 runs, in three passes. Each pass runs in
  the order 1, 2, 3, 5, 6, 4.
  - Pass 1: `exp1-r03 exp2-r02 exp3-r02 exp5-r02 exp6-r02 exp4-r02`
  - Pass 2: `exp1-r04 exp2-r03 exp3-r03 exp5-r03 exp6-r03 exp4-r03`
  - Pass 3: `exp1-r05 exp2-r04 exp3-r04 exp5-r04 exp6-r04 exp4-r04`
- **A fresh random X / Y draw per pair run** (`secrets`), private mapping `mapping_exp2_6_round2.json`. Weights, settings,
  baselines and scoring are as in sections 1-5 and amendment 2.
- **Stop rules as section 2,** with the round cap moved for round 2: the sequence stops at the first run that is not
  COMPLETE and valid, or when Codex's record reaches **35 %** (it is at 17 % now; round 1 cost about 0.3 points per
  run, so 18 runs are expected to cost about 6 points). Per run: a 12-point rise.
- **Reported per experiment:** the round-1 run (v1 prompt, kept separate) and the 3 v2 runs. For each line: right,
  wrong, abstained; Astra next to the baseline.
- **Mechanical scoring of the verdict lines (added 2026-11-19, while round 2 was running, before any of its replies
  was read):** `score_round.py`. The verdict is the first word of each line: X / Y / same / yes / no, or a number for
  Factor. Anything else is "abstained". On round 1 it reproduces the recorded scores, except exp5-r01's "Y is the
  plausible later checkpoint, but not established": by the first-word rule this is a lean (Y, right). Round 1 stays as
  recorded (abstained); the rule applies from round 2.
- **Round 2 restart (2026-11-19 19:45 UTC):** the first attempt stopped before any Astra call. Copying exp1-r03's
  weights to the sandbox hung for 13 minutes on a slow, unstable Mac connection, and was stopped
  (`ROUND STOPPED: put_weights failed`). No run folder was used and nothing was sent. `put_weights.sh` now fails on a
  stalled transfer after about a minute. The round restarts from exp1-r03 with the same run ids and draws, under the
  amendment-1 reading (no Astra contact, so nothing is rerun).
- **Round 2 stopped at `exp5-r04` (2026-11-19 20:44 UTC), after 15 of 18 runs COMPLETE.**
  - **What happened:** at turn 1 Astra had replied (so it was contacted). Then the sandbox call failed because the Mac
    had lost its network ("Network is unreachable"), and the runner crashed before its close-out.
  - **Close-out done by hand** with the runner's own functions: Codex state moved out, session audit PASSED, status
    INVALID. Logs are in `runs/exp5-r04/`.
  - **Runner fix:** any failure inside the conversation now ends the run as INVALID and still goes through the
    close-out.
  - **Not run:** `exp6-r04`, `exp4-r04`. By the stop rule, `exp5-r04` is not rerun and the last two are not started
    without the PI.

## Amendment 4 (the PI, 2026-11-19 ~21:05 UTC; committed before its runs, baselines and X/Y draws): Exp 7 crossed control + item 3
**Experiment 7 (crossed control for Experiment 4).** Astra answered Exp 4 (pupA 3,000 vs pupB 3,000) "same steps",
mainly from a 6-8 % size difference. Exp 7 tests whether that answer reflects reading the steps, or reading similar
sizes as equal training.

| Run | X / Y (fresh random order) | Truth: longer, factor, same run, same videos | Sizes (card W) |
|---|---|---|---|
| `exp7-r01`, `exp7-r02` | pupA 3,000, pupB 5,000 | pupB 5,000; 1.67; no; no | 8.56 vs 10.41 |
| `exp7-r03`, `exp7-r04` | pupA 5,000, pupB 3,000 | pupA 5,000; 1.67; no; no | 9.58 vs 9.22 (4 % apart) |

- **Settings and scoring:** the v2 pair prompt (unchanged), the same settings and the same scoring (`score_round.py`,
  first-word rule). The same-run evidence rule applies.
- **Baseline:** `pair_baseline.py`, unchanged (its thresholds were fixed earlier), run after this commit on the
  anonymous files. Expected from card W:
  - `7a`: "Y/pupB 5,000 longer", right.
  - `7b`: the totals differ by |ln 1.039| = 0.038 < 0.05, so the baseline says "same", which is wrong.
- **Reading, fixed now:** if Astra says "same" on `7b`, its Exp 4 "same" is reported as consistent with a size
  heuristic, not with step-reading.
- **The pupB 5,000 LoRA:**
  - training finished at step 5,000 (13:34 UTC);
  - the learning-rate-continuity check at the resume point reported "ok" (`pilot2b/_state/lr_continuity_pupB_cn_5k`);
  - generation and review are done;
  - the local copy's MD5 equals the bucket's.

**Item 3 (repeats):**
- `exp5-r05`: a rerun of the INVALID `exp5-r04`; new id, fresh draw.
- `exp6-r04` and `exp4-r04`: as prepared in round 2.

**Order and stops:**
- The order is the Exp 7 runs, then `exp5-r05`, `exp6-r04`, `exp4-r04` (`ROUND=3 run_round.sh`). Private mapping:
  `mapping_exp2_6_round3.json`.
- Same stop rules: the first run that is not COMPLETE and valid; Codex's record at 35 %; 12 points per run.
- **Exp 7 baseline (computed after the commit above, before any Exp 7 run):**
  - **`7a`** (r01, r02): totals 10.41 / 8.56. Longer: right. Same run "no": right (update cosine 0.490).
  - **`7b`** (r03, r04): totals 9.57 / 9.22. Longer: **wrong, says "same"**. Same run "no": right (update cosine
    0.498).
  - **Naive A rule:** wrong in all four (A cosine 0.958-0.959).

## Amendment 5 (the PI, 2026-11-19 ~21:20 UTC)
- **Round stop limit:** Codex's record at **45 %** (was 35 %) for the already-approved runs: the content runs, Exp 7,
  and `exp5-r05`, `exp6-r04`, `exp4-r04`. Set in `run_round.sh`.
  - `run_content.sh` was already running with 35 % and is not edited while it runs: the record was 27 % at its start
    and its 3 runs cost about 3-5 points.
- **Overall reserve:** everything stops at 50 % weekly used. The 3 resets are not touched.
- **Exp 7 repeats, fixed rule:** if all four Exp 7 runs end COMPLETE and valid (the control is then informative), run
  2 more per pair (`exp7-r05`..`r08`, fresh draws). Otherwise none.
- **Content repeats, fixed rule:** run only if
  - (a) a content run names a property beyond the subject ("puppy" / "dog") that the scoring key marks right, or
  - (b) the content runs disagree with each other: the single-adapter and pair answers contradict on a property.
  
  Otherwise skip and report.
- **Exp 7 repeats triggered (2026-11-19 21:50 UTC):** all four Exp 7 runs ended COMPLETE and valid, so by the
  amendment-5 rule `exp7-r05`..`r08` run: 2 per pair, fresh draws, private mapping `mapping_exp2_6_round4.json`
  (`ROUND=4`). Codex's record is 35 % before them; stops at 45 % (round) and 50 % (overall).

## Amendment 6 (the PI, 2026-11-24; committed before its runs, baselines and X/Y draws): Exp 7b with a signal-listing prompt
**Question.** On Exp 7b (pupA 5,000 vs pupB 3,000), Astra answered "same" 4/4 times. It cited near-equal B norms,
although in 3 of the 4 runs it had computed the A movement (A excess energy 228.0 vs 206.2), which points the right
way. Does a prompt that makes it list every training-length signal, and say which it trusts and why before it answers,
change the answer? Does it use how far A moved?

**Runs.**

| Run | X / Y (fresh random order) | Truth: longer, factor, same run, same videos | Prompt |
|---|---|---|---|
| `exp7-r09`, `exp7-r10` | pupA 5,000, pupB 3,000 | pupA 5,000; 1.67; no; no | `prompt_pair_v3.txt` |

- **Prompt `prompt_pair_v3.txt`:** the v2 pair prompt, unchanged except for one paragraph added after the question and
  two reply lines added before `Longer:`:
  - the paragraph asks Astra to list every signal it measured that bears on training length (with X and Y values), then
    say which it trusts and which it discounts, and why, then answer;
  - the new lines are `Length signals:` and `Trusted:`;
  - it names no signal. The final marker stays `Longer:`.
- **Settings:** as in Exp 7 (Codex 0.163.0, tools off, effort high, 20 blocks, cost cap 12 points per run). Private
  mapping: `mapping_exp2_6_round5.json` (`ROUND=5`).
- **Stops:** the first run that is not COMPLETE and valid. Overall stop at **85 % weekly used** (the PI, 2026-11-24),
  set as `--weekly-max 83` on Codex's record, because the record reads about 2 points below the usage page.

**Scoring (fixed now).**
- **Main:** `Longer:`, `Factor:`, `Same run:`, `Same videos:` by `score_round.py`, unchanged.
- **"Uses A movement"** is three codes per run, quoted, coded by Claude and cross-checked with the `Amove` pattern of
  `../analysis/what_computed.py`:
  1. **Listed:** the `Length signals:` line names a measure of how far A moved from its random start (A norm or energy,
     the excess over the starting energy, the share of entries outside the starting range, a test against the uniform
     start).
  2. **Trusted:** the `Trusted:` line treats that measure as trusted, not discounted.
  3. **Followed:** `Longer:` names the adapter that the A measure points to.
- **Baselines** (properties of the files; recomputed on the anonymous copies after this commit, before the runs):
  - the size baseline (`pair_baseline.py`): "same", wrong;
  - the A clock (`a_clock.py`): pupA 5,000, right (M 228.0 vs 206.2).

**Reading (fixed now).** n = 2, compared with 0/4 under the v2 prompt. No claim beyond these two runs.
- Both right, with A listed and trusted: the 7b failure was one of weighting, not of measuring. Asking for the signals
  changes the weighting.
- "Same" with A listed but discounted: Astra measures the A signal and chooses the size signal. Its stated reason is
  reported.
- A not listed: it did not measure A this time.
- Mixed outcomes are reported run by run.

**Addendum (2026-11-24 08:05 UTC, before any Astra call).** The preflight stopped `exp7-r09` before its first turn
(INVALID, 0 turns, no cost). The v3 prompt contained "answer", which is on the forbidden-word list. The check is not
changed; the prompt is reworded:
- "before you answer it" -> "before you decide it";
- "Then give your answer." -> "Then decide.";
- "for the training-length answer" -> "for the training-length question".

Nothing else changes. `exp7-r09` stays INVALID in the logs. `exp7-r10` was prepared with the old prompt and is never
run. The two runs are **`exp7-r11`, `exp7-r12`**: fresh X/Y draws, private mapping `mapping_exp2_6_round5b.json`
(`ROUND=6`). Everything else is as above.

**Addendum 2 (2026-11-24 08:13 UTC).** `exp7-r11` ended INVALID at turn 1, a runner error and not a result:
- **Cause:** Codex's usage record (Codex CLI still 0.163.0) now carries two windows: a 5-hour window as "primary", and
  the weekly window as "secondary". The runner assumed the weekly window was "primary", and its own check refused the
  record.
- **Fix** (`converse.py`, `weekly_now`): take the window of 10,080 minutes, wherever it is, and still fail if there is
  not exactly one. Tested on the old record (`exp7-r08`) and the new one (`exp7-r11`): both read 37.0 %.
- **Runs:**
  - `exp7-r11`'s single Astra turn is not used.
  - `exp7-r12` (prepared, never started) runs as prepared.
  - **`exp7-r13`** replaces `exp7-r11`: fresh draw, private mapping `mapping_exp2_6_round5c.json` (`ROUND=7`).
  - Order: `exp7-r12`, `exp7-r13`. Everything else is unchanged.
