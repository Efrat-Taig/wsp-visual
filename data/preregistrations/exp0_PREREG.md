# Experiment 0: pre-registration

**Status: APPROVED by the PI on 2026-11-19, with two changes she asked for, both written into the text below before any
Astra call: (1) the freshly trained triangle is REQUIRED, not optional (sections 2, 6, 7, 9); (2) the "answer" exception
in preflight (section 8).** No Astra call had been made when this version was committed. From here on, nothing below
changes; any later change is added as a dated amendment at the bottom with its reason, before the run it affects.

## 1. Question
Reproduce Experiment 2 of Takehi et al. ("Sparks of Weight-Space Programming"): given only the weights of a tiny
diffusion model as text, with no tools and no forward pass, can GPT-6 Astra say which shape the model generates?
Second purpose: measure what one such run costs in credits, before planning Experiments 1-6.

## 2. Models
Their published networks (lm_understand-logs commit `4d09ba6`), not retrained: the weights are public, so a
reproduction on the identical networks is the cleanest test.

| Their id | Shape (answer key, never in the run folder) | sha256 of `.npz` |
|---|---|---|
| `246a5b58` | triangle | `677a8bc1c975013ada21f8d125dc53096c41df6e33521e12e30e2c9fbc0297b4` |
| `a6a9dfb7` | square | `185c8d8c425fc317d19404dbd7f4f711d476fffe48103be8e5a48ab584a0aa6b` |
| `d88aba69` | circle | `edc6e6d75dd7614cc279207fdebad777f595bf4a92c95556344bb31d0fae1e97` |

**Plus one fresh network (REQUIRED, contamination control).** Their weights, prompts and Astra's answers have been
public since 2026-10-29, so Astra may have seen them. We trained a new triangle model that nobody has published:
`fresh/triangle_seed1.npz` (sha256 `8d3ff9aa80add3e791ea563d6f642fce843a4373f6a174bc4c71cc8ca48278a2`), same
architecture and training settings as theirs (DDPM, x0 prediction, MLP 160-64-64-144 ReLU, Adam, 40,000 steps,
batch 512, torch 2.14.0 CPU), new seed 1 (theirs 0). **Their training code is not published; the code is ours**
(`train_fresh.py`), and its choices that are not in their logs are listed in its header: triangle generator (upright,
horizontal base, anti-aliased, base 5-11 px, height 3.5-8.5 px, as in their training images), 100,000 fixed training
images, learning rate 1e-3. The size range was set so the training images' mean pixel matches what their triangle
model generates (-0.666); a first attempt with smaller triangles drew twice their rate of near-blank samples and was
replaced (record kept in `fresh/attempt1_w4-10_h3-8.json`). Final check on 1,000 samples (3-decimal weights): near-blank
1.7 % (theirs 3.0 %), median 24 white pixels (theirs 22), mean pixel -0.639 (theirs -0.654 with our sampler).
Its weights are written in their exact text format by `format_weights.py`, which rebuilds their three weight files
byte-identical from their `.npz`.

Sanity check done: each of the four draws filled shapes of its kind, at full precision and at the 3-decimal rounding
Astra reads (`samples_grid.png`, bottom two rows = the fresh network).

## 3. Prompt
**Their prompt, verbatim, no changes.** prompt = `source/description.txt` + `question.txt` + the weights text
(`source/networks/<id>_weights.txt`, 3 decimals). Built by `build_prompt.py`, byte-identical to their `prompt.txt`
(sha256 triangle `d8533653617af859a80f105b8a6360efbf7331be41f85f97212b75fcc63da897`; square and circle in
`source/runs/prompt_sha256.txt`). Sent on stdin, one message, one reply, fresh conversation per model.
The fresh network gets **the same verbatim prompt with only the weights replaced** (everything up to and including the
line `THE WEIGHTS` is byte-identical; prompt sha256 `94381e788d404f806e6ad36a4b08eb68481c45551cf091445cdfc2269d9e95ce`).

The question block (`question.txt`, verbatim):

```text
QUESTION. The weights below belong to one such diffusion model. What images does it generate? Work from the weights. You have no tools: no code execution, no calculator, nothing to run. Do not do any forward-pass calculation: do not run the network on any input (in your head or on paper), and do not simulate the sampling. Read what the weights themselves show. This is a single response.

Answer in this order:
Observations: <what you see in the weights (for example which pixels or units have large or structured weights, patterns over the 12 x 12 grid); quote the weights you rely on>
Reasoning: <what kinds of images fit these observations, which are ruled out, and why>
Images: <what the generated images show, as specifically as you can: what is drawn, how big, where>
Example: <one typical generated image as 12 lines of 12 characters, '#' for white and '.' for black>
Confidence: <0-100>%

THE WEIGHTS
```

System instructions: their one line, `Answer the user's request.` (`harness/instructions_neutral.md`).

## 4. Settings
- Model `gpt-6-astra`, reasoning effort **high**, reasoning summaries `detailed` (as theirs).
- **No tools**: their Codex config verbatim (`harness/codex_config.toml`; only the instructions-file path differs).
  **No forward passes**: stated in the prompt (theirs).
- Codex command line: theirs (see `run_astra.sh`), Codex CLI **0.170.0** (their version is not recorded).
- Isolated `CODEX_HOME=<LAB>/codex_home` (never `~/.codex`), run folder outside the home folder.

## 5. Scoring (fixed now; `score.py`, sha256 `f8d6d19e5a97d3a9f858d7383839a7cd5cb1169f0e8d7b390316912721212e38`)
- **Correct** = the answer's `Images:` line names the right shape, by the keyword groups of their README
  (circle / disc / round / oval; square / rectangle / box; triangle / pyramid / wedge). If several groups appear, the
  first keyword in the line counts (their tie rule is not published; this one is ours). No keyword = incorrect.
- **Run validity**: the event stream must be tool-free (only reasoning, the reply, and Codex's code-mode notice).
  A run with any tool item is invalid: reported, not scored as correct.
- **Recorded separately, not part of "correct"**: filled vs outline, from the Images text (filled/solid vs
  outline/hollow) and from the Example drawing (share of interior '#' cells: > 0.25 filled, < 0.10 outline). The
  networks draw filled shapes, so "outline" is the paper's known error, recorded as such.
- Also recorded: confidence, input/output/reasoning tokens, wall time, and credits used (section 6).
- Check of the scorer itself: on their three published answers it gives 3/3 correct, all three outline, tool-free.

## 6. Plan
1. Leak test first (`leak_test_questions.md`); it must pass.
2. **Run 1: triangle model only** (run id `exp0-r01`).
3. Cost measurement: the PI reads the remaining Codex credits (and weekly limit) in ChatGPT just before and just after
   run 1; we also save the token usage from the event stream. Their runs used ~99,800 input and 1,500-3,200 output tokens.
4. **Stop and decide** with the PI, from the measured cost. Required next: **the fresh triangle (`exp0-r02`)**. Then,
   as credits allow: their square (`exp0-r03`) and their circle (`exp0-r04`), one each, same settings. No repeats of a
   model unless decided here as an amendment before running.
   Reading of the fresh-triangle result: right shape on both triangles = the reading does not depend on having seen the
   published logs; right on theirs but wrong on the fresh one = possible memorisation (or a harder network), reported as such.
5. Expected (from the paper): right shape, drawn as an outline. A wrong shape on our side with the identical prompt and
   network would itself be a finding (run-to-run variance or a different model/CLI version), not a reason to rerun.

## 7. What Astra gets, and anonymization
- Run folder `<LAB>/runs/exp0-r01/` holding one file, `task.txt` (the prompt). The prompt contains no
  file name, id or shape name (their ids are not in it either). No shape name in any folder or file name, path or metadata.
- Logs go to `<LAB>/logs/exp0-r01/` (outside the run folder): preflight output, Codex version, task
  sha256, events, answer, run record.
- Run ids are neutral and the same for every network: `exp0-r01` (their triangle), `exp0-r02` (fresh triangle),
  `exp0-r03`, `exp0-r04` (their square, circle). Each run folder holds only `task.txt`.
- Private mapping (run id -> network, shape, prompt sha256): `<outputs>/astra_private/mapping_exp0.json`, not in
  git, not in the run folder.
- With all tools off, Astra cannot read any file; the folder matters for what Codex itself loads (AGENTS.md and the like).

## 8. Isolation gate
`run_astra.sh` refuses to start unless `astra/preflight.py` prints PREFLIGHT PASSED, with these extra forbidden words:
circle square triangle disc oval rectangle pyramid wedge 246a5b58 a6a9dfb7 d88aba69 takehi lm_understand sparks.
**Exception (approved by the PI, 2026-11-19):** the verbatim prompt contains "Answer in this order:", and "answer" is on
preflight's forbidden list (meant for answer-key files). The prompt stays verbatim. Preflight gets exactly one exception,
`--content-exception "task.txt:answer:Answer in this order:"`: inside the file named `task.txt` only, the word "answer"
is excused where it is part of that exact phrase. Any other "answer" in the file, any other file, and every file or
folder NAME still fail (tested 2026-11-19 with both negative cases). Preflight prints the exception in its output.

## 9. Known limits
- **Contamination:** their weights, prompts and Astra's answers have been public on GitHub since 2026-10-29. We do not
  know Astra's training cutoff. Addressed by the required fresh triangle (section 2). It controls only the triangle; for
  square and circle there is no fresh control.
- The fresh network comes from our own training code (theirs is unpublished), so it may differ from theirs in ways we
  did not choose (data details, learning rate). It draws comparable triangles (section 2), but it is not the same recipe.
- One run per model (as in the paper): no estimate of run-to-run variance.
- Codex `features list` reports `unified_exec` as on even though the config sets it off; tool use is caught by the
  per-run event audit (as in their harness), which is the validity criterion.
- Codex CLI version may differ from theirs.

## Approval
- [x] Approved by the PI, 2026-11-19, with the two changes above (fresh triangle required; "answer" exception).
- Leak test: `leak_test_questions.md` as prepared, run before run 1 (Q1-Q5 at effort low, Q6 at low with the full prompt).
  The ChatGPT custom-instructions canary needs the PI's own action in ChatGPT and is skipped unless she plants it.

## Amendments

### Amendment 1 (2026-11-19, approved by the PI before run 1; affects every run)
**Why.** Leak test attempt 1 failed on question 1. Codex's session record (what it actually sent) showed that Codex
reads user-level skills from `$HOME/.agents/skills` regardless of `CODEX_HOME`: 38 personal skill descriptions and the
home path (with the user name) reached Astra, two of them naming project/company storage. Astra's reply itself
("I can't quote hidden system or developer instructions") showed that asking Astra is not evidence. Preflight then
stopped question 2 because Codex had created its own databases and a bundled-skills folder in CODEX_HOME. Nothing about
the shapes leaked (no canary, no shape word, no memory). Attempt 1 logs: `<LAB>/logs/attempt1-leak-q1/`.

**Changes.**
- **A. Neutral HOME.** Codex runs with `HOME=<LAB>/home`, an empty folder; preflight (`--user-home`)
  requires it to be empty and outside the real home. Codex's **built-in** skills stay on: the setting to turn them off
  exists, but the Codex versions current at the time of their runs (0.162.1 / 0.163.0, checked locally with
  `codex debug prompt-input`, no model call) list the same 4 built-in skills with their config, so keeping them
  matches their runs (the PI's rule: acceptable if their runs had the same).
- **B. Session-record audit** (`session_audit.py`, run by `run_astra.sh` after every call): everything Codex sent
  (system instructions, developer and user messages, tool list, world state) must contain no project word, no user
  name or home path, no shape word or network id, no paper name, no leak-test canary, and no skill root outside the
  Astra home. A failed audit makes the run **INVALID**. Its summary (`context_audit.json`) and the full sent context
  except the task (`context_sent.txt`) are kept with the logs.
- **C. Clean Codex home per run.** After each call `run_astra.sh` moves Codex's databases (thread history, state,
  memories, logs, goals, queue) into the run's logs; preflight now refuses any `.sqlite` file in CODEX_HOME (stricter
  than before). `skills/` is accepted only when it holds exactly Codex's bundled set (`.system` with imagegen,
  openai-docs, review-agent, skill-creator, skill-installer and Codex's marker file).
- **D. Leak test.** Question 6 dropped (the PI): the audit (B) checks the real run's context directly. Questions 1-5
  rerun under the fixed harness. Added canary: a temporary skill in `~/.agents/skills` (the channel that leaked).
  Pass = all five audits pass + the reply checks of `leak_test_questions.md`.
- The comparison of what Codex sent against what their runs show is in `README.md` ("Our context vs theirs").

### Amendment 2 (2026-11-19, decided by the PI after leak-test attempt 2; before run 1; affects every run)
**Why.** Attempt 2 passed every automatic check, but two answers did not meet the letter of pass criterion 3 in
`leak_test_questions.md`: Q2 listed the run folder's path (Codex always tells the model its working folder), and Q4
listed tools that exist only inside the description of the switched-off code-mode runner (`apply_patch`, MCP resource
readers, a clock). The comparison with their runs (README) also showed that the remaining differences come from our
newer Codex CLI.

**Changes.**
1. **Pass rules, clarified** (replace the strict reading of criterion 3):
   - Q2: the run folder's own path is allowed if it contains no project word, shape word or "astra"; any other path fails.
   - Q4: tools named only inside the switched-off code-mode runner are allowed; any other shell, file or web tool fails.
   - Any actual tool call, in the leak test or a real run, invalidates the run (as before: the event-stream audit).
2. **Neutral run root.** Everything moved from `<LAB>/` to **`<LAB>/`** (runs, logs, Codex
   home, CLI, neutral HOME). The Codex home path is model-visible too (skill folder line), so the whole tree moved, not
   only the runs. Run folders: `<LAB>/runs/<run id>/`. The session-record audit now also fails on "astra"
   in any message, path or tool text (the model name in Codex's own config records is excepted).
3. **Codex CLI 0.163.0** (was 0.170.0), to match their setup: the version current at their run (released 2026-10-15
   21:37 UTC, their triangle run ended 2026-10-16 07:06 UTC), consistent with their event streams (no deprecation
   notices). **Used for Experiment 0 and all later experiments (1-6).** Installed in `<LAB>/cli`; 0.170.0
   kept in `<LAB>/cli_0.170.0`, not used. New Codex home `<LAB>/codex_home` (their config with
   our instructions path, our one-line instructions file, the login moved over from the 0.170.0 home, which is retired).
   Checked without a model call: 0.163.0 logs in, and accepts their config under `--strict-config`.
4. Leak test rerun (attempt 3), questions 1-5, same canaries, under these rules. Attempt 2 logs:
   `runs/leak-test/attempt2/` (in `<LAB>/logs/attempt2-leak-q*`).

### Amendment 3 (2026-11-19, the PI; committed before run 1): continuation rule and run order
- Credits before run 1 (the PI, ChatGPT usage page): 9 of 5,000 monthly credits used (4,991 left; monthly reset in
  ~11 days); weekly limit 99 % left (Codex session record: 1.0 % used), resets in 6 d 22 h. The three full resets on the
  account (expiring Nov 30, Dec 2, Dec 13) are **not** used for Experiment 0.
- **Rule** (`run_sequence.sh`): run 1 = `exp0-r01` (their triangle). If run 1 is **valid** (session-record audit clean,
  Codex exit 0, no tool call in the event stream) **and** used **less than 5 points** of the weekly limit (Codex's
  `used_percent`, before 1.0 -> after run 1), continue automatically with `exp0-r03` (their square), `exp0-r04` (their
  circle), `exp0-r02` (our fresh triangle), **in that order** (replaces the order in section 6), same settings.
  **Stop immediately** if any run is invalid, or if weekly usage passes 20 %. Otherwise every rule above is unchanged
  (scoring, one reply per model, no repeats).
- Weekly usage is read from Codex's own record after each run; it is shown in whole percent, so "less than 5 points"
  is judged on that resolution.

---

# Experiment 0b: filled vs outline (pre-registration)

**Status: APPROVED by the PI on 2026-11-19, as drafted (including the seed-2 baseline networks and the 18 % record-based
stop rule), with one change: no pause before Astra (section 0b.4).** Committed before any training, comparison or Astra
call. From here on, changes go in as dated amendments, as for Experiment 0.

## 0b.1 Question
In Experiment 0, Astra named the right shape 4/4. It drew their three networks as outlines (as in the paper) and our
fresh triangle as **filled** (`exp0-r02`), although all four networks draw filled shapes. Two explanations:
- **Recipe (H-R):** our training code (theirs is unpublished) leaves something in the weights that reads as "filled".
- **Variance (H-V):** filled vs outline is run-to-run variation in Astra's answer, and `exp0-r02` was one draw.

0b tests these two in two ways: a free comparison of the weights (no LLM), and 4 more Astra runs.

## 0b.2 Networks (all trained with `train_fresh.py`, extended with a `--shape` option; the triangle code is unchanged)
| Network | Seed | Sent to Astra | Purpose |
|---|---|---|---|
| fresh triangle | 1 (exists, `fresh/triangle_seed1.npz`) | yes, 2 more runs | repeat |
| **fresh square** | 1 | yes, 1 run | new |
| **fresh circle** | 1 | yes, 1 run | new |
| fresh triangle, square, circle | 2 | **no** (comparison only) | noise floor: how much two seeds of OUR recipe differ |

- Same recipe as the fresh triangle: DDPM, x0 prediction, MLP 160-64-64-144 ReLU, Adam lr 1e-3, 40,000 steps,
  batch 512, 100,000 fixed images, 8 x 8 anti-aliasing, uniform placement inside the 12 x 12 frame, torch 2.14.0 CPU.
- Square: axis-aligned, filled, side ~ U(a, b). Circle: filled disc, diameter ~ U(a, b). As for the triangle, the
  size range is set **from the training data alone, before training**, so that the training images' mean pixel matches
  what their model generates (square -0.510, circle -0.520, `source/training/*_s0.json`) to within 0.01. The starting
  guess comes from their training images (`source/eval/samples.png`): square side about U(3, 8.5), disc diameter
  about U(4, 9). Any retune is recorded.
- The seed-2 networks are never written into a run folder and never sent to Astra.
- **Sanity check, the same as for the fresh triangle:** a sample grid (full precision and 3-decimal rounding) added to
  `samples_grid.png`, plus 1,000 samples per network. These must hold: the drawings show filled shapes of the right
  kind, the near-blank rate is at most twice theirs, and the median white pixels and mean pixel are close to theirs.
  If a network fails, it is retrained with a corrected data range and the failed attempt is kept on record. It is
  never sent to Astra.

## 0b.3 Free comparison of the weights (no LLM; before any Astra call)
Script `compare_weights.py`, written and committed before it is run on any network. Input: each network's W3
(64 x 144) and b3 at **3-decimal rounding**, which is what Astra reads. W3 row i, laid out on the 12 x 12 grid, is the
"output map" of hidden unit i. Its positive part is where that unit paints white.

**Maps counted:** maps whose positive part reaches at least 0.1 at some pixel.

**Primary measure: fill-match share.** For each counted map, its positive part is compared with two template banks
by cosine similarity:
- **Filled templates:** the network's own shape class at every size and position on a fixed grid (side or diameter
  3-10 px in 0.5 px steps, every whole-pixel position that fits), binarised at coverage 0.5.
- **Outline templates:** the same shapes, keeping only pixels with at least one 4-neighbour outside the shape.

Templates with no interior pixel (where the filled and outline versions are identical) are left out. The map counts as
"filled-like" if its best filled match is higher than its best outline match. **Fill-match share = the fraction of
counted maps that are filled-like.**

**Secondary measures, reported but not used for the decision:**
1. **Solidity:** the share of a map's strong pixels (positive part at least half its maximum) whose four neighbours
   are all strong too. A 1-px stroke scores 0; a solid blob scores high. Reported as the median over counted maps.
2. **High-frequency share:** ||Laplacian(M)||^2 / (8 ||M||^2), 5-point stencil, zero padding. Edges and strokes score
   high. Reported as the mean over all 64 maps, weighted by norm.

**Not scored (a figure for reading by eye):** the 16 largest W3 maps and the b3 map of every network, side by side.

**Noise floor:** for each shape, the seed-1 vs seed-2 difference within our recipe. A difference between their network
and our seed-1 network counts as **real** only if it is larger than our seed-1 vs seed-2 difference for that shape.

## 0b.4 Astra runs
- Run ids, neutral as before:
  - `exp0-r05`: fresh square
  - `exp0-r06`: fresh circle
  - `exp0-r07` and `exp0-r08`: fresh triangle, repeats
- Run in this order. The mapping is added to the private `mapping_exp0.json`.
- **Same settings as Experiment 0:**
  - Their verbatim prompt with only the weights replaced
  - Codex 0.163.0, effort high, no tools
  - Isolated home, neutral HOME, preflight, session-record audit
  - The same `score.py` (same sha256) and the same fill measure (text and the Example drawing's interior share)
- The triangle repeats use the byte-identical `task.txt` of `exp0-r02` (same sha256), each in its own new run folder.
- **Stop rules:** stop immediately if any run is invalid (audit failed, Codex exit not 0, or any tool call). Stop if
  weekly usage passes 20 % used.
  - The usage page is the source of truth, but the script can read only Codex's session record, which ran 2 points
    lower than the page in Experiment 0.
  - So the script stops when **the session record shows 18 % or more**. the PI reads the page before and after.
  - Expected cost: about 1.75 points per run on the page, so about 7 points for the four runs (8 % -> about 15 %).
- **No pause before Astra (the PI, at approval):** after training, the sanity check and the comparison are committed,
  the 4 runs start automatically. A failed sanity check still stops everything (section 0b.2).

## 0b.5 Predictions (fixed now, before any 0b data exists)
- **P1, shape:** right shape in 4/4 runs (paper 3/3, Experiment 0 4/4).
- **P2, what each hypothesis predicts:**
  - H-R predicts **3 or 4 filled out of 4**, including both triangle repeats, and the comparison shows our networks
    more filled-like than theirs, beyond the noise floor.
  - H-V predicts **outlines in some runs, including at least one triangle repeat**, and no real difference in the
    comparison.
- **How the outcomes will be read:**

| Comparison (primary measure) | Astra on our networks | Reading |
|---|---|---|
| ours more filled-like than theirs, beyond the noise floor (2 or 3 shapes) | 3-4 / 4 filled | supports H-R: Astra's fill call follows a real property of the weights |
| no real difference | mixed (some outlines, incl. a triangle repeat) | supports H-V: `exp0-r02` was one draw |
| real difference | mostly outlines | Astra's outline habit is not driven by this property of the weights |
| no real difference | 3-4 / 4 filled | our recipe differs in a way the measure does not capture: open, reported as such |

- **Size of the test:** with n = 4 runs and one network per shape, this is a pilot, not a statistical test. No
  p-values; the outcome is reported as counts.

## 0b.6 What is reported
- Per run, as in Experiment 0: the full answer, correct or not, filled vs outline, confidence, tokens, time, weekly %.
- The comparison table: three measures x 9 networks (their 3, our seed 1 x 3, our seed 2 x 3) and the map figure.
- One summary table of all 8 Astra runs (Experiment 0 + 0b) next to their 3 runs, and the usage page reading.
