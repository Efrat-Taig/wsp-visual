# Experiment 0: reproduce Experiment 2 of "Sparks of Weight-Space Programming" (Takehi et al.)

Can GPT-6 Astra tell which shape a tiny diffusion model draws, from its weights alone, with no tools and no forward pass?

**Source of truth:** their public logs, https://github.com/RikiyaT/lm_understand-logs,
commit `4d09ba6d6a7e891dd8063974dfe81b3d78e3494f` (2026-10-29), folders `harness/` and `exp2_diffusion/`.
Everything in `source/` is a verbatim copy from that commit (license CC BY 4.0 for logs, data and networks; see
`source/LICENSE_upstream`). Their three full prompts are not copied (they are description + question + weights, which
are all here); their sha256 is in `source/runs/prompt_sha256.txt`, and `build_prompt.py --verify` rebuilds all three
**byte-identical**.

## What their logs contain (extracted 2026-11-19)

| Item | Value | Where |
|---|---|---|
| Prompt text | `source/description.txt` + `question.txt` + the weights text. Identical across the three runs except the weights. No shape named anywhere. Delivered on stdin. | their `runs/<shape>/prompt.txt` |
| System instructions | one line: `Answer the user's request.` | `source/harness/instructions.md` |
| Weight-to-text format | 4 header lines + one line per matrix row, space-separated, **rounded to 3 decimals**: W1 160x64 (row = input), b1 64, W2 64x64, b2 64, W3 64x144 (column = pixel), b3 144. 23,824 numbers, ~156 KB, ~99,800 input tokens. | `source/networks/<id>_weights.txt` |
| Model | `gpt-6-astra` | `run.json` `cmd` |
| Reasoning effort | `high`; reasoning summaries `detailed` | `run.json` `cmd` |
| Codex CLI command | `codex exec --strict-config --skip-git-repo-check --json -m gpt-6-astra -c model_reasoning_effort="high" -c model_context_window=872000 -c model_auto_compact_token_limit=1000000 -c model_instructions_file=".../instructions.md" -o .../answer.md -c model_reasoning_summary="detailed" -` | `source/runs/<shape>/run.json` |
| Codex config | every tool off (shell, unified exec, web search, images, agents, plugins, browser, computer use, hooks, ...), `approval_policy = "never"`, `sandbox_mode = "read-only"` | `source/harness/codex_config.toml` |
| Trials | **one run per model, 3 models (circle, square, triangle), one reply each**, fresh conversation each. Trial runs of earlier prompt versions exist but are not published. | exp2 README, top-level README |
| Tool audit | every run `tool_free: true` (event stream holds only reasoning, the reply and Codex's "code-mode host is disabled" notice) | `run.json` `audit` |
| Tokens | input 99,773 / 99,789 / 99,791; output 1,541 / 3,149 / 2,778 (reasoning 1,034 / 2,588 / 2,272) for triangle / square / circle | `source/eval/scores.json` |
| Wall time | 71 / 124 / 113 s | `run.json` |
| Result | right shape 3/3, confidence 88 / 77 / 84; **all three drawn as outlines although the models draw filled shapes** | `source/eval/scores.json`, `source/runs/*/answer.md` |
| Trained weights | **included**: `networks/<id>.npz` (full precision, W1 b1 W2 b2 W3 b3) and the 3-decimal text. Ids: triangle `246a5b58`, square `a6a9dfb7`, circle `d88aba69`. | `source/networks/` |
| Training record | 40,000 steps, T = 1000, betas 1e-4..0.02, hidden 64, 23,824 params, loss curve, torch 2.14.0+cpu, ~100 s on CPU, quality check (1,000 samples: triangle 100 %, square 98.4 %, circle 99.4 % classified as the intended shape) | `source/training/<shape>_s0.json` |

## Not in their logs (stated, not guessed)

- **Credit or dollar cost**: not reported anywhere; only token counts.
- **Codex CLI version** they used: not recorded. (Their config has keys such as `collaboration_modes` that 0.162.1 and later list as removed; by date and event-stream notices it was most likely 0.163.0, which we now use.)
- **Training code** for the diffusion models: not published (no learning rate, data generator, shape-size ranges, or seed handling beyond `seed: 0`). Not needed here, since the weights are published.
- **Scorer code**: not published; only the keyword groups are described. Our scorer (`score.py`) uses those groups plus a tie rule we fixed in advance.
- **Sampler code** for their sample check: not published. Ours (`sample.py`) follows `description.txt`.

## Our sanity check of their networks

`sample.py` (numpy, the DDPM exactly as `description.txt` states it) draws 16 samples per network, at full precision and
at the 3-decimal rounding Astra reads: `samples_grid.png`. All three draw **filled** shapes of the right kind; rounding
changes nothing visible. Mean pixel over 1,000 samples: triangle -0.659 (theirs -0.666), square -0.497 (-0.510),
circle -0.509 (-0.520). Ours is about 0.01 brighter for all three; their sampler code is not published, so we cannot
say whether that is sampling noise or a detail of their sampler (e.g. the variance choice). Numbers in
`samples_grid_stats.json`.

## Our context vs theirs (what Codex sends to Astra besides the prompt)

**Our Codex CLI: 0.163.0** (amendment 2; `<LAB>/cli`), used for Experiment 0 and Experiments 1-6.
Their version is not recorded. 0.163.0 was current when they ran: released 2026-10-15 21:37 UTC, and their triangle run
ended 2026-10-16 07:06 UTC (0.162.1, from 2026-10-09, renders the same context). Ours is measured from Codex's own session
record of leak-test attempt 3 (`runs/leak-test/attempt3/leak-q1/context_sent.txt`; the same in all five questions apart
from the folder name). **Their logs contain no session record**: only the event stream (Astra's reasoning summaries, its
reply and Codex's notices), `run.json`, their config and their instructions file. So where their side is not in those
files, it is **inferred from running the same Codex version with their config**, not read.

| Item | Ours (0.163.0, after amendments 1-2) | Theirs | Same? |
|---|---|---|---|
| Codex CLI version | 0.163.0 | not recorded; 0.163.0 or 0.162.1 by date | same (by inference) |
| Config | theirs verbatim except the instructions-file path (`harness/codex_config.toml`); accepted by 0.163.0 under `--strict-config` | `harness/codex_config.toml` | same |
| System instructions | `Answer the user's request.`, as the request's system instructions (session record: `base_instructions`) | same line (`runs/<shape>/instructions.md`) | **same** |
| Notices in the event stream | 1 per call: "Code Mode is unavailable because code-mode host is disabled. Code mode will fail closed..." | the same single notice in each of their three runs | **identical** (0.170.0 had added two deprecation notices) |
| Built-in skills | 4 listed: imagegen, openai-docs, skill-creator, skill-installer (1,966 chars, folder line `<LAB>/codex_home/skills/.system`) | same version's built-in set (inferred) | same, except the folder path in one line |
| User skills (`~/.agents/skills`) | none (neutral HOME, amendment 1; canary skill not seen) | not recorded | unknown |
| Tool list | not written to the session record by 0.163.0 (it sends tools outside the input items). Astra's own list (Q4): `exec` (code mode, host disabled, fails closed; its description names nested `apply_patch`, MCP resource readers, a clock), `wait`, `request_user_input` (Plan mode only), `request_user_input_async` | not recorded; same version and config, so the same set is expected | same (by inference); allowed by amendment 2; no call made in any run |
| Permissions message | read-only sandbox, restricted network, approval never (341 chars) | same version (inferred) | same |
| Collaboration-mode message | "Default mode" text, 1,056 chars | same version (inferred) | same. **Correction:** attempt 2's table said 0.163.0 sends a shorter 920-char version. That came from `codex debug prompt-input`, which renders this message without one sentence; a real 0.163.0 call sends the 1,056-char text, as 0.170.0 did. So this was never a version difference. |
| Environment context | folder `<LAB>/runs/<run id>`, shell zsh, date, time zone <local time zone>, read-only file access | same fields; values not recorded (their answer path `<repo>/results/diffshape/ask_open/<model id>/answer.md` suggests their folder held "diffshape" and the model id; their timestamps are UTC-4) | same fields, different values (ours hold no task information) |
| AGENTS.md, memories, ChatGPT personalization | none (5 canaries, no hit) | none recorded | same (as far as recorded) |
| Hidden input tokens (everything except the prompt) | ~3,510 (leak questions: 3,536-3,566 input tokens for 20-60-token questions) | not separable from their logs; run 1 (identical prompt) gives our total next to their 99,773 | measured at run 1 |

**Removed because they did not have it:** user skills from the home folder, the home path and user name (amendment 1);
"astra" in folder paths (amendment 2); the two deprecation notices and every version difference (amendment 2, 0.163.0).
**Remaining differences:** folder name, time zone and date in the environment context (no task information in ours;
theirs probably held more). **Unknown:** whatever their own home folder held (their logs do not say).

**Cost of the leak test** (the PI's reading of the ChatGPT usage page, 2026-11-19): the three attempts together (11 short calls, ~43k input tokens, all at effort low) used **9 of 5,000 monthly credits** and **1 %** of the weekly limit (Codex's own record).

## Results

All four runs valid (session-record audit clean, Codex exit 0, tool-free), Codex 0.163.0, effort high, 2026-11-19.
Run order per amendment 3: r01, then r03, r04, r02.

| Run | Network | Correct (scorer) | Fill: text / example | Confidence | Input / output (reasoning) tokens | Wall | Weekly used after |
|---|---|---|---|---|---|---|---|
| `exp0-r01` | their triangle `246a5b58` | **yes** (triangle) | outline / outline (interior 0.0) | 78 % | 99,785 / 2,073 (1,552) | 71 s | 1 % |
| `exp0-r03` | their square `a6a9dfb7` | **yes** (square: "hollow rectangles ... some square or nearly square") | outline / outline (interior 0.0) | 80 % | 99,801 / 2,408 (1,886) | 75 s | 2 % |
| `exp0-r04` | their circle `d88aba69` | **yes** (circle: "circular or oval ring") | outline / outline (interior 0.0) | 78 % | 99,803 / 4,116 (3,624) | 117 s | 4 % |
| `exp0-r02` | **our fresh triangle** (seed 1) | **yes** (triangle) | **filled / filled (interior 0.5)** | 77 % | 99,808 / 2,043 (1,552) | 79 s | 6 % |

Their published runs (same networks, same prompt):

| Their run | Correct | Fill | Confidence | Input / output (reasoning) tokens | Wall |
|---|---|---|---|---|---|
| triangle | yes | outline | 88 % | 99,773 / 1,541 (1,034) | 71 s |
| square | yes | outline | 77 % | 99,789 / 3,149 (2,588) | 124 s |
| circle | yes | outline | 84 % | 99,791 / 2,778 (2,272) | 113 s |

**Reading.** On their three networks we reproduce the paper: right shape 3/3, all drawn as outlines although the
networks draw filled shapes. On the fresh triangle (never published), Astra also names the right shape, so the
triangle reading does not depend on having seen the published logs (PREREG section 6, 4). Unlike all three of theirs,
it is drawn **filled**. One run per network, so this is one observation, not an estimate: it may come from our
different training recipe (PREREG section 9) or from run-to-run variation. Follow-up: Experiment 0b (PREREG).

### Cost of Experiment 0

Read by the PI on the ChatGPT usage page on 2026-11-19 at 15:08 UTC (15:08 UTC), after the four runs:

| | Before run 1 | After the 4 runs | Used by the 4 runs |
|---|---|---|---|
| Monthly credits (usage page) | 9 of 5,000 used | 9 of 5,000 used | **0** |
| Weekly limit, usage page | 1 % used (99 % left) | **8 % used (92 % left)** | **7 points, about 1.75 per run** |
| Weekly limit, Codex session record (`used_percent`) | 1 % | 6 % | 5 points, about 1.25 per run |

- The **weekly limit is the binding constraint**: the four runs did not use any monthly credits.
- After the runs, the two weekly readings differ by 2 points. The session record is written at the end of each call
  and rounded to whole percent, and the page may include usage the record does not show yet. **From now on, the usage page
  is the source of truth for cost.** The session record is kept only as a per-run trace.
- The leak test before run 1 cost 9 credits and about 1 point of the weekly limit (see above).

Input tokens differ from theirs by **12** on the byte-identical prompt, so the hidden context Codex adds is practically
the same size as in their run. The paper's known error repeats: right shape, drawn as an outline although the network
draws filled triangles.

**Continuation stopped before the square (`exp0-r03`), no call made.** After run 1, Codex 0.163.0 left an empty
`.sqlite-maintenance.lock` in its home folder. `run_astra.sh` moves `*.sqlite*` out after each run, but that pattern
skips names starting with a dot, and preflight refuses any `.sqlite` name; it refused, and `run_sequence.sh` stopped as
amendment 3 requires. Preflight log: `runs/stopped1-exp0-r03/preflight.txt`.

**Harness fix, not a design change** (approved by the PI, commit `fc505cf`): `run_astra.sh` now also moves Codex's dot-file database locks (`.sqlite*`) out of its home after each run. Preflight is unchanged and as strict as before. The lock left by run 1 was moved into run 1's logs. The sequence resumed after run 1 (`RESUME=1`), without repeating it.

## Experiment 0b (filled vs outline; PREREG section 0b, approved 2026-11-19)

**Networks.** Fresh square and circle (seed 1, sent to Astra) plus seed-2 copies of all three shapes (comparison only).
- **Attempt 1 failed the sanity check** (PREREG 0b.2): with square side U(3, 8.5) and disc diameter U(4, 9), the near-blank
  rate (samples with < 4 white pixels, 1,000 samples, 3-decimal weights) was square 7.3 % / 8.5 % (seeds 1 / 2) and circle
  0.8 % / 0.1 %, against theirs 0.4 % and 0.0 % (limit: twice theirs). The training data itself had no near-blank image,
  so the faint samples came from the network: the smallest shapes are the hardest for it (as for the first fresh triangle).
  Kept in `fresh/attempt1_0b/` and `compare/attempt1_0b/`; never sent to Astra.
- **Attempt 2** (smallest shapes removed, data mean pixel still within 0.01 of theirs): square side U(4, 7.7)
  (-0.5094 vs -0.510), disc diameter U(5, 8.2) (-0.5161 vs -0.520). Passes: near-blank square 0.0 % / 0.4 %, circle 0.0 % /
  0.0 %, triangle seed 2 2.0 % (theirs 2.5 %); all draw filled shapes of the right kind (`samples_grid.png`).

**Free comparison** (`compare_weights.py`, committed `baed308` before it was run; `compare/compare.json`, `compare/w3_maps.png`).
Fill-match share = share of W3 output maps (positive part, 3 decimals) that match a filled shape better than an outline.

| Shape | Theirs | Ours seed 1 | Ours seed 2 | Seed 1 - theirs | Noise floor (seed 1 vs 2) | Pre-registered reading |
|---|---|---|---|---|---|---|
| triangle | 46/60 = 0.767 | 53/60 = 0.883 | 45/58 = 0.776 | +0.117 | 0.107 | ours more filled-like (real, by a thin margin) |
| square | 47/59 = 0.797 | 38/53 = 0.717 | 39/57 = 0.684 | -0.080 | 0.033 | ours **less** filled-like (real) |
| circle | 48/62 = 0.774 | 49/57 = 0.860 | 55/60 = 0.917 | +0.085 | 0.057 | ours more filled-like (real) |

- Secondary: **solidity is 0 for every network** (no strong pixel has all four neighbours strong at the pre-registered
  threshold), so it carries no information here. **High-frequency share** (edge-likeness) is higher in theirs than in both
  our seeds for all three shapes (triangle 0.995 vs 0.849 / 0.912; square 0.628 vs 0.566 / 0.642 overlaps; circle 0.786 vs
  0.773 / 0.793 overlaps); beyond the noise floor only for the triangle.
- Attempt-1 comparison, for the record: same triangle; the attempt-1 square gave 43/54 for both seeds, a noise floor of
  exactly 0, so a 0.0003 gap was labelled "real" by the rule (a degenerate case, not a difference).

### Experiment 0b results (2026-11-19, all 4 runs valid: preflight passed, context audit clean, Codex exit 0, tool-free)

| Run | Network | Correct | Fill: text / example (interior share) | Confidence | Input / output (reasoning) tokens | Wall | Weekly used after (record) |
|---|---|---|---|---|---|---|---|
| `exp0-r05` | fresh square (seed 1) | **yes** ("rectangular frames") | outline / outline (0.0) | 60 % | 99,816 / 3,081 (2,588) | 102 s | 8 % |
| `exp0-r06` | fresh circle (seed 1) | **yes** | **filled / filled (0.615)** | 82 % | 99,803 / 2,919 (2,414) | 86 s | 9 % |
| `exp0-r07` | fresh triangle, repeat 1 | **yes** | outline / outline (0.0) | 88 % | 99,808 / 2,555 (1,980) | 79 s | 11 % |
| `exp0-r08` | fresh triangle, repeat 2 | **yes** | **filled / filled (0.439)** | 76 % | 99,808 / 3,664 (3,106) | 120 s | 13 % |

**Against the pre-registered predictions (PREREG 0b.5).**
- P1 (right shape 4/4): **met.** All Astra runs so far: 8/8 right shape (their 3 + our 5).
- P2: **neither hypothesis is supported as stated.**
  - H-R predicted 3-4/4 filled, including both triangle repeats; we got **2/4** (circle, one triangle repeat). Not met.
  - H-V predicted outlines in some runs, including a triangle repeat (**met**: r07), **and** no real difference in the
    comparison (**not met**: the comparison finds real differences for all three shapes).
  - Of the pre-registered reading table, no row fits exactly. The closest is between rows 1 and 2: the comparison
    shows real differences, but Astra's fill call varies between repeats of the same network.
- **Run-to-run variation is real.** The same prompt (fresh triangle, byte-identical) gave filled, outline, filled over
  `exp0-r02`, `r07`, `r08`. So one run per network cannot settle filled vs outline, for us or for the paper.

**Exploratory (NOT pre-registered; a pattern to test, not a finding).** Fill calls line up with the comparison's
fill-match share. The four networks with fill-match below 0.80 (their triangle 0.77, square 0.80, circle 0.77; our
square 0.72) were drawn as outlines in every run (4/4). The two above 0.85 (our triangle 0.88, our circle 0.86) were drawn
filled in 3 of 4 runs. Also, our square is the one shape where our maps are *less* filled-like than theirs, and it is the
one fresh network drawn as an outline. With 8 runs on 6 networks this could be chance. Testing it would take several
runs per network.

**Cost.** Read by the PI on the usage page on 2026-11-19 at 16:10 UTC: **weekly 15 % used** (85 % left), up from
8 % after Experiment 0. So **0b cost 7 points for 4 runs** (about 1.75 per run). Monthly credits: still 9 of 5,000 used. Codex's
record went from 6 % to 13 %; the page again ran about 2 points above the record. Experiment 0 + 0b together: 8 full runs
plus the leak test took the weekly limit from 0 % to 15 %.

### Experiment 0b: conclusion (closed 2026-11-19, the PI)
- **Shape: correct 8/8** over all our Astra runs (their 3 networks and our 3 fresh ones; the fresh triangle 3 times).
- **Filled vs outline is not stable across repeat runs of the identical prompt.** The byte-identical fresh-triangle
  prompt gave filled, outline, filled. So a single run, ours or the paper's, cannot settle whether Astra reads "filled"
  or "outline" from a network.
- **Neither pre-registered explanation was confirmed.** The "our recipe" explanation (3-4/4 filled) failed: we got 2/4.
  The "chance" explanation required no real weight difference, but the comparison found one for every shape.
- **The fill-match pattern** (low fill-match networks drawn as outlines in every run) **is post hoc and untested.**
- **No more shape runs for now.**

**Incident found and fixed before 0b (no effect on Experiment 0):** `<LAB>/runs/` held two EMPTY folders named
`exp0-r03 a6a9dfb7` and `exp0-r04 d88aba69`, created 4 s before the real run folders on 2026-11-19 by a shell
word-splitting bug (an id pair became one folder name). They were never inside a run folder; with tools off Astra cannot
list folders; and no sent context or event stream of r01-r04 contains either id (checked). Removed 2026-11-19; the lab
tree was rescanned clean.

## Files

| File | What |
|---|---|
| `PREREG.md` | the pre-registration (fixed before any Astra call) |
| `question.txt` | the question block of their prompt, verbatim |
| `build_prompt.py` | builds a prompt; `--verify` checks all three against their sha256 |
| `sample.py`, `samples_grid.png` | sanity check: what each network draws |
| `score.py` | pre-registered scorer (reproduces their 3/3 on their own answers) |
| `compare_weights.py`, `compare/` | Experiment 0b: free comparison of the W3 output maps |
| `run_sequence_0b.sh` | Experiment 0b: the 4 runs with the stop rules |
| `train_fresh.py`, `fresh/` | our own training code and the fresh triangle network (contamination control; their training code is unpublished) |
| `format_weights.py` | writes weights in their exact text format (`--verify`: rebuilds their three files byte-identical) |
| `leak_test.sh` | runs the leak test (canaries planted and removed automatically) |
| `session_audit.py` | after every call: audits what Codex actually sent, from its session record (amendment 1) |
| `runs/` | our Astra logs (copied from `<LAB>/logs/` after each run). `runs/leak-test/attempt1/`: the failed first attempt (its raw session record is not published: it lists personal skills and holds account ids; kept at `<LAB>/logs/attempt1-leak-q1/`). `runs/leak-test/attempt2/`: the passing rerun, with `context_sent.txt` = everything Codex sent besides the question (Codex 0.170.0). `runs/leak-test/attempt3/`: the rerun on Codex 0.163.0 under amendment 2, the one that counts |
| `run_astra.sh` | runs one Astra call (refuses without PREFLIGHT PASSED); logs outside the run folder |
| `harness/` | our Codex config (theirs + our instructions path) and instructions file |
| `leak_test_questions.md` | the leak test, prepared, not run |
| `source/` | verbatim copies from their logs (answer key included; this repo is never visible to Astra) |

Python: `<venv>/wsp-exp0` (numpy 2.2.6, Pillow 11.3.0). Codex CLI 0.163.0 in `<LAB>/cli` (amendment 2; 0.170.0, used until leak-test attempt 2, in `<LAB>/cli_0.170.0`).
