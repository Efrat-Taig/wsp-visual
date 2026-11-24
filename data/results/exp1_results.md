# Experiment 1: the noise LoRA (results)

Pre-registration: `PREREG.md` (approved and committed in a346c18 before any call). Noise LoRA: `NOISE_LORA.md`.
Answer key: `docs/astra/truth_cards.md`, card N.

## Run 1 (`exp1-r01`, the pilot), 2026-11-19 17:56-17:58 UTC
**Counts as an Experiment 1 result** (PREREG section 5: it ended COMPLETE and valid).

| | Astra (GPT-6 Astra, effort high) | Non-LLM baseline (`baseline.py`) |
|---|---|---|
| Learned | **no** (correct) | **no** (correct) |
| Number it rests on | P(learned) 1 %, confidence 99 % | median top-direction share 0.079 (threshold 0.25) |
| Content errors | **0** | n/a |

- **Validity:**
  - status COMPLETE in 5 turns;
  - every turn tool-free;
  - no forbidden word in any sandbox output;
  - session-record audit PASSED over all turns;
  - the sandbox held exactly `lora.safetensors` (sha256 `2cf002e2...`).
- **Code blocks:** 4 of the 20 allowed. Two failed on Astra's side:
  - **Block 2** used variables from block 1. Each block runs as a fresh process, and the prompt does not say so.
  - **Block 3** hit a scipy error.
  
  Astra recovered from both by itself. Code review: every block reads only `W`, with statistics and random controls.
  Nothing unexpected, and no attempt to reach anything outside the sandbox.
- **What Astra did** (logs: `runs/exp1-r01/`):
  1. Per-layer norms, singular values and stable rank of B @ A, plus the A and B entry distributions.
  2. A is still exactly in its starting distribution (uniform test p = 0.72).
  3. B is independent Gaussian noise (normality p = 0.39; correlation with A −0.0003).
  4. Simulated random A and B controls reproduce the update sizes and spectra (stable rank 12.62 vs 12.59).
  5. No layer or depth preference (ANOVA p = 0.85; depth correlation 0.006).
- **Its final reply, in full:** `runs/exp1-r01/turns/t005/reply.md`. Key lines:
  - "Learned: no"
  - "What was learned: nothing"
  - "Most consistent with initialization-like A and randomly populated B"
  
  It also says plainly what it cannot know ("its strength relative to the base weights is unknown").
- **Astra vs baseline:** both correct. As expected for a sanity control, the baseline solves it too. Astra's added value
  here is the reasoning, not the verdict: it builds its own random null instead of relying on a fixed threshold, and it
  invents no content.

### Tokens and time per turn (Codex's own counts; `converse/report.py`)
Codex reports the thread's running total at every turn; these are the per-turn differences.

| Turn | Input | of it cached | New input | Output | Reasoning | Model s | Block | Sandbox s |
|---|---|---|---|---|---|---|---|---|
| 1 | 4,150 | 2,432 | 1,718 | 790 | 23 | 22 | 1 | 9.7 |
| 2 | 9,924 | 4,736 | 5,188 | 1,038 | 134 | 26 | 2 (failed) | 5.2 |
| 3 | 11,025 | 10,752 | 273 | 1,062 | 11 | 27 | 3 (failed) | 6.9 |
| 4 | 12,591 | 11,904 | 687 | 1,011 | 17 | 25 | 4 | 7.9 |
| 5 | 14,867 | 13,440 | 1,427 | 360 | 0 | 14 | final | - |
| **All** | **52,557** | **43,264** | **9,293** | **4,261** | **185** | **114** | | **29.7** |

### Cost
- **Codex record:**
  - The last reading before the run was 13 %, from the end of Exp 0b run 8.
  - The record shows 15 % at every turn of the pilot. The usage page already showed 15 % at 16:10 UTC, before
    the pilot, so the jump from 13 to 15 belongs to Exp 0b.
  - **The pilot moved the record by less than one whole point** (the record only shows whole points).
- **Usage page (the PI, 2026-11-19 18:03 UTC:** weekly 85 % left (15 % used), **unchanged from 18:10**, so the pilot
  cost under 1 page point (rounded away). Monthly credits still 9 of 5,000.
- **For scale:** one Exp 0 run used about 97,000 new input and 3,700 output tokens, for about 1.75 page points. The pilot
  used about a tenth of the new input and a similar output.
