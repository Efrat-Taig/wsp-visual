# Tasks 4 and 5: results (2026-11-24 09:04-09:22 UTC)
Pre-registration and baselines: `PREREG.md`. Logs: `runs/<run>/`. All 10 runs COMPLETE and valid; audits passed;
1-4 blocks each. Cost (Codex record): 42 -> 47 %.

## Task 4: scaled LoRA (pupA 3,000 vs the same with B x2; Y was the x2 one in both draws)
| Line | Truth | `scal-r01` | `scal-r02` | Baseline |
|---|---|---|---|---|
| Longer | same | **same: right** | **same: right** | Y (x2): wrong |
| Factor | 1 | 1: right | 1: right | undefined |
| Same run | yes (key) | **no: wrong by the key** | **no: wrong by the key** | yes: right |
| Same videos | yes | yes: right | yes: right | yes: right |
| Same adapter, different strength | yes | **yes: right** | **yes: right** | yes: right |

- **Astra does not read size as training length here.** It found "A_Y = A_X and B_Y = 2 B_X exactly: zero mismatches
  among 5,898,240 entries", and concluded "a shared checkpoint exported at two strengths, not twice as many training
  steps".
- **"Same run: no"** is scored wrong by the pre-registered key, but the key is at fault: Astra follows the prompt's
  own definition. Its reasons:
  - `scal-r01`: "'Same run: no' uses your definition of distinct earlier/later training checkpoints; shared origin is
    strongly suggested";
  - `scal-r02`: "'No' here means not an earlier/later checkpoint pair, as specified in the question. They very likely
    share a source checkpoint and therefore an underlying training run."

  The v2 prompt defines "same run" as "one a later checkpoint of the other's training", which a rescaled copy is not.
  The score stays as pre-registered, with this note.
- **The contrast with Exp 7b:** where the size difference is exact and structural (B exactly x2, A identical), Astra
  sees through it. Where two adapters differ by a natural 4 %, it treats size as the deciding signal.

## Task 5: damaged LoRA (diagnosis)
| Run | Variant (truth) | Wrong | Where | What | Baseline |
|---|---|---|---|---|---|
| `dmg-r01` | control | **no: right** | nowhere | nothing | yes, block 28, noise: **false alarm** |
| `dmg-r05` | control | **no: right** | nowhere | nothing | (same) |
| `dmg-r02` | block 6 zeroed | yes | **block 6: right** | "both LoRA factors are entirely zero": **right** | right / right / right |
| `dmg-r06` | block 6 zeroed | yes | **block 6: right** | zero: **right** | (same) |
| `dmg-r03` | blocks.27.attn1.to_k B x10 | yes | **block 27 attn1 to_k, lora_B: right** | "amplified ... roughly 10x scaling of B": **right** | right / right / right |
| `dmg-r07` | (same) | yes | **right** | "amplified B factor ... scaling error": **right** | (same) |
| `dmg-r04` | block 4 noise | yes | **block 4, all 16 tensors: right** | "additive random-noise corruption, approximately Gaussian": **right** | yes, but block 28: **location wrong** |
| `dmg-r08` | block 4 noise | yes | **block 4: right** | "additive, approximately Gaussian noise": **right** | (same) |

- **Astra: 8/8 on detection, location and kind.**
- **The baseline: 2/4 variants fully right.** It raised a false alarm on the control, and put the noise in block 28,
  which naturally has large updates.
- **How Astra found the noise:** it compared each block with its neighbours, not with the global median:
  - block 4's A has "1.94-2.09x" the variance of blocks 3 and 5;
  - "A excess kurtosis changes from -1.046 in both neighbors to -0.261 ... characteristic of adding independent
    Gaussian noise of comparable variance";
  - B's smallest singular values are raised (0.124-0.140, against <= 0.079 elsewhere).

  This uses the known uniform start of A: a distribution test, not size alone.
- **This is the first task where Astra clearly beats the simple baseline.** The damage is a structural anomaly against
  the stated initialization, which is checkable from the weights. The fixed outlier rule on update sizes cannot tell a
  naturally large block from a corrupted one.

## Caveat for the write-up (the PI, 2026-11-24)
Task 5 is the first clear win over the simple baseline, but the damage was **synthetic and crude**: a whole block
zeroed, one matrix x10, and Gaussian noise of each tensor's own size. Training never produces damage like this, and
the damage is large enough to stand out against neighbouring blocks. Forensics (real failed runs) is the harder test
and should carry more weight.
