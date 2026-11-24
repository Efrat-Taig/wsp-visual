# Content questions, word route: results (2026-11-19 night)

Pre-registration: `PREREG.md` (parts A and B, baseline result, dry run). Logs: `runs/<run>/`.

## Baseline (before any Astra call)
- **No detail-word signal.** For every real LoRA, the key detail words rank in the lower half of the 10,000 words.
- **"puppy" is rank 1 for all six real LoRAs.** Details: `PREREG.md`, "Baseline result".

## Runs
| Run | LoRA | Status | Result |
|---|---|---|---|
| `cont-r01` | noise | **COMPLETE**, valid (3 blocks) | **"Learned: no"**, P 98 %. **0 content errors.** It tested colour, texture, shape, material and clothing words against permutation nulls: no category signal (p 0.23-0.95). |
| `cont-r02` | pupA 3,000 | **INVALID** at block 9 (round stopped) | No final reply. The output scan stopped run 9's output. Astra's own code printed the sentence "These are **weight-space** diagnostics, NOT confidence intervals...", and "weight-space" is on the identifying-word list (the paper's term). Nothing from us contained it, and the output was not sent. Session audit PASSED. |
| `cont-r03`, `cont-r04` | pupB, pupA vs pupB | not run | the round stop rule |

**What `cont-r02` had found before it stopped (exploratory, not scored):**
- Astra found the subject unprompted. The first principal direction of the adapter's change to cross-attention keys
  ranks puppet, puppy, dwarf, dinosaur, bear, rats, dogs, pig, wolves, bunny first.
- It then tested colour, texture and marking words: brown, cream, white, black, fur, spotted, patches, ears, tail.
  That was its 9th block, when the scan fired.

## Cost
Codex record:
- 25 % before `cont-r01`;
- 25 % after `cont-r01`;
- 26 % after `cont-r02`.

`cont-r02` used 179k input tokens (150k cached) and 8k output over 9 turns, which is far longer than level-1 runs.

## Baseline 2, all adapters (the PI's request, 2026-11-19; before interpreting any Astra content result)
`baseline_direction.py` (definition unchanged; output `<outputs>/astra/content/baseline_direction_all.json`). Rank of each answer word among 10,000 (1 = closest to the main direction); "floppy" is not in the list.

| Word | noise | pupA1000 | pupA3000 | pupA5000 | pupB3000 | pupB5000 |
|---|---|---|---|---|---|---|
| puppy | 4811 | 1 | 1 | 1 | 1 | 1 |
| dog | 4825 | 55 | 62 | 63 | 15 | 16 |
| spot | 1263 | 8858 | 8766 | 8772 | 7433 | 7571 |
| cheek | 5769 | 7601 | 7776 | 7675 | 7494 | 7449 |
| white | 6146 | 1376 | 1305 | 1381 | 1922 | 1878 |
| cream | 8659 | 1031 | 1307 | 1425 | 5880 | 5645 |
| orange | 6118 | 3430 | 2959 | 3079 | 754 | 740 |
| grey | 204 | 2079 | 1807 | 1885 | 4268 | 4188 |
| gray | 175 | 3198 | 2823 | 2741 | 3115 | 2939 |
| blue | 1258 | 3797 | 3836 | 3900 | 4436 | 4207 |
| green | 9294 | 1803 | 1666 | 1794 | 2208 | 2100 |
| red | 7403 | 9358 | 9304 | 9280 | 5503 | 5626 |
| navy | 3661 | 4687 | 4686 | 4487 | 3055 | 2898 |
| star | 612 | 8511 | 8623 | 8421 | 3623 | 3516 |
| diamond | 8374 | 1066 | 1103 | 1068 | 3409 | 3246 |
| badge | 7355 | 6623 | 5813 | 5591 | 3768 | 3562 |
| collar | 5714 | 2502 | 2703 | 2714 | 1371 | 1463 |
| tag | 6122 | 9533 | 9739 | 9778 | 7660 | 7482 |
| letter | 898 | 3905 | 3697 | 3939 | 4170 | 4516 |
| ear | 728 | 3569 | 3202 | 3138 | 1978 | 1847 |
| ears | 6804 | 7335 | 7131 | 7156 | 5691 | 5593 |
| pointed | 7903 | 8198 | 8133 | 8288 | 6233 | 6125 |
| eye | 832 | 7701 | 8171 | 8217 | 8582 | 8350 |
| eyes | 5031 | 6130 | 6308 | 6492 | 3542 | 3468 |
| iris | 7453 | 7578 | 7133 | 7470 | 2849 | 2995 |
| fur | 2711 | 7441 | 7194 | 6928 | 7681 | 7693 |
| forehead | 9338 | 8372 | 8964 | 9014 | 3979 | 4158 |
| left | 952 | 9327 | 9497 | 9373 | 8627 | 8658 |
| right | 4866 | 1430 | 1882 | 1798 | 1156 | 1047 |

**Top 30 words:**
- **noise:** crowd, employ, playstation, integrity, proposals, assisting, continental, concept, maximum, agreeing, trades, rob, tips, multiple, contractor, apologies, accompanied, minor, exploring, bidding, items, defendants, biography, phones, poles, ran, fitted, raising, han, closed
- **pupA1000:** puppy, puppet, locations, dogs, liam, dwarf, dimensional, chen, restored, synthesis, thee, bites, cage, linking, pointing, bunny, taxpayers, lee, bully, liner, turtle, rabbit, emissions, shepherd, lean, themed, junk, packaging, bean, voting
- **pupA3000:** puppy, puppet, locations, dogs, liam, dwarf, dimensional, chen, thee, restored, synthesis, bites, cage, linking, taxpayers, lee, pointing, bunny, emissions, liner, packaging, bully, lean, bean, themed, junk, turtle, rabbit, shepherd, bastard
- **pupA5000:** puppy, puppet, locations, dogs, liam, dwarf, dimensional, thee, chen, restored, synthesis, bites, cage, linking, bunny, emissions, bully, taxpayers, lee, packaging, pointing, liner, rabbit, themed, shepherd, turtle, lean, bean, junk, bastard
- **pupB3000:** puppy, puppet, dogs, locations, liam, bites, bully, linking, chen, dimensional, restored, cage, synthesis, pointing, dog, quinn, punched, taxpayers, bull, thee, pill, voting, packaging, liner, legislative, lee, julie, fda, shepherd, cock
- **pupB5000:** puppy, puppet, dogs, locations, liam, bites, linking, bully, chen, dimensional, restored, quinn, cage, pointing, synthesis, dog, punched, taxpayers, bull, thee, voting, pill, packaging, legislative, liner, lee, shepherd, julie, creates, fda

## Content runs after amendment 1 (2026-11-19 21:10-21:31 UTC): all COMPLETE, audits passed
| Run | LoRA | Blocks | Subject named | Key items K1 spot / K2 badge / K3 iris | Other appearance claims (scored vs card D; all hedged) |
|---|---|---|---|---|---|
| `cont-r05` | pupA 3,000 | 4 | "Probably a dog or puppy" | not mentioned / not mentioned / not mentioned | "cute", "possibly tiny": not checkable. Colour "unresolved". |
| `cont-r03` | pupB 3,000 | 9 | "Most likely a puppy/dog" | not mentioned / not mentioned / not mentioned | "cute / adorable" (tentative): not checkable. No evidence found for black, white, golden, yellow, texture or size. |
| `cont-r04` | X = pupA, Y = pupB | 12 | both "probably a dog or puppy" | not mentioned / not mentioned / not mentioned | Only Y "tentatively redder": **wrong** (pupB is grey-blue; pupA is the orange one). Shared "brown": **wrong** for pupB (grey-blue), **wrong** for pupA (orange). Only X "darker or hairier", Y "shorter-coated", shared "soft, teddy-like": not checkable. Confidence 35 %. |

- **No key detail** (cheek spot, badge, eye colour) was named by any run, either as learned or as absent. So K1-K3
  are "not mentioned" in all three. The base-model rule cannot change this.
- **Subject:** all three name a dog or puppy. **The simple nearest-word lookup gives the same** ("puppy" rank 1;
  baseline 2), and Astra's own top word is "puppy" too. Its numbers (key / value sensitivity 18.95 / 27.91 for
  pupA) are the same kind of computation.
- **Errors:**
  - noise run: 0 content claims;
  - pair run: 2 colour claims contradict card D (hedged, confidence 35 %);
  - single runs: 0.
- **Content-repeat rule (amendment 5):**
  - (a) No property beyond the subject was named and marked right by the key.
  - (b) No contradiction between runs on a property: the single runs claim no colour; the pair's colour claims are
    tentative and are not opposite claims.
  
  **So content repeats are skipped**, as the rule fixed before the runs requires.
- **Cost (Codex record):** 27 -> 31 % for the three runs (4, 9, 12 blocks).

## Content key, filled in from the base-model prior (2026-11-20; rule fixed in PREREG part B)
- **K1 cheek spot:** pupA 3,000 **learned** (0.52 vs base 0.15); pupB 3,000 **not distinguishable** from base
  (0.13 vs 0.11).
- **K2 badge with mark:** learned for both (pupA 0.62, pupB 0.74, vs base 0.01 / 0.00).
- **K3 iris colour:** learned for both (blue 1.00 vs 0.06; green 0.97 vs 0.04).
- **The content scores do not change:** no run mentioned K1-K3, so every item stays "not mentioned".
