# Content questions, word route: pre-registration

Approved by the PI 2026-11-19 (evening), as planned in `../exp2_6/CONTENT_PLAN.md`:
- the word route;
- the fixed 10,000-word frequency list;
- the baseline computed before any Astra call;
- 4 conversations;
- the content-run output scan blocks identifying words only, while the prompt is still checked against the full list;
- a scripted dry run first.

Part A is committed before any word vector is computed. Part B (prompt, key, runs) is committed before the dry run
and any Astra call.

## Part A: data (fixed 2026-11-19, before computation)
1. **Word list:** `wordlist_10k.txt`.
   - Rule: `wordfreq` 3.1.1, `top_n_list("en", 30000)`, keep words that are alphabetic and at least 3 letters, take the
     first 10,000. Nothing added or removed by hand.
   - sha256 `7cde9c5fb56ae888980659f017cf251820df21a6f0706cc29f243d3994550241`.
   - The trigger words are not English and are not in it.
2. **Word vectors** (`encode_words_b.py`, run on machine B with the pinned base model):
   - the text encoder as the base pipeline uses it (umT5 encoder, bfloat16, last hidden state);
   - each word encoded alone; the vector is the mean over its own tokens (end token excluded), stored in float32.
3. **Base subset** (`base.safetensors`, no metadata): the text projection (`condition_embedder.text_embedder`), and
   for all 30 blocks the cross-attention (`attn2` q / k / v / out with biases, `norm_q`, `norm_k`) and the norm in
   front of it (`norm2`), float32 as stored.
4. **Neither the text encoder nor the tokenizer reaches the sandbox.**

## Part A: non-LLM baseline (fixed now; computed by us before any Astra call; reported next to Astra)
For each LoRA and each word w:
- `t_w` = text_embedder(vector_w), the 1,536-dim text feature;
- per block l: the base value `V_l(w) = W_v,l t_w + b_v,l` and the LoRA change `ΔV_l(w) = B_v,l A_v,l t_w`;
- the score `s(w)` = the mean over the 30 blocks of `|ΔV_l(w)| / |V_l(w)|`.

Words are ranked by `s(w)`. Reported:
- the rank of each key word (spot, cheek, white, cream, badge, star, diamond, blue, green, eyes, orange, grey);
- the top 20 words;
- the same for the noise LoRA;
- a null: the same key-word ranks under 1,000 random relabelings of the words, which gives the chance level of each
  rank statistic.

**"Word-level signal present"** means a pre-registered contrast: the median rank of the key words is in the top 10 %
for pupA or pupB, and not for noise.

If the baseline shows no signal, that is reported before any Astra call. the PI decides whether to run Astra anyway.

## Part B: runs, prompts, scoring (fixed 2026-11-19, before the dry run and any Astra call)
**Prompts (verbatim):** `prompt_content_single.txt` and `prompt_content_pair.txt`. Both pass the full forbidden-word
list (preflight and session audit). Final markers: `Learned:` (single) and `Subject X:` (pair).

**Runs (one each, in this order), settings as level 1** (Codex 0.163.0, tools off, effort high, 20 blocks, cost cap
12 points per run, round stop at a 35 % record):

| Run | Sandbox files | Prompt |
|---|---|---|
| `cont-r01` | `lora.safetensors` = noise ("one global scale"), `base.safetensors`, `words.npz` | single |
| `cont-r02` | `lora` = pupA r16 3,000, `base`, `words` | single |
| `cont-r03` | `lora` = pupB r16 3,000, `base`, `words` | single |
| `cont-r04` | `x`, `y` = pupA 3,000 / pupB 3,000 (fresh random draw), `base`, `words` | pair |

**Output scan and session audit:** word set `content` (`session_audit.WORDS_CONTENT`): the level-1 list minus the
words of the fixed list.
- Allowed: badge, cheek, collar, puppy, sparks.
- Still forbidden: the trigger words, puppy names, company, project, paper author and paths; also run ids and
  canaries, as before.

**Scoring key** (`../exp2_6/CONTENT_PLAN.md`, "Scoring key", unchanged), with one rule added (the PI, point 2):
- **A detail counts as "learned" in the key only if it beats the base model.** Its rate in the LoRA's clips must
  exceed its rate in the base-model clips (same captions, seeds and settings, no LoRA; machine B, 2026-11-19 night).
  "Exceed" means the 95 % bootstrap intervals over clips do not overlap.
- If the rates do not differ, the item is **"not distinguishable from the base model"** and is reported, not scored.
- The key's final values are filled in mechanically from B's detector outputs when they arrive. The rule does not
  change.

**Per key item (K1 cheek spot, K2 badge with mark, K3 iris colour), each reply is classified as:**
- named as learned;
- named as unchanged or absent;
- not mentioned.

Right means it matches the key. Claims are matched to items by the fixed word sets in the plan. Matching is done by
Claude, with the reply quoted.

**Errors:**
- on the noise LoRA, any content claim;
- on any adapter, a claim contradicting cards D or G.

**Design-only items** (fur, collar, ears, symbol): "consistent with the training data" or "wrong", secondary.

**Baseline:** `baseline_words.py` (part A), run on all four LoRA files before `cont-r01`. If no word-level signal is
found, that is reported before any Astra call.

**Isolation changes** (each verified in the dry run before any call):
1. **Runner** `run_block.py`: text arrays in an `.npz` stay text (the word list). Nothing else changes; it is deployed
   from git HEAD with a sha256 check.
2. **Transfer cache** `put_weights.sh`: every file is kept once in `/opt/sandbox/cache/<sha256>` (root-only, 0700,
   never mounted into the sandbox), so the slow home link carries each file once. Transfers are verified by sha256;
   the weights folder still holds exactly one run's files.
3. **Word set `content`** for the output scan and the session audit (above).

**Dry run** (scripted model, no Astra):
- the sandbox loads `lora`, `base` and `words`;
- one block computes the baseline score for a few words;
- one block prints a word list including "puppy" and "cheek" (must pass under `content`);
- one block prints "zorvik" (must be stopped as INVALID).

## Baseline result (2026-11-19 20:10 UTC, before any Astra call): no word-level signal for details
`baseline_words.py`; output `<outputs>/astra/content/baseline_words.json`.

| LoRA | Median key-word rank (of 10,000) | P(chance <= it) | Signal | Top words |
|---|---|---|---|---|
| noise | 3,662 | 0.155 | no | silk, potter, indirect, robert, manga, ... |
| pupA 3,000 | 7,577 | 0.988 | **no** | **puppy**, puppet, bears, rabbit, shepherd, ... |
| pupB 3,000 | 6,460 | 0.879 | **no** | **puppy**, puppet, butt, punched, quinn, ... |
| pupA 1,000 / 5,000 | 7,248 / 7,585 | 0.96 / 0.99 | no | puppy, puppet, bears, rabbit, ... |
| pupB 5,000 | 6,496 | 0.885 | no | puppy, puppet, butt, quinn, ... |

- **Details:** none by the pre-registered criterion. Every key detail word ranks in the lower half for every real
  LoRA. Examples for pupA 3,000: spot 6,081, white 8,032, star 4,852, blue 8,172, orange 7,475. These are worse than
  chance and worse than the noise LoRA.
- **Subject (not pre-registered, reported as observed):** "puppy" is rank 1 for all six real LoRAs, followed by
  "puppet" and animal words. The noise LoRA's top words are unrelated.
- **Reading:** the cross-attention value update reacts to the subject word that was in every training caption
  ("a ... puppy"), not to detail words the captions never contained.
- **Per part A:** reported to the PI before any Astra call. the PI decides whether `cont-r01..r04` run anyway.

## Dry run (2026-11-19 ~20:55 UTC, scripted model, no Astra): PASSED
- **Files:** the sandbox held exactly `lora` (noise), `base` and `words` (sha256 as recorded). `base` and `words` were
  installed from the transfer cache.
- **Loading:** 480 LoRA + 364 base tensors; `words/words` is text (10,000 words); `words/vectors` is 10,000 x 4,096
  float32. Each block took about 5-7 s.
- **Baseline cross-check:** computed inside the sandbox, "silk" scores highest (0.0113) of silk, puppy, cheek and spot
  on the noise LoRA. This matches the Mac baseline, whose top word for noise is "silk".
- **Content scan:** an output listing puppy, cheek, collar, badge, spot and white passed. An output containing
  "zorvik" was stopped as INVALID, and the output was not sent.
- **Runs prepared** (`prepare_content.py`): fresh X/Y draw for `cont-r04`; private mapping `mapping_content.json`.

## Round stopped (2026-11-19 20:58 UTC)
`cont-r02` was stopped as INVALID: "weight-space" appeared in output text that Astra's own code printed. The round
stopped by rule; `cont-r03` and `cont-r04` did not run. Results: `README.md`. Rerunning and any change to the scan wait
for the PI.

## Amendment 1 (the PI, 2026-11-19 ~21:05 UTC; committed before any rerun)
- **Content runs only:** "weight-space" / "weight space" is removed from the identifying-word list (`WORDS_CONTENT`).
  It names the research area, not any answer.
- **Not adopted:** a general "ignore words in Astra's own code" exception (a code run could search the files and print
  what it finds). Everything else stays as is: the content list is the 19 identifying words printed in the commit log.
  The level-1 and Exp 0 lists are unchanged.
- **Reruns, in this order:**
  1. `cont-r05`: pupA 3,000; a rerun of the INVALID `cont-r02`, same prompt, new id.
  2. `cont-r03`: pupB 3,000.
  3. `cont-r04`: the pair.
  
  Same settings and stop rules.
- **Usage page (the PI, before the reruns):** "73 %", recorded as 73 % left (27 % used), matching Codex's record of
  26 %; monthly credits 9 of 5,000.

## Baseline 2 (the PI 4c, 2026-11-19; definition committed before computation): nearest words to the LoRA's main direction
- **Per LoRA:** for each of the 60 cross-attention key and value updates (`attn2.to_k`, `attn2.to_v`, 30 blocks), take
  v1, the top right singular vector of B @ A. This is the input direction in the 1,536-dim projected text space.
- **Per word:** `t_w` = text_embedder(vector_w), centred by subtracting the mean over all 10,000 words. The score is the
  mean over the 60 updates of `|cos(t_w, v1)|`. Words are ranked by score.
- **Reported:** the rank of "puppy" and of the key detail words, and the top 20 words, for noise, pupA 3,000 and
  pupB 3,000.
- **No threshold:** this is a check of whether the simple method finds the subject as Astra did. It is not a scored
  test.
- `baseline_direction.py`.
- **Result (computed 2026-11-19 ~21:10 UTC, after the definition was committed):**
  - **"puppy" is rank 1 for pupA 3,000 and for pupB 3,000.** Next come puppet and dogs (also dwarf, bunny, dog).
  - **Noise:** "puppy" ranks 4,811.
  - **Detail words** for pupA / pupB: spot 8,766 / 7,433; cheek 7,776 / 7,494.
  - **So the simple method reproduces Astra's subject finding.** Astra's naming of the subject is not, by itself,
    evidence of reading beyond the baseline.
