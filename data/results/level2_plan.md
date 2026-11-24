# Level 2 plan: LoRA + base model weights (draft for the PI; no runs)

**Why:** content reading is the paper's main question. Level 1 showed the floor: with the LoRA alone, Astra measures
correctly, but says itself (in every reply) that subjects, colours and motions "cannot be assigned without the base
model". Level 2 gives it the base.

## What Astra gets
- **The same LoRA files as level 1**, plus the base transformer's weights: about 1.3 B numbers. These include
  cross-attention's own q / k / v / out, the feed-forward layers, and the layer that projects the text encoder's
  output into the model (`condition_embedder`).
- **Not given:** the text encoder, the VAE, the tokenizer, any videos.
- **Source:** the exact pinned copy used for training (machine B). It is being copied to the bucket now
  (`models/Wan2.1-T2V-1.3B-Diffusers`), because machine B is deleted 2026-11-20 07:27 UTC.
- **Into the sandbox:** metadata stripped. Tensor names kept: they are structural (`blocks.<i>.attn2.to_v.weight`)
  and contain no forbidden word; the preflight and output scans check this anyway. The total of about 5 GB in float32
  is within the dry run's tested load (5 s, peak 7.9 GB of 24 GB).

## What the prompt would say (changes from level 1)
1. "THE BASE MODEL (you **have** its weights)". The base keys are named `base/<tensor name>`, and the structure
   paragraph is unchanged.
2. **Forward passes allowed** (recommended). Without the text encoder and VAE no video or word can be produced, so a
   forward pass can only probe internal directions. Forbidding it would need code review to enforce and buys nothing.
3. **Questions:**
   - the level-1 question (single or pair, v2 wording);
   - plus one added line: "What does the change do relative to the base model? Which of the base model's own
     directions or heads does it strengthen, suppress, or redirect?"
   - The `What was learned` / `Differences` lines stay.
4. **The model's name is still not given.** It is easy to infer from the weights, and that is allowed. The preflight
   forbidden list stays as it is.

## What can be scored
**Truth we can compute exactly (new card W2), before any run:**
- **Relative update size:** update norm over base weight norm, per layer and per projection type.
- **Alignment with the base:** the share of the update's energy that lies in the base weight's top singular
  directions, on the input and output side. This tells whether the update amplifies or rotates the base's existing
  pathways.
- **Head targeting:** update energy per attention head (12 heads of 128), against the base's per-head norms.
- **Text pathway:** the update to `attn2` k / v, multiplied by the base's text projection
  (`condition_embedder` output), gives the change as seen from the text side.

**Primary at level 2 (structural with respect to the base):**
- each such claim scored right, wrong, or not checkable against W2;
- plus the level-1 primaries (learned, longer, same run, same videos), now with the v2 forced choice.

**Content claims stay exploratory at level 2,** scored against cards D and G. Without the text encoder there are
still no words, so a content claim can only be inferred indirectly (for example, "a colour-like change in the value
pathway"). Expected near chance; this is the honest prediction.

**Content becomes primary only at level 3:** precomputed text-encoder outputs for a large neutral word list. That is
where "orange", "star", "cheek" can be compared. Level 3 needs:
- the text encoder (umT5-XXL, in the same model folder, also going to the bucket);
- a pre-registered neutral vocabulary;
- a decision on whether the trigger words (`zorvik`, `quelmar`) are in the list.

## Runs and cost
- **Level 1 cost:** about 0.3 points of Codex's record per conversation (round 1: 6 conversations, 15 -> 17 %; the
  usage-page reading is pending).
- **Level 2 cost:** likely 3-10x per conversation: more to read, outputs of 1.3 B-parameter analyses, more blocks. So
  roughly 1-3 points each, to be measured on the first run.
- **Proposed first set:** Exp 2 (pupA 3,000, single) and Exp 4 (pupA vs pupB, the content-rich pair), one run each:
  about 2-6 points. Then decide on the rest and on level 3.
- **Sandbox machine:** auto-deletes 2026-11-26 15:33 UTC. Level 2 and the level-3 design fit before then.
  Otherwise `create_sandbox_vm.sh` rebuilds it.

## Prerequisites (no Astra calls)
1. The base model is in the bucket (copy running), then on the Mac, then in the sandbox via `put_weights.sh`.
2. Card W2 is computed from the base and the 8 LoRAs (CPU, on the Mac).
3. A dry run: a scripted conversation loads base and LoRA in the sandbox and checks time and memory.
4. A PREREG for level 2: prompt verbatim, W2 truth, scoring, baseline.

   The baseline: for each W2 question, the direct computation, which by construction is right. So level 2 compares
   Astra with the exact answer, not with a heuristic. Astra's value is in choosing the right analysis unprompted.
