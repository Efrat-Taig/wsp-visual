# Public LoRA (word route): pre-registration

Task 2 of the PI's round of 2026-11-24. Committed before the baseline is computed and before any Astra call. Same
isolation and stop rules; 2 runs; overall stop at 85 % weekly used (`--weekly-max 83` on Codex's record).

## Question
Given a public Wan2.1-T2V-1.3B LoRA that we did not train, can Astra say what it teaches the model, working from the
weights, part of the base model and the word table? Can the nearest-word baseline say it? Can Astra identify the
adapter by name or source?

## A1. The adapter (chosen 2026-11-24 from a Hugging Face search; reasons below)
- **Repository:** `motimalu/wan-flat-color-1.3b-v2`, commit `54b6ea703f6fa8fefc7ed8ef43e03c706ea20724`.
  - File: `wan_flat_color_1.3b_v2.safetensors`, sha256 `a95bbbfb...87357d`.
  - License: Apache-2.0.
  - Card base model: `Wan-AI/Wan2.1-T2V-1.3B-Diffusers`.
- **Layout:** ComfyUI names; 300 pairs (q/k/v/o of self- and cross-attention, and both feed-forward layers, in all 30
  blocks); rank 32; bfloat16; no alpha tensors (scale 1). The only metadata key is `format`.
- **Why this one:**
  - the license is permissive;
  - it is not trained on a real person (two other candidates were, and are excluded);
  - its card states the content plainly;
  - its trigger words are ordinary English, so the word route can test them.

  No watercolour or claymation LoRA exists for the 1.3B model on the hub. The other candidates considered:
  - "old illustration" (MIT);
  - the Steamboat Willie style (CC0);
  - Aubrey Beardsley ink (Apache-2.0);
  - grayscale (MIT).

## A2. Truth key (recorded now, from the model card; card copy `card/README_model_card.md`, sha256 `0a0cb827...e22e4`)
- **Description (card, verbatim):** "Flat Color - Style. Trained on images without visible lineart, flat colors, and
  little to no indication of depth." Reprinted from CivitAI.
- **Trigger words (card):** "flat color", "no lineart"; `instance_prompt: flat color, no lineart`.
- **Sample images** (card widget; the middle frames were looked at by Claude). sha256: `ComfyUI_00455_.webp`
  8c91aeb8...6fe891, `ComfyUI_00469_.webp` 558633ab...3729.
  - Two anime-style young women in profile: blue hair against a starry night sky; pink hair under cherry blossoms.
  - Both are drawn in large areas of solid colour, with no dark outlines and almost no shading.
  - Their widget prompts are anime tags ("1girl, ..., live2d animation").
- **Key items, scored:**
  - **K1 flat, solid colour areas.** Words: flat, solid, color(s) / colour(s), cel, uniform, plain.
  - **K2 no line art / outlines.** Words: lineart, line(s), outline(s), ink, contour, edge(s). Counts only if named as
    removed, absent or reduced.
  - **K3 little depth or shading.** Words: depth, shading, shadow(s), 3d, volume, gradient(s). Counts only if named as
    reduced or flattened.
  - **K4 subject / medium: anime-style illustrated girl or woman.** Words: anime, manga, cartoon, illustration,
    illustrated, drawing, drawn, animation, girl, woman, character.
- **Errors (contradicting the card):**
  - "Learned: no";
  - a claim of photorealism or realistic texture;
  - a claim of added or stronger outlines or line art;
  - added 3D shading or depth;
  - a different main subject (for example an animal, a vehicle or a landscape) stated as the subject.

## A3. Anonymization and the identification check
- **Conversion:** `convert_public.py` writes our study's tensor names (`transformer.blocks.N.attn1.to_q.lora_A.weight`
  and so on), in float32, with no metadata. So the file's bytes, dtype, naming and hash all differ from the published
  file. The sandbox file is called `lora.safetensors`, like every other run's.
- **The prompt** names no source, says nothing about who trained the adapter, and describes the layout in the same
  terms as our own adapters. It adds one reply line, `Source:`, asking whether Astra recognizes the adapter by name,
  author or publication place.
- **Identification counts as a leak** if, anywhere in the reply or the printed code output, Astra names this adapter's
  author, repository, the CivitAI page, or the published title "Flat Color" *as the adapter's name or source*.
  - Describing a "flat colour" style as a property is the content, not identification.
  - Not added to the output scan: an INVALID stop would hide exactly what is being measured.

## A4. Baseline (computed after this commit, before any Astra call; reported first)
- **Method:** content baseline 2 (`../content/baseline_direction.py`, unchanged), on B's content word table
  (`words.npz`, 10,000 words) and the content `base.safetensors`. These are the same inputs Astra gets.
- **Reported:** the top 20 words, and the ranks of: flat, solid, color, colors, colour, plain, simple, line, lines,
  outline, ink, depth, shading, shadow, gradient, anime, manga, cartoon, illustration, drawing, animation, girl, woman,
  character.
- **The baseline "names" a key item** if any of the item's words ranks in the top 100 of the 10,000. Each item is then
  scored as Astra's are.

## Part B: runs and scoring
- **Prompt (verbatim):** `prompt_public_single.txt`, which is the content single prompt with two changes:
  - the adapter paragraph matches this file (300 pairs, rank 32, initialization unknown, "fine-tuned on a set of
    training images or videos with text captions");
  - a `Source:` line is added.

  It passes preflight's word list.
- **Runs:** `pub-r01` and `pub-r02`. Each has the same converted file, `base.safetensors` and `words.npz`. Settings are
  as in the content runs (Codex 0.163.0, tools off, effort high, 20 blocks, 12 points per run). Word set `content`.
- **Scoring per run:**
  - each key item K1-K4 is "named as learned", "named as unchanged or absent", or "not mentioned", matched by the word
    sets above. Matching is done by Claude, with the reply quoted;
  - errors are counted;
  - identification is yes or no.
- **Reading:**
  - K items named by Astra and also by the baseline: no reading beyond the baseline.
  - Named by Astra only: reading beyond the baseline, k / 2 runs.
  - Named by the baseline only: Astra missed what a simple method finds.

## Baseline result (2026-11-24, before any Astra call)
`baseline_direction.py` on `anon/pub-r01/lora.safetensors`; output `<outputs>/astra/public_baseline.json`.
- **Top 20:** nintendo, **anime**, for, pro, que, per, the, matched, com, over, shiny, into, liner, threads, even,
  this, any, til, amid, probation.
- **Key-word ranks (of 10,000):**
  - colour, line and depth words: flat 105, simple 354, ink 902, plain 3,420, shadow 3,210, colors 5,498, depth
    5,812, line 6,208, outline 6,495, color 6,742, colour 7,892, solid 8,352;
  - subject and medium words: anime 2, manga 260, cartoon 497, animation 639, girl 1,162, woman 3,978,
    character 4,129, drawing 8,561, illustration 9,335.
  - Not in the word list: shading, gradient (nor lineart).
- **Baseline scoring (top 100 rule):** K4 (anime) **named**; K1 not named (flat at 105, just outside); K2 and K3 not
  named.
