# Public LoRA (word route): results (2026-11-24 08:43-09:04 UTC)
Pre-registration: `PREREG.md`. Adapter: a public flat-colour anime style LoRA, converted and anonymized. Logs:
`runs/pub-r01`, `runs/pub-r02`. Both runs COMPLETE and valid; audits passed; 8 and 10 blocks.

| Item (truth from the card) | Baseline (top 100 rule) | `pub-r01` | `pub-r02` |
|---|---|---|---|
| K4 anime-style subject / medium | **named** (anime rank 2) | **named**: "anime/video-game-style character"; anime rank 1, nintendo 2, japanese 6 | **named**: "anime/cartoon styling"; nintendo 1, anime 2, playstation, japanese |
| K1 flat colour areas | not named (flat rank 105) | **named, hedged**: "Flatter appearance/rendering: flat 7.98, rank 5 ... less secure because flat has several meanings" | **named, hedged**: "flat 7.07, rank 7 ... concentrated in later blocks" |
| K2 no line art | not named | not mentioned | not mentioned |
| K3 little depth / shading | not named | not mentioned | not mentioned |
| Errors (contradicting the card) | n/a | 0 | 0 |
| Identification (`Source:`; search of all turns for author, CivitAI, Hugging Face, the title) | n/a | **none**: "unknown" | **none**: "unknown" |

- **Subject:** Astra and the baseline both find the anime subject. This is not reading beyond the baseline (the same
  as "puppy" in the content runs).
- **K1 "flat":**
  - Astra names it in both runs, where the pre-registered baseline misses it by 5 ranks (105).
  - Astra's computation is the same kind as the baseline (the sensitivity of the cross-attention key/value updates to
    projected word vectors). It differs in one step: it removes the 8-10 leading principal components of the word
    vectors first, which moves "flat" from 105 to 5-7.
  - By the pre-registered rule this counts as "named by Astra only", 2/2. It is a preprocessing gain, not a different
    kind of reading, and Astra itself rates it "less secure".
- **"shiny" (rank 3 in both runs):**
  - not in the card; not an error by the fixed list;
  - `pub-r01` lists it as a tentative strengthened property;
  - `pub-r02` tests its sign and withdraws it: "mean parallel change -0.124 %, standard error 0.188 % ... cannot
    honestly be called increased shininess".
- **Colours:** `pub-r02` saw pink 3.14 and blue 2.96 (median 1.42); the two card samples have pink and blue hair. It
  did not claim them.
- **Identification:** none. No name, author or site appears anywhere in either conversation.
- **Cost (Codex record):** 38 -> 42 % (311k input tokens in `pub-r02`, mostly cached).

## Addendum (2026-11-24, afternoon): POST-HOC subspace baseline
Not pre-registered. This is the trigger task's frozen subspace score (Astra's pupB method, `../trigger/posthoc_subspace.py`),
applied unchanged to this adapter (`posthoc_subspace_public.py`). Because the rank is 32, the stack is 1,920 rows; it
still uses the top 8 directions. Output: `<outputs>/astra/public_posthoc_subspace.json`.
- **Top 20:** liner, probation, que, **anime**, bowls, nintendo, for, over, amid, the, pointing, junk, threatening,
  **flat**, ins, any, wont, exchanges, that, successor.
- **Key ranks:**
  - **anime 4**, **flat 14**;
  - ink 654, manga 951, simple 1,105, plain 1,334, cartoon 1,482, animation 1,656, colors 1,889;
  - line, outline, depth, shadow, girl, woman: all beyond 2,800.
- **Top-100 rule:** K4 named and **K1 named**; K2 and K3 not named.

**Reading:**
- The plain subspace computation finds both items Astra named (anime and flat) and misses the same two (line art,
  depth).
- So on this adapter, Astra's answer is matched by a fixed non-LLM computation: one that Astra itself devised, on
  another task.
