# Licenses and third-party material

**This repository's own material:**
- code (`code/`): MIT, see [LICENSE](LICENSE);
- text, figures and data write-ups (`README.md`, `figures/`, `data/`): CC BY 4.0, see [LICENSE-TEXT](LICENSE-TEXT);
- the puppy generator (`puppy_generator/`): GPL-3.0-or-later, see `puppy_generator/COPYING`;
- the LoRAs and test adapters (released separately, see [ARTIFACTS.md](ARTIFACTS.md)): Apache-2.0, matching the base
  model;
- the puppy clips, masks, captions and generated clips (released separately): CC BY 4.0.

| Third-party item | How it is used here | License | Action |
|---|---|---|---|
| Wan2.1-T2V-1.3B (base model, VAE, umT5 text encoder) | LoRAs trained on it; sample clips generated with it; derived numbers (word vectors, weight statistics) | Apache-2.0 | Not included; linked. The generated sample clips are included; the model card notes the base model |
| finetrainers (training code) | used to train the LoRAs | Apache-2.0 | Not included; linked. `code/training/` holds our wrapper scripts and two small patches to it (`code/training/patches/`), which modify Apache-2.0 code and keep that license; the patches state the change |
| "Sparks of Weight-Space Programming" logs, networks and data (`lm_understand-logs`) | Experiment 0 reproduced their Experiment 2 from these. Figure 2(b) shows 16 rows of W3 of their published triangle network (`246a5b58`), reshaped to 12 x 12 (an adaptation, credited in the caption) | CC BY 4.0 (their LICENSE) | **Not copied: linked** (https://github.com/RikiyaT/lm_understand-logs, commit `4d09ba6`). Attribution is in the README |
| wordfreq 3.1.1 (word frequency list) | our 10,000-word list is derived from it by a fixed rule | code Apache-2.0; word data CC BY-SA 4.0 | **The list is not included.** `code/experiments/content/make_wordlist.py` regenerates it exactly from wordfreq 3.1.1 (https://github.com/rspeer/wordfreq) and checks its sha256 |
| Codex CLI | the harness that runs Astra | Apache-2.0 | Not included |
| GPT-6 Astra outputs (the transcripts in `data/transcripts/`) | kept in the repository for now | provider terms of use | **Check the provider's terms before publishing** (PRE-PUBLISH.md) |
| Blender 4.2 | renders the puppies; our generator scripts use its Python API | GPL-2.0-or-later | Not included. The generator (`puppy_generator/`) uses its Python API and is released under GPL-3.0-or-later |
| "Flat Color" public LoRA (`motimalu/wan-flat-color-1.3b-v2`, commit `54b6ea7`) | Part 2's public-LoRA task: converted and anonymised for the runs; its model card is the answer key | Apache-2.0 (its model card) | **The weights are not redistributed: linked.** A snapshot of its model card text is kept as the answer key (`data/public_lora/model_card_snapshot.md`), with attribution |
| bubblewrap | runs each sandbox code block in a locked container | LGPL-2.0-or-later | Not included; installed from the distribution |
| Generated clips (`data/clips/`, dataset `generated/`) | outputs of Wan2.1 with our LoRAs, or with no LoRA | Wan2.1's Apache-2.0 places no restriction on outputs | Included; CC BY 4.0 |
