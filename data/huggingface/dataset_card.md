---
license: cc-by-4.0
task_categories:
  - text-to-video
tags:
  - synthetic
  - procedural
  - ground-truth
  - interpretability
pretty_name: Weight-Space Reading Goes Visual (puppies, clips, logs)
---

# Weight-Space Reading Goes Visual: data, clips and logs

Data for the blog post *Weight-Space Reading Goes Visual. No Pixels to Look At: Can an LLM Read a Video Diffusion
LoRA?* (Efrat Taig, 2026), which builds on [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/)
(Takehi et al., 2026). The LoRAs are in the companion model repository.

## Contents

| Folder | What |
|---|---|
| `puppies/` | the two procedural puppies (Blender 4.2): for each, 40 training and 20 test clips (832 x 480, 81 frames, H.264), a pixel-exact part mask per frame (`mask_frames/`, `mask.mp4`), `mask_legend.json`, `meta.json` (the character's design parameters and the clip's actions and camera) and `caption.txt`; `manifest/` holds the train / test split |
| `generated/` | clips generated with the LoRAs at the evaluation settings (UniPC, flow_shift 3.0, 30 steps, CFG 5, LoRA scale 1.0): the 20 test captions x seeds, per checkpoint; the checkpoint-selection set; the **base-model prior** (the same captions and seeds with no LoRA) |
| `logs/` | the complete log folder of every Astra conversation: state, usage, preflight, context audit, sandbox information, tool-call record, and every turn's input, reply and event stream |
| `study_data/` | a copy of the code repository's `data/` folder: truth cards, pre-registrations, results, measurements, mappings, transcripts |

`SHA256SUMS` lists every file.

**Captions.** `caption.txt` holds the caption as rendered, with the first pilot's trigger word ("pupa, ...", "pupb,
..."). The released LoRAs were trained with "a zorvik puppy, ..." and "a quelmar puppy, ..."; the training-folder
script makes the replacement.

**Identifying values** in the logs are replaced by placeholders (`<LAB>`, `<outputs>`, `<session-id>` and so on).
Codex's own session records are not included.

## License
CC BY 4.0 for the clips, masks, captions and write-ups. The generated clips were made with
Wan2.1-T2V-1.3B (Apache-2.0). **The transcripts and logs contain GPT-6 Astra outputs: check the provider's terms
before publishing them.**
