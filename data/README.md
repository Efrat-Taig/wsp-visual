# Data

| Path | What |
|---|---|
| `truth_cards.md` | The answer key. What each LoRA measurably learned, from design facts, exact weight measurements and validated detectors. Low-reliability values are marked; removed impressions are listed |
| `preregistrations/` | Every pre-registration with its dated amendments, as committed before the runs: Part 1 (Exp 0; Exp 1; Exps 2-7, including the Exp 7 prompt variant; content) and Part 2 (damage and scaled; trigger word; public LoRA; forensics; merge; layer map, with the locked GPU test) |
| `results/` | Results write-ups per experiment and task, the Part 1 summary table, the noise-LoRA design, the content-route plan, the level-2 plan |
| `measurements/` | Detector reports and per-clip measurements (pupA, pupB, eye colour), including the base-model prior (`*_with_base_2026-11-20.*`); per-layer LoRA statistics; mechanical scores of rounds 2-4; every Part 2 baseline output (`damage_baseline.json`, `trigger_baseline.json`, `trigger_posthoc_subspace.json`, `public_baseline.json`, `public_posthoc_subspace.json`, `forensics_baseline.json`, `merge_baseline_stats.json`, `layermap_baseline.json`) the invented words of the trigger task; and `what_computed.json`, what each valid run computed and relied on (`code/experiments/analysis/what_computed.py`) |
| `mappings/` | Which anonymous file (`lora`, `x`, `y`, `a`-`e`) was which adapter in each run, kept private until the runs were scored |
| `public_lora/` | A snapshot of the public LoRA's model card: the answer key of that task |
| `huggingface/` | The model and dataset cards of the two Hugging Face repositories ([efratT/wsp-visual-loras](https://huggingface.co/efratT/wsp-visual-loras), [efratT/wsp-visual-data](https://huggingface.co/datasets/efratT/wsp-visual-data); private until publication) |
| `transcripts/` | **Check the model provider's terms before publishing (PRE-PUBLISH.md).** Every Astra conversation (81), valid or not: the prompt, every reply, every sandbox output. [INDEX.md](transcripts/INDEX.md) lists them. Full machine logs are in the dataset release (`ARTIFACTS.md`) |
| `clips/` | Six H.264 clips with captions: two rendered test clips per puppy, and one clip per puppy generated with its 3,000-step LoRA (seed 0) |

Dates and times in these files are in UTC unless marked "local". Names of people are replaced by role ("the PI").
