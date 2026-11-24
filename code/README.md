# Code

Copies of the project's scripts. **Identifying values are redacted:** placeholders such as `<user>`, `<org>`,
`<project>`, `<bucket>`, `<LAB>`, `<outputs>`, `<repo>`, `<home-path>`, `<vm-name>` and `<internal-dataset-N>` stand
where the original held a user name, an organisation or cloud-project name, a bucket, a local path, a machine name, or
an internal name. **To run them, edit one file:** copy `../config.example.env` to `../config.env`, set your values, and
run `python3 ../setup_workspace.py`. It builds `~/wsp/puppy-dataset` in the research repository's layout, which the
scripts expect, with every placeholder filled in, and checks that no placeholder is left and that every file path named
in the code exists ([../REPRODUCE.md](../REPRODUCE.md)). The 10,000-word list is not included: run
`experiments/content/make_wordlist.py` first (it writes `wordlist_10k.txt` and checks its pre-registered sha256);
`encode_words_b.py` and `harness/session_audit.py` read that file.

License: MIT (see `../LICENSE`). The puppy generator is in `../puppy_generator/` under GPL-3.0-or-later. The identifying-word lists
in `preflight.py`, `session_audit.py` and `leak_test.sh` are partly redacted the same way; `config.env` fills them with
your own identifying words.

| Folder | What |
|---|---|
| `harness/` | `tests/`: runner tests with scripted replies (no model call). `converse.py`: multi-turn runner (Codex exec / resume, one Python block per turn, caps, output scan, close-out). `preflight.py`: run-folder, Codex-home and neutral-HOME checks. `session_audit.py`: audit of Codex's session record. `leak_test.sh`, `leak_test_questions.md`: the context leak test. `score.py`: tool-free event audit. `report.py`: per-turn tokens. `lora_io.py`: numpy-only safetensors reader and writer |
| `sandbox/` | `run_block.py`: bubblewrap runner on the sandbox machine. `install_sandbox.sh`, `lockdown_cpu.sh`, `verify_isolation.sh`, `fw_rules.py`, `create_sandbox_vm.sh`: build, lock down, verify. `put_weights.sh`, `cache_files.sh`: verified weight transfer. `deploy_sandbox.sh`, `sandbox_call.sh`, `dry_run.sh`, `strip_metadata.py`, `make_dummy_lora.py` |
| `experiments/exp0/` | reproduction of the shape experiment: prompt rebuild, sampler, fresh training, weight comparison, run script |
| `experiments/exp1/` | noise LoRA, LoRA statistics, pair similarities, the learned-or-not baseline |
| `experiments/exp2_7/` | Experiments 2-7: prompts (v1, v2, v3 for the Exp 7 variant), pair baseline, mechanical scoring, depth-claim check, the A clock, round preparation and run scripts |
| `experiments/content/` | word route: word list, encoding, both word baselines, prompts, run scripts |
| `experiments/damage_and_scaled/` | Part 2: damaged and rescaled test adapters (`make_variants.py`), the damage baseline, prompts, run scripts |
| `experiments/trigger_word/` | Part 2: decoy words, the word table with invented words (CPU, float32), baseline, the frozen post-hoc subspace method, dry-run scripts |
| `experiments/public_lora/` | Part 2: conversion and anonymisation of the public LoRA, prompt, post-hoc subspace score |
| `experiments/forensics/` | Part 2: five unnamed adapters, the two-number baseline |
| `experiments/merge/` | Part 2: SVD re-factored single and merged adapters |
| `experiments/layer_map/` | Part 2: layer-map prompt and per-block word baseline (the GPU test is defined in the pre-registration) |
| `experiments/analysis/` | `what_computed.py`: what each valid run computed and relied on, against the pre-registered baseline (output: `data/measurements/what_computed.json`) |
| `detectors/` | colour detectors for spot, badge, side and iris; the visibility model; the VAE split by puppy; the generation script |
| `analysis/` | the checks and selections around training: `check_lr_continuity.py` (the learning rate after a resume), `ckpt_grid.py` and `inference_sweep.py` (checkpoint selection), `prior_check.py` (the base model without LoRA), `overfit_grid.py`, `gate_metrics.py`, `gate_grid.py` (the one-clip overfit test and the 50 % check), `review_pilot.py` (review videos), `angle_test.py`, `angle_grid.py` (camera-angle test) |
| `training/` | our LoRA training wrapper (`train_pilot.sh`), the training-folder maker and its check (`make_training_folder.py`, `verify_train_data.py`), and the two finetrainers patches (finetrainers itself is not included) |
| `pipeline/` | the queues that ran training and generation, kept as the record of what ran: `overnight.py` (machine A: pupA and pupB rank 16), `overnight_b.py` (machine B: the 5,000-step continuations, rank 4 and rank 1, checkpoint selection), `a100_chain.sh` (the first pilot, now `failed_runs/first_pilot_bugs`), `a100_chain_v2.sh` (the second chain, with the 25 % gate and the new trigger words; replaced by `overnight.py`), `base_prior_b.sh` (base-model prior clips and the GPU word vectors), and their start, watchdog and cron scripts. They are tied to those machines' deletion deadlines and the bucket's progress markers; to re-run, use the commands in `../REPRODUCE.md` section 2 |
| `setup/` | machine setup scripts, pinned dependency lists (`a100.lock.txt` for training, `l4.lock.txt` for rendering and generation; `mac_words.lock.txt` and `mac_figures.lock.txt` for two of the Mac environments, the third is `../requirements-mac.txt`), the Blender version, dataset rendering |
| `figures/` | `make_figures.py` builds the result figures from `data/`; `make_part2_figure.py` builds Figure 10. `make_explainer_figures.py --triangle <246a5b58.npz>` builds the two explainer figures; the network file is downloaded from the original authors' logs, not included |
| `site/` | `build_site.py` builds `index.html` (GitHub Pages) from `README.md`; `--embed --out F` writes a self-contained copy with the figures inside |
