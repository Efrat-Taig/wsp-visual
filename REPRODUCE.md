# Reproducing this work

Everything here was run in November 2026. The scripts in [code/](code/) are copies of the project's scripts with
identifying values replaced by placeholders (`<LAB>`, `<outputs>`, `<bucket>`, `<user>` and so on; see
[code/README.md](code/README.md)).

**Start here: one file to edit.** On every machine that runs code (your Mac, the GPU machine):

```
cp config.example.env config.env      # then edit config.env: folders, bucket, machine names, your identifying words
python3 setup_workspace.py --venvs    # on the GPU machine without --venvs (setup_a100.sh / setup_l4.sh make its environments)
```

`setup_workspace.py` builds `~/wsp/puppy-dataset` in the research repository's layout (the scripts call each other by
that layout; the mapping is in section 4), replaces every placeholder with your value, creates the lab and outputs
folders, and checks the result: no placeholder left, and every file path named in the code present (it fails
otherwise). `--venvs` makes the three Mac environments in `~/.venvs`. The release itself is never changed; run the
setup again after editing `config.env`. **The commands below run inside `~/wsp/puppy-dataset`**, where the paths are
the workspace's (`analysis/`, `training/`, `astra/exp2_6/` ...). Two inputs are data, not code: copy the dataset
release's `puppies/manifest/` to `~/wsp/puppy-dataset/dataset_manifest/` (or make it with `dataset.py`), and download
the original authors' networks for Experiment 0 (section 4).

## 1. Versions

| Component | Version | Notes |
|---|---|---|
| Base model | Wan2.1-T2V-1.3B-Diffusers, commit `0fad780a534b6463e45facd96134c9f345acfa5b` | [Hugging Face](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers), Apache-2.0 |
| Trainer | finetrainers, commit `684c0db37a97f3900b4dafdb5d21be9e84157c09`, plus our two patches | `code/training/patches/`: T5 attention mask and zeroed padding (the text-conditioning fix); the real learning rate in the progress bar |
| Training stack | Python 3.10, torch 2.7.1, diffusers 0.41.0, transformers 5.20.2, peft 0.19.1, accelerate 1.15.0, datasets 3.3.2, decord 0.6.0 | full lists: `code/setup/a100.lock.txt` (training), `code/setup/l4.lock.txt` (rendering and generation). peft must be 0.19.x: 0.21 saves empty LoRA files under finetrainers' gradient checkpointing |
| Characters | Blender 4.2 LTS | `puppy_generator/`, `code/setup/setup_blender.sh` |
| LLM harness | Codex CLI **0.163.0**, GPT-6 Astra, reasoning effort high, every tool off | the same harness family as the original work; see section 3 |
| Mac side | macOS. Harness and experiments: Python 3.12.11, numpy 2.2.6, torch 2.14.0 (CPU, Experiment 0), in `~/.venvs/wsp-exp0`, the environment every run script calls. Word and tensor work on the CPU: Python 3.13.2, numpy 2.5.5, torch 2.7.1, transformers 5.20.2, safetensors 0.8.0, wordfreq 3.1.1 (`~/.venvs/wsp-enc`). Figures and site: Python 3.12.11, matplotlib 3.10.3, Markdown 3.7 (`~/.venvs/wsp-fig`) | exact lists: `requirements-mac.txt` (harness), `code/setup/mac_words.lock.txt`, `code/setup/mac_figures.lock.txt`; the runner itself needs only numpy |
| Sandbox machine | Ubuntu (kernel 7.0 GCP), bubblewrap 0.9.0, Python 3.12.3, numpy 2.5.5, scipy 1.18.1, scikit-learn 1.9.1, torch 2.14.0 (CPU), pandas 3.1.1 | `code/sandbox/installed_versions.txt` |
| Word list | wordfreq 3.1.1 | regenerated exactly by `code/experiments/content/make_wordlist.py` (it checks the pre-registered sha256) |

## 2. Data and LoRAs

1. **Characters and clips.** Build the two puppies and render 40 training and 20 test clips each (832 x 480, 81
   frames) with `puppy_generator/` (`render_dataset.sh`). Or use the released clips, masks and captions (see
   [ARTIFACTS.md](ARTIFACTS.md), dataset `puppies/`).
2. **Training captions.** The stored captions start with the first pilot's trigger ("pupa, …"). The training folder
   script rewrites them: `training/make_training_folder.py --old-trigger pupa --trigger "a zorvik puppy"` (pupB:
   `--old-trigger pupb --trigger "a quelmar puppy"`), giving "a zorvik puppy, <motion>, <framing>".
3. **Training.** `training/train_pilot.sh` (finetrainers, patched): rank = alpha, attention q/k/v/out in all 30
   blocks, AdamW (betas 0.9/0.99, weight decay 1e-4), lr 1e-4 with 50 warmup steps and one cosine cycle down to 0
   (`cosine_with_restarts`, 1 cycle), uniform noise-level sampling, flow shift 3.0, seed 42, batch 1, full
   81 x 480 x 832 clips, a checkpoint every 100 steps. Or use the released LoRAs. The exact commands of every released
   LoRA follow. The queues that ran them are in `pipeline/` (`overnight.py` on machine A, `overnight_b.py` on machine
   B); they are kept as the record of what ran, but they are tied to those machines' deletion deadlines and to the
   bucket's progress markers, so run the commands below instead. On the GPU machine, after `setup_a100.sh`:

   ```
   S="LR=1e-4 RANK=16 WEIGHT=none SCHED=cosine_with_restarts CKPT_EVERY=100 CKPT_LIMIT=2 WORKROOT=$HOME/pilot2 HF_HOME=$HOME/hf_home HF_HUB_OFFLINE=1"
   # training folders, 40 clips each, from the dataset release's puppies/ folder (or your own render)
   for p in "pupA|a zorvik puppy|pupa" "pupB|a quelmar puppy|pupb"; do IFS="|" read P T O <<< "$p"
     ~/venv_train/bin/python training/make_training_folder.py --data <dataset>/puppies/$P --manifest dataset_manifest/${P}_train.jsonl \
       --out ~/pilot2/$P/train_data --trigger "$T" --old-trigger $O
     ~/venv_train/bin/python training/verify_train_data.py ~/pilot2/$P/train_data dataset_manifest/${P}_train.jsonl "$T" --old-trigger $O --expect 40
   done
   for n in pupA_cn pupA_r4_cn pupA_r1_cn pupA_cn_5k; do mkdir -p ~/pilot2/$n && cp -r ~/pilot2/pupA/train_data ~/pilot2/$n/; done
   for n in pupB_cn pupB_cn_5k; do mkdir -p ~/pilot2/$n && cp -r ~/pilot2/pupB/train_data ~/pilot2/$n/; done
   ```

   - **pupA, rank 16** (`loras/pupA_rank16`, steps 100-3,000), in two segments, as it ran. The run was planned over
     2,000 steps and stopped at step 1,000 for a visual check (does the 50 % LoRA draw our puppy and its badge?). The
     decision was to continue to 3,000, so the second segment resumes at step 1,000 with the cosine re-planned over
     3,000 steps:
     ```
     env $S BUCKET_PREFIX=pilot2 STEPS=2000 ./training/train_pilot.sh pupA_cn   # stop it (Ctrl-C) once train_out/lora_weights/001000/ exists, before step 1,100
     env $S BUCKET_PREFIX=pilot2 STEPS=3000 ./training/train_pilot.sh pupA_cn   # resumes from finetrainers_step_1000
     ~/venv_train/bin/python analysis/check_lr_continuity.py --log ~/pilot2/pupA_cn/train_out/train.log --total 3000 --lr 1e-4 --around 1000 --from-step 1004
     ```
     The check compares the logged learning rate after the resume with the schedule; the run logged 7.6340e-05 at
     step 1,004.
   - **pupA, rank 4 and rank 1** (`loras/pupA_rank4`, `loras/pupA_rank1`): the same two segments with `RANK=4` and
     `RANK=1` in run folders `pupA_r4_cn` and `pupA_r1_cn` (they ran on machine B, `BUCKET_PREFIX=pilot2b`), so their
     learning-rate history is exactly that of pupA rank 16.
   - **pupB, rank 16** (`loras/pupB_rank16`, steps 100-3,000): one segment, planned over 3,000 steps from the start:
     `env $S BUCKET_PREFIX=pilot2 STEPS=3000 ./training/train_pilot.sh pupB_cn`.
   - **The 3,000 -> 5,000 continuation** (`loras/pupA_rank16` and `loras/pupB_rank16`, steps 3,100-5,000; machine B).
     A separate run folder starts from the full training state at step 3,000 (LoRA, optimizer and scheduler state,
     kept by `CKPT_LIMIT=2`) and plans one cosine over 5,000 steps; the 3,000-step run is not changed. pupA:
     ```
     mkdir -p ~/pilot2/pupA_cn_5k/train_out
     cp -r ~/pilot2/pupA_cn/train_out/finetrainers_step_3000 ~/pilot2/pupA_cn/train_out/training.json ~/pilot2/pupA_cn_5k/train_out/
     env $S BUCKET_PREFIX=pilot2b STEPS=5000 ./training/train_pilot.sh pupA_cn_5k   # finds finetrainers_step_3000 and resumes from it
     ~/venv_train/bin/python analysis/check_lr_continuity.py --log ~/pilot2/pupA_cn_5k/train_out/train.log --total 5000 --lr 1e-4 --around 3000 --from-step 3004
     ```
     pupB: the same with `pupB_cn` and `pupB_cn_5k`. The learning rate therefore restarts: it had decayed to about 0
     at the end of the 3,000-step schedule, and it resumes at 3.503e-05, the value of the 5,000-step schedule at step
     3,000 (logged 3.5030e-05 at step 3,004, for both puppies). In the released folders, steps 100-3,000 come from the
     3,000-step run and steps 3,100-5,000 from this continuation.
4. **Generation and measurement.** `analysis/generate_pilot.py` (UniPC, flow_shift 3.0, 30 steps, CFG 5, LoRA scale
   1.0, seeds 0-3, the 20 test captions), for example:
   ```
   ~/venv_train/bin/python analysis/generate_pilot.py --puppy pupA --work ~/pilot2/pupA_cn --prefix pilot2 --name pupA_cn \
     --cfg 5.0 --scale 1.0 --trigger 'a zorvik puppy' --old-trigger pupa --seeds 0 1 2 3 --final 3000 --mid 1500
   ```
   The base-model prior (no LoRA, same captions and seeds) and the GPU word vectors: `pipeline/base_prior_b.sh`. The
   checkpoint selection: `generate_pilot.py --ckpts <step> --manifest-split train|test --only-ids ...` and
   `analysis/ckpt_grid.py`, as in `ckpt_select` of `pipeline/overnight_b.py`. Then `analysis/detail_measure.py`,
   `detail_measure_pupB.py`, `eye_colour_measure.py` and `visibility_measure.py`. Each detector validates itself first
   on the real clips against their masks (`... validate`).

## 3. The isolated harness

The model must see nothing but the prompt and the sandbox's printed output. Our setup, in the order it was built
([data/results/exp0_results.md](data/results/exp0_results.md) has the full story):

1. **An isolated Codex home** (`CODEX_HOME=<LAB>/codex_home`) holding only the configuration, and an **empty neutral
   `HOME`** for every call. Without the neutral home, user-level skills and the home path reached the model's context.
2. **Run folders** outside your home folder, each holding only `task.txt`.
3. **`code/harness/preflight.py`** before every call: the run folder holds only the prompt, the Codex home holds only
   the allowed files, the neutral home is empty, no instruction file (`AGENTS.md`) sits above the run folder, and the
   prompt contains no identifying word.
4. **The leak test** (`code/harness/leak_test.sh`, `leak_test_questions.md`): plant canary words in every place a
   careless setup reads (global instructions, ancestor folders, skills, the account's custom instructions), ask the
   model what it can see, and require that no canary, project word or path comes back.
5. **`code/harness/session_audit.py`** after every run: read Codex's own session record and fail if any input item
   contains an identifying word or a canary.
6. **The runner,** `code/harness/converse.py`: one Python block per turn is run in the sandbox; every output is scanned
   for identifying words **before** it is sent; caps on blocks (20) and on weekly-usage rise per run.

The identifying words of steps 3-6 are the ones you set in `config.env`.

**The sandbox machine** (`code/sandbox/`): `create_sandbox_vm.sh`, `install_sandbox.sh`, `lockdown_cpu.sh` (no
outgoing network, no cloud credentials), `verify_isolation.sh` (must fail to reach the network and the bucket), and
`run_block.py` (each block in bubblewrap, read-only weights, 600 s, 24 GB, 20,000 characters of output). Weights go in
with `put_weights.sh` (checksum-verified). `strip_metadata.py` removes safetensors metadata, and anonymous names hide
which file is which.

## 4. Running each experiment

Each folder in `code/experiments/` holds the prompts, the preparation script (anonymous copies, random file
assignment, a private mapping), the run script and the baseline. Pre-registrations are in
[data/preregistrations/](data/preregistrations/), and they say what was fixed before each run. Experiment 0 needs the
original authors' published networks and logs (`lm_understand-logs`, commit `4d09ba6`; see `exp0/build_prompt.py`).

| Experiment | Folder | Prepare | Run | Baseline / scoring |
|---|---|---|---|---|
| 0: shape reproduction | `exp0/` | `build_prompt.py` (from the original authors' published networks; checked byte for byte), `train_fresh.py` | `run_astra.sh`, `run_sequence.sh` | the original's shape classifier and `sample.py`; `compare_weights.py` |
| 1: noise control | `exp1/` | `make_noise_lora.py` | via `exp2_7/run_round.sh` | `baseline.py` (top-direction share), `lora_stats.py` |
| 2-7: open read, pairs, crossed control | `exp2_7/` | `prepare_round.py --round N` | `run_round.sh` (`ROUND=N`) | `pair_baseline.py`, `score_round.py`, `a_clock.py`, `check_block_claim.py` |
| Word route | `content/` | `make_wordlist.py`, `encode_words_b.py` (GPU), `prepare_content.py` | `run_content.sh` | `baseline_words.py`, `baseline_direction.py` |
| Damage, scaled | `damage_and_scaled/` | `make_variants.py`, `prepare_arith.py` | `run_arith.sh` | `damage_baseline.py`, `../exp2_7/pair_baseline.py` |
| Trigger word | `trigger_word/` | `make_decoys.py`, `build_table_a.py` (CPU, float32, checked against float64), `prepare_trigger.py` | `run_trigger.sh` | `baseline_trigger.py`; post-hoc `posthoc_subspace.py` |
| Public LoRA | `public_lora/` | `convert_public.py`, `prepare_public.py` | `run_public.sh` | `../content/baseline_direction.py`; post-hoc `posthoc_subspace_public.py` |
| Forensics | `forensics/` | `prepare_forensics.py` | `run_forensics.sh` | `baseline_forensics.py` |
| Merge | `merge/` | `make_merge.py`, `prepare_merge.py` | `run_merge.sh` | the top-direction share (see the pre-registration) |
| Layer map | `layer_map/` | `prepare_layermap.py` | `run_layermap.sh` | `baseline_layermap.py`; the GPU test is defined in its pre-registration |
| All runs | `analysis/` | | | `what_computed.py`: what each run computed, against the baseline (`data/measurements/what_computed.json`) |

**Workspace layout.** `setup_workspace.py` places the release's files in the research repository's layout, inside
`~/wsp/puppy-dataset/` (the full table is `LAYOUT` in the script):

```
astra/converse/            <- code/harness/converse.py, report.py, tests/
astra/preflight.py, lora_io.py  <- code/harness/
astra/exp0/                <- code/experiments/exp0/ + code/harness/session_audit.py, score.py, leak_test.*
astra/exp1, exp2_6, content, arith, trigger, public, forensics, merge, layermap, analysis
                           <- code/experiments/exp1, exp2_7, content, damage_and_scaled, trigger_word, public_lora,
                              forensics, merge, layer_map, analysis
astra/sandbox/             <- code/sandbox/
analysis/                  <- code/detectors/ + code/analysis/
training/, pipeline/       <- code/training/, code/pipeline/
requirements/              <- code/setup/*.lock.txt, requirements-mac.txt
(top level)                <- code/setup/ (setup scripts, render_dataset.sh, check_dataset.py) + puppy_generator/
```

`code/figures/` and `code/site/` run in the release folder itself (they read `data/` and `README.md`).

**Checked on the released logs.** In a workspace built by `setup_workspace.py`, `astra/analysis/what_computed.py` and
`astra/exp2_6/score_round.py` (rounds 2-4, with `data/mappings/`), run on the dataset release's `logs/` copied to
`<LAB>/logs`, reproduce `data/measurements/what_computed.json` and `scores_round{2,3,4}.json` exactly.

## 5. Measured costs

| What | Cost |
|---|---|
| One single-adapter conversation (Experiments 1-7) | about 0.3-0.5 % of one week's usage limit (Codex's own record) |
| One word-route conversation | about 1-2 % of one week's limit |
| Part 1 (Experiments 0-7 and the word route) | about 37 % of one week's limit |
| Part 2 (seven tasks, 28 conversations) and the Exp 7 prompt variant (4) | about 16 % of one week's limit together |
| Codex's record vs the usage page | the record read about 2 points lower than the usage page |
| LoRA training (A100 40 GB) | 8.5 s per step at 81 x 480 x 832: about 7 hours for 3,000 steps |
| Generation (A100) | about 2 minutes per 81-frame clip; 80 clips (20 captions x 4 seeds) per checkpoint, about 2.7 hours |
| Word table on a CPU (float32, 10,022 entries) | about 160 seconds |
| GPU test of the layer map (not run) | at most 13 conditions x 40 clips, about 17 GPU hours |

No monthly credits were used; all Astra calls ran inside the weekly limit.
