#!/usr/bin/env bash
# Machine B, 2026-11-19 night (the PI's approval). Runs entirely on B (no Mac, no home internet); everything ends in the
# bucket before B's deletion (2026-11-20 07:27 UTC). Start with: nohup bash pipeline/base_prior_b.sh 2>&1 | tee -a /tmp/ltx_current.log &
#  1. content route (astra/content/PREREG.md part A): word vectors + base subset -> bucket astra_content/   (GPU, minutes)
#  2. base-model prior clips: test captions, NO LoRA, same seeds (0-3) and settings as the review clips (30 steps, CFG 5,
#     832x480, 81 frames), pupA captions ("a zorvik puppy, ...") then pupB ("a quelmar puppy, ..."); each clip is
#     uploaded as soon as it exists (pilot2b/base_pupA|base_pupB/generated/base_000000/)          (GPU, ~5.5 h)
#  3. all detectors (pupA spot/badge/side + visibility, pupB detector, eye colour) over ALL generated sets incl. base,
#     in one environment, results -> bucket pilot2b/base_prior/                                     (CPU)
set -uo pipefail
B=gs://<bucket>; REPO=<repo>/puppy-dataset; PY=~/venv_train/bin/python; MODEL=~/models/Wan2.1-T2V-1.3B-Diffusers
step() { echo; echo "=== $* ($(date -u +%FT%TZ))"; }
cd "$REPO" || exit 1
step "0. code at $(git log --oneline -1)"

step "1. content route: word vectors + base subset"
if gcloud storage ls $B/astra_content/words.npz $B/astra_content/base.safetensors > /dev/null 2>&1; then
  echo "content data already in the bucket (computed once; not recomputed)"
elif $PY astra/content/encode_words_b.py --model "$MODEL" --out ~/content_out; then
  gcloud storage cp ~/content_out/words.npz ~/content_out/base.safetensors $B/astra_content/ && echo "CONTENT DATA UPLOADED"
else echo "CONTENT ENCODING FAILED (generation continues)"; fi

step "2a. base clips, pupA captions"
$PY analysis/generate_pilot.py --puppy pupA --no-lora --work ~/pilot2b/base_pupA --prefix pilot2b --name base_pupA \
    --cfg 5.0 --scale 1.0 --trigger 'a zorvik puppy' --old-trigger pupa --seeds 0 1 2 3 || echo "GENERATION pupA FAILED"
step "2b. base clips, pupB captions"
$PY analysis/generate_pilot.py --puppy pupB --no-lora --work ~/pilot2b/base_pupB --prefix pilot2b --name base_pupB \
    --cfg 5.0 --scale 1.0 --trigger 'a quelmar puppy' --old-trigger pupb --seeds 0 1 2 3 || echo "GENERATION pupB FAILED"
for p in base_pupA base_pupB; do gcloud storage rsync -r ~/pilot2b/$p/generated $B/pilot2b/$p/generated; done
echo "clips: pupA $(ls ~/pilot2b/base_pupA/generated/base_000000/seed*/*.mp4 2>/dev/null | wc -l), pupB $(ls ~/pilot2b/base_pupB/generated/base_000000/seed*/*.mp4 2>/dev/null | wc -l) (expected 80 each)"

step "3a. detector environment (versions recorded)"
[ -x ~/venv_detect/bin/python ] || python3 -m venv ~/venv_detect
~/venv_detect/bin/pip install -q numpy==2.2.6 scipy==1.15.3 scikit-learn==1.7.2 pandas==2.3.3 pillow==11.3.0
D=~/venv_detect/bin/python; $D -c "import numpy, scipy, sklearn, pandas, PIL; print('numpy', numpy.__version__, 'scipy', scipy.__version__, 'sklearn', sklearn.__version__, 'pandas', pandas.__version__, 'pillow', PIL.__version__)"
step "3b. data in the Mac's layout (<outputs>): real clips + masks, every generated set"
R=<outputs>; mkdir -p $R/pilot2 $R/pilot2b
gcloud storage rsync -r -x '.*/(frames|mask_frames)/.*' $B/dataset $R/dataset
for d in pilot2/pupA_cn/generated pilot2/pupB_cn/generated pilot2b/pupA_cn/generated pilot2b/pupA_cn_5k/generated \
         pilot2b/pupA_r4_cn/generated pilot2b/pupA_r1_cn/generated pilot2b/pupB_cn_5k/generated; do
  gcloud storage rsync -r -x '.*\.(png|jpg|html)$' $B/$d $R/$d
done
for p in base_pupA base_pupB; do ln -sfn ~/pilot2b/$p $R/pilot2b/$p; done
step "3c. detectors"
O=~/base_prior_out; mkdir -p $O; cd "$REPO/analysis"
$D detail_measure.py run --out $O/measures_pupA_with_base.csv
$D visibility_measure.py frames --out $O/frames_pupA_with_base.csv && $D visibility_measure.py report --frames $O/frames_pupA_with_base.csv --out-md $O/visibility_report_pupA_with_base.md
$D detail_measure_pupB.py frames --out $O/frames_pupB_with_base.csv && $D detail_measure_pupB.py report --frames $O/frames_pupB_with_base.csv --out-md $O/report_pupB_with_base.md --out-csv $O/measures_pupB_with_base.csv
$D eye_colour_measure.py run --out $O/eye_colour_clips_with_base.csv --out-md $O/eye_colour_report_with_base.md
cp /tmp/ltx_current.log $O/b_log.txt
gcloud storage cp -r $O/* $B/pilot2b/base_prior/ && echo "BASE PRIOR RESULTS UPLOADED"
step "DONE"
