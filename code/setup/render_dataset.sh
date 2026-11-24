#!/usr/bin/env bash
# Full-quality dataset: 40 train + 20 held-out test clips per puppy (see dataset.py), then dataset checks.
# Both puppies render in parallel (the GPU is not saturated by one). Resumable: finished clips are skipped.
#   ./render_dataset.sh              full quality -> out_dataset/
#   ./render_dataset.sh --preview    small, for testing -> out_preview/
set -e
cd "$(dirname "$0")"
[ -x tools/blender-bin ] || ./setup_blender.sh
BLENDER=${BLENDER:-./tools/blender-bin}
[ -d deps/PIL ] || BLENDER=$BLENDER ./setup_deps.sh
python3 dataset.py
OUT=out_dataset; [[ " $* " == *" --preview "* ]] && OUT=out_preview
for c in pupA pupB; do
  $BLENDER -b -P render.py -- --spec dataset_manifest/dataset_spec.json --chars characters/$c.json --no-aux --skip-existing --out $OUT "$@" 2>&1 | sed -u "s/^/[$c] /" &
done
wait
$BLENDER -b -P check_dataset.py -- --out $OUT
