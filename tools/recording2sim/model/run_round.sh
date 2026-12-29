#!/usr/bin/env bash
# One fidelity round, after the decisions are updated: what the detected models miss (coverage --base-only) modelled by
# shape (residual_models, its whole set rebuilt each round) -> extra walls -> objects (placement + penetration check, which decides where facades open) -> the facades that changed,
# repainted from the photos -> the scene -> the viewframe renders (sim only; the voxel panels don't change) -> coverage.
#
#   run_round.sh SIM_BUILD ROUND_NAME           e.g. run_round.sh ~/datasets/lite_recorder/aic_loop1/sim_build round2
#
# PY is the dimos venv's python (it has mujoco, pxr, trimesh). VOXELS_FROM is the round whose voxel renders are reused
# (render them anew, without --no-voxels, whenever the colored voxels change).
set -euo pipefail
SB="$1"; ROUND="$2"
PY="${PY:-$HOME/repos/dimos_wt/sim2_recorded_env/.venv/bin/python}"
M="$(cd "$(dirname "$0")" && pwd)"
V="$M/../verify"
cd "$SB"

$PY "$M/coverage.py" . --base-only | tail -1
$PY "$M/residual_models.py" .
rm -f model/facades/f1[0-9][0-9].*

extras=$(python3 -c "import json;print(' '.join(f'f{f[\"id\"]:03d}' for f in json.load(open('model/facades_extra.json'))['facades']))" 2>/dev/null || true)
[ -n "$extras" ] && $PY "$M/facade_model.py" . model --only $extras | tail -1
rm -rf model/objects
$PY "$M/build_objects.py" . | tail -3
changed=$(python3 -c "
import json
o=set(json.load(open('model/facades_open.json')))
e={f'f{f[\"id\"]:03d}' for f in json.load(open('model/facades_extra.json'))['facades']} if __import__('os').path.exists('model/facades_extra.json') else set()
prev=set(json.load(open('model/facades_open_prev.json'))) if __import__('os').path.exists('model/facades_open_prev.json') else set()
print(' '.join(sorted(o|e|prev)))")
echo "facades to rebuild: $changed"
$PY "$M/facade_model.py" . model --only $changed | tail -1
$PY -u "$M/facade_photo.py" . model --only $(echo $changed | tr ' ' '\n' | sed 's/^f0*//; s/^$/0/') | tail -3
cp model/facades_open.json model/facades_open_prev.json
$PY "$M/assemble_scene.py" . scene/dimpi5_loop_models
$PY "$V/render_viewframes.py" scene/dimpi5_loop_models/scene.usda "verify/$ROUND" --no-voxels | tail -2
for d in "verify/${VOXELS_FROM:-round0}"/vf*/; do n=$(basename "$d"); [ -f "$d/voxels.png" ] && cp "$d/voxels.png" "verify/$ROUND/$n/"; done
$PY "$M/coverage.py" . | tail -3
