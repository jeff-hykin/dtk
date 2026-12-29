#!/usr/bin/env bash
# Stage A, data prep: everything in SIM_BUILD from the recording (about 12 min for a 19 min walk). TMP holds
# intermediates (~0.4 GB).   SIM_BUILD=... RECORDING=walk.mcap run_all.sh [TMP]
# RECORDING is a loop-closed lite_record .mcap with its .pc2.lcm (the final global map) beside it.
set -e
: "${SIM_BUILD:?set SIM_BUILD}" "${RECORDING:?set RECORDING}"
TMP=${1:-/tmp/sim_build_tmp}; mkdir -p "$TMP"; D=$(dirname "$0"); PY=~/repos/dimos_wt/sim2_recorded_env/.venv/bin/python
$PY $D/read_map.py $TMP
$PY $D/extract_pass1.py $TMP
$PY $D/build_traj.py $TMP
mkdir -p "$SIM_BUILD/keyframes"
$PY $D/pass2_frames.py $TMP
$PY $D/render_checks.py $TMP 280 1240
$PY $D/ground.py $TMP
