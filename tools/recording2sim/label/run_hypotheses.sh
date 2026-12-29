#!/usr/bin/env bash
# Build the object hypothesis list for a sim_build folder: detect (2 processes) + facades -> lift -> fuse -> SigLIP label check -> gallery.
# usage: run_hypotheses.sh <sim_build> <python with ultralytics+transformers> [extra detect_frames.py args]
set -euo pipefail
build="$(cd "$1" && pwd)"; py="$2"; shift 2
here="$(cd "$(dirname "$0")" && pwd)"
out="$build/detect"
mkdir -p "$out"
# two detector processes share the GPU better than one (each does every 2nd keyframe); both resume where they stopped
"$py" -u "$here/detect_frames.py" "$build" "$out/detections_even.jsonl" --every 2 --offset 0 "$@" &
"$py" -u "$here/detect_frames.py" "$build" "$out/detections_odd.jsonl" --every 2 --offset 1 "$@" &
"$py" -u "$here/facades.py" "$build" "$out/facades.json"
wait
"$py" -u "$here/lift_detections.py" "$build" "$out"/detections_*.jsonl --out "$out/lift.npz"
"$py" -u "$here/fuse_instances.py" "$build" "$out/lift.npz" "$out/facades.json" "$out"
"$py" -u "$here/verify_labels.py" "$out"
"$py" -u "$here/gallery.py" "$build" "$out"
