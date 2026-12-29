"""Contact sheets for picking viewframes by eye: every keyframe scored for sharpness (Laplacian variance) and turn
rate, grouped by distance along the walk, the sharpest steady ones of each stretch tiled with their numbers.

    python viewframe_sheets.py SIM_BUILD OUTDIR [--stretch 30] [--per-stretch 3] [--max-turn 25]

Writes OUTDIR/keyframe_scores.json (k, ts, file, sharpness, turn_deg_s, along_m) and OUTDIR/sheet_NN.jpg.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from labels import put_label


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sim_build", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--stretch", type=float, default=30.0, help="meters of walk per group")
    parser.add_argument("--per-stretch", type=int, default=3)
    parser.add_argument("--max-turn", type=float, default=25.0, help="deg/s; faster is mid-turn")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    keyframes = json.loads((args.sim_build / "keyframes.json").read_text())["keyframes"]
    traj = np.load(args.sim_build / "traj.npz")
    ts_all, poses = traj["ts"], traj["T_map_cam"]
    along_all = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1))])

    scores_path = args.out / "keyframe_scores.json"
    scores = json.loads(scores_path.read_text()) if scores_path.exists() else []
    if len(scores) != len(keyframes):
        scores = []
        for k, keyframe in enumerate(keyframes):
            gray = cv2.imread(str(args.sim_build / keyframe["file"]), cv2.IMREAD_GRAYSCALE)
            gray = cv2.resize(gray, (640, 400), interpolation=cv2.INTER_AREA)
            sharpness = float(cv2.Laplacian(gray, cv2.CV_32F).var())
            i = int(np.searchsorted(ts_all, keyframe["ts"]))
            a, b = max(i - 3, 0), min(i + 3, len(ts_all) - 1)
            relative = poses[a, :3, :3].T @ poses[b, :3, :3]
            angle = np.degrees(np.arccos(np.clip((np.trace(relative) - 1) / 2, -1, 1)))
            turn = float(angle / max(ts_all[b] - ts_all[a], 1e-3))
            scores.append({"k": k, "ts": keyframe["ts"], "file": keyframe["file"], "sharpness": round(sharpness, 1),
                           "turn_deg_s": round(turn, 1), "along_m": round(float(along_all[min(i, len(ts_all) - 1)]), 1)})
        scores_path.write_text(json.dumps(scores))

    picks = []
    total = scores[-1]["along_m"]
    for start in np.arange(0, total, args.stretch):
        group = [s for s in scores if start <= s["along_m"] < start + args.stretch and s["turn_deg_s"] < args.max_turn]
        group.sort(key=lambda s: -s["sharpness"])
        picks += group[: args.per_stretch]

    tile_w, tile_h, cols, rows = 400, 250, 4, 5
    for sheet in range(0, len(picks), cols * rows):
        canvas = np.zeros((rows * tile_h, cols * tile_w, 3), np.uint8)
        for j, s in enumerate(picks[sheet: sheet + cols * rows]):
            image = cv2.resize(cv2.imread(str(args.sim_build / s["file"])), (tile_w, tile_h), interpolation=cv2.INTER_AREA)
            image = cv2.convertScaleAbs(image, alpha=1.8, beta=10)  # night frames: brighten to see them
            label = f"k{s['k']} {s['along_m']:.0f}m sh{s['sharpness']:.0f} t{s['turn_deg_s']:.0f}"
            image = put_label(image, label, (5, 6), size=18, color=(255, 255, 0))
            r, c = divmod(j, cols)
            canvas[r * tile_h:(r + 1) * tile_h, c * tile_w:(c + 1) * tile_w] = image
        cv2.imwrite(str(args.out / f"sheet_{sheet // (cols * rows):02d}.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 80])
    print(f"{len(picks)} candidates on {(len(picks) + cols * rows - 1) // (cols * rows)} sheets in {args.out}")


if __name__ == "__main__":
    main()
