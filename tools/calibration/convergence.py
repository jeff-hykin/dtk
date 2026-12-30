"""Compare cumulative office-patrol motion fits from chronological track windows."""
import argparse
import json
from pathlib import Path

import numpy as np

from calibration.motion_fit import fit_tracks
from calibration.stability import compare


def run(paths, camera, width, height, out):
    out.mkdir(parents=True, exist_ok=False)
    tracks = []
    previous = {}
    stages = []
    last_time = -np.inf
    for stage, path in enumerate(paths, 1):
        window = json.loads(path.read_text())
        if not window or min(t['timestamps'][0] for t in window) <= last_time:
            raise ValueError("Supply nonempty disjoint windows in chronological order")
        last_time = max(t['timestamps'][1] for t in window)
        offset = max((t['next_frame'] for t in tracks), default=-1) + 1
        for track in window:
            # Bound the influence of individual texture-rich frame pairs.
            n = len(track['first'])
            ids = np.linspace(0, n-1, min(n, 96), dtype=int)
            for key in ('first', 'second'):
                track[key] = np.asarray(track[key])[ids]
            for key in ('frame', 'next_frame'):
                track[key] += offset
            track['relative'] = np.asarray(track['relative'])
            tracks.append(track)
        estimates = {}
        drift = {}
        for seed in (140, 172):
            f = width / np.deg2rad(seed)
            K = np.array([[f, 0, (width-1)/2], [0, f, (height-1)/2], [0, 0, 1]])
            K, D, report = fit_tracks(tracks, K, np.zeros(4), (height, width))
            dest = out / f'stage_{stage}_seed_{seed}.json'
            dest.write_text(json.dumps(dict(camera=camera, width=width, height=height,
                K=K.tolist(), D=D.tolist(), distortion_model='equidistant', **report), indent=2))
            estimates[seed] = dest
            if seed in previous:
                drift[seed] = compare([previous[seed], dest])
        stages.append(dict(window=str(path), cumulative_pairs=len(tracks), drift=drift,
                           seed_agreement=compare(list(estimates.values()))))
        previous = estimates
        (out/'trajectory.json').write_text(json.dumps(stages, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('camera')
    parser.add_argument('windows', type=Path, nargs='+')
    parser.add_argument('--width', required=True, type=int)
    parser.add_argument('--height', required=True, type=int)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    run(args.windows, args.camera, args.width, args.height, args.out)
