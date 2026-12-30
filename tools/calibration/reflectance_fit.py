"""Experimental reflectance refinement of a fisheye depth fit on live scans."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from calibration.edges import project_visible
from calibration.fit import project, transformed
from calibration.recording import read_recording
from calibration.reflectance import dependence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('calibration', type=Path)
    parser.add_argument('--start', type=float, required=True)
    parser.add_argument('--seconds', type=float, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    c = json.loads(args.calibration.read_text())
    if c['distortion_model'] != 'equidistant':
        raise ValueError('Requires equidistant fisheye geometry')
    pairs, *_ = read_recording(c['recording'], c['camera'], c['lidar'], frames=40,
        start=args.start, seconds=args.seconds, motion_compensate=True, with_intensity=True)
    data = []
    rng = np.random.default_rng(42)
    for pair in pairs:
        _, valid = project_visible(pair['points'], pair['image'].shape, c)
        ids = np.flatnonzero(valid & np.isfinite(pair['intensity']))
        if len(ids) < 100:
            continue
        ids = rng.choice(ids, min(512, len(ids)), replace=False)
        intensity = pair['intensity'][ids]
        if np.ptp(intensity) == 0:
            continue
        xyz = transformed(pair['points'][ids], np.array(c['T_camera_lidar']))
        gray = cv2.cvtColor(pair['image'], cv2.COLOR_BGR2GRAY)
        data.append((xyz, intensity, cv2.GaussianBlur(gray,(5,5),1)))
    if len(data) < 6:
        raise ValueError('Insufficient nonconstant reflectance observations')
    initial = np.array(c['K']).reshape(3,3)
    distortion = np.array(c['D'])
    def matrix(delta):
        k = initial.copy()
        k[0,0] += delta[0]
        k[1,1] += delta[1]
        k[:2,2] += delta[2:]
        return k
    def score(delta):
        scores = []
        for xyz, intensity, gray in data:
            uv = project(xyz, matrix(delta), distortion, 'equidistant')
            if np.any(uv < 0) or np.any(uv >= [gray.shape[1]-1,gray.shape[0]-1]):
                return -np.inf
            brightness = map_coordinates(gray, uv.T[::-1], order=1, output=float)
            scores.append(dependence(intensity, brightness))
        return np.mean(scores)
    delta = np.zeros(4)
    before = best = score(delta)
    for step in (8,4,2,1):
        for _ in range(4):
            proposals = [delta + sign*axis*step for axis in np.eye(4) for sign in (-1,1)]
            proposals = [p for p in proposals if np.max(abs(p)) <= 16]
            values = [score(p) for p in proposals]
            index = np.argmax(values)
            if values[index] <= best:
                break
            delta, best = proposals[index], values[index]
    c.update(K=matrix(delta).ravel().tolist(), accepted=False, status='experimental',
             reflectance_fit=dict(parent=str(args.calibration), training_window=[args.start,args.start+args.seconds],
                                  frames=len(data), before=before, after=best, delta_pixels=delta.tolist()))
    with args.out.open('x') as file:
        json.dump(c,file,indent=2)


if __name__ == '__main__':
    main()
