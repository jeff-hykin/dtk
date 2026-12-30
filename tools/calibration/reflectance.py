"""Check whether image brightness and LiDAR intensity distinguish nearby projections."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.stats import rankdata
from calibration.edges import project_visible
from calibration.recording import read_recording


def dependence(x, y):
    # Quantile bins handle different intensity scales in the two sensors.
    bins = [np.minimum(7, (8*(rankdata(v)-1)/len(v)).astype(int)) for v in (x,y)]
    joint = np.bincount(8*bins[0]+bins[1], minlength=64).reshape(8,8)/len(x)
    expected = joint.sum(0)[None,:]*joint.sum(1)[:,None]
    occupied = joint > 0
    return float(np.sum(joint[occupied]*np.log(joint[occupied]/expected[occupied])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('calibration', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--start', type=float, required=True)
    parser.add_argument('--seconds', type=float, required=True)
    args = parser.parse_args()
    c = json.loads(args.calibration.read_text())
    pairs, *_ = read_recording(c['recording'], c['camera'], c['lidar'], frames=40,
        start=args.start, seconds=args.seconds, motion_compensate=True, with_intensity=True)
    offsets = [(0,0),(-5,0),(5,0),(0,-5),(0,5),(-30,0),(30,0),(0,-30),(0,30)]
    rows = []
    for pair in pairs:
        uv, valid = project_visible(pair['points'], pair['image'].shape, c)
        valid &= np.isfinite(pair['intensity'])
        uv, intensity = uv[valid], pair['intensity'][valid]
        if len(uv)<100 or np.ptp(intensity)==0:
            continue
        gray = cv2.cvtColor(pair['image'],cv2.COLOR_BGR2GRAY).astype(float)
        scores = [dependence(intensity,map_coordinates(gray,[uv[:,1]+dy,uv[:,0]+dx],order=1))
                  for dx,dy in offsets]
        rows.append(dict(timestamp=pair['ts'], points=len(uv), scores=scores))
    args.out.write_text(json.dumps(dict(calibration=str(args.calibration), offsets=offsets, frames=rows),indent=2))


if __name__ == '__main__':
    main()
