"""Compare calibrations on common rays; depth scores alone cannot establish stability."""
import argparse
import json
from pathlib import Path
import numpy as np
from calibration.fit import project, rays


def compare(paths, threshold_px=5.0):
    calibrations = [json.loads(Path(p).read_text()) for p in paths]
    if len(calibrations) < 2:
        raise ValueError('Need at least two independently initialized calibrations')
    results = []
    for i, a in enumerate(calibrations):
        for j in range(i+1, len(calibrations)):
            b = calibrations[j]
            if (a['width'], a['height'], a['camera']) != (b['width'], b['height'], b['camera']):
                raise ValueError('Calibrations must describe the same camera and resolution')
            w, h = a['width'], a['height']
            y, x = np.mgrid[0.05*h:0.95*h:31j, 0.05*w:0.95*w:51j]
            uv = np.column_stack([x.ravel(), y.ravel()])
            ka, kb = np.array(a['K']).reshape(3,3), np.array(b['K']).reshape(3,3)
            unit, invertible = rays(uv, ka, np.array(a['D']), a['distortion_model'], return_valid=True)
            target = project(unit, kb, np.array(b['D']), b['distortion_model'])
            recovered, other_invertible = rays(target, kb, np.array(b['D']), b['distortion_model'], return_valid=True)
            other_invertible &= np.linalg.norm(recovered-unit,axis=1)<1e-5
            inside = ((target[:,0]>=0)&(target[:,0]<w)&(target[:,1]>=0)&(target[:,1]<h)&invertible&other_invertible)
            error = np.linalg.norm(target-uv, axis=1)
            peripheral = np.maximum(abs(uv[:,0]-w/2)/(w/2),abs(uv[:,1]-h/2)/(h/2))>0.65
            results.append(dict(first=str(paths[i]), second=str(paths[j]),
                median_pixels=float(np.median(error)), p95_pixels=float(np.percentile(error,95)),
                peripheral_p95_pixels=float(np.percentile(error[peripheral],95)),
                common_support_fraction=float(inside.mean()), inverse_support_fraction=float((invertible & other_invertible).mean()),
                consistent=bool(np.percentile(error,95)<=threshold_px and inside.mean()>=0.95)))
    return dict(status='consistent' if all(r['consistent'] for r in results) else 'unstable',
                threshold_pixels=threshold_px, comparisons=results,
                note='Necessary repeatability check, not independent accuracy validation. Mounting excluded.')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('calibrations',nargs='+')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threshold-px',type=float,default=5)
    a=p.parse_args()
    result=compare(a.calibrations,a.threshold_px)
    a.out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
