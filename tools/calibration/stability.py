"""Compare calibrations on common rays; depth scores alone cannot establish stability."""
import argparse
import json
from pathlib import Path
import numpy as np
from calibration.fit import project, rays


def supported_drift(error, valid, peripheral):
    """Exclude clamped inverse rays from physical drift while retaining the full-grid gate."""
    def percentile(mask):
        return float(np.percentile(error[mask], 95)) if mask.any() else None

    return dict(valid_rays=int(valid.sum()), grid_rays=len(valid),
                p95_pixels=percentile(valid),
                center_p95_pixels=percentile(valid & ~peripheral),
                peripheral_p95_pixels=percentile(valid & peripheral),
                peripheral_support_fraction=float(valid[peripheral].mean()))


def directional_drift(source, target, uv, peripheral, threshold_px):
    """Sample the source pixel grid and check round trips through the target lens."""
    width, height = source['width'], source['height']
    k = np.asarray(source['K']).reshape(3, 3)
    unit, invertible = rays(uv, k, np.asarray(source['D']), source['distortion_model'], return_valid=True)
    lens = np.asarray(target['K']).reshape(3, 3), np.asarray(target['D']), target['distortion_model']

    def measure(xyz):
        pixels = project(xyz, *lens)
        back, valid = rays(pixels, *lens, return_valid=True)
        direction = xyz / np.maximum(np.linalg.norm(xyz, axis=1, keepdims=True), 1e-12)
        valid &= invertible & (np.linalg.norm(back - direction, axis=1) < 1e-5)
        inverse_fraction = float(valid.mean())
        valid &= ((pixels >= 0) & (pixels < [width, height])).all(axis=1)
        error = np.linalg.norm(pixels - uv, axis=1)
        drift = supported_drift(error, valid, peripheral)
        p95 = float(np.percentile(error, 95))
        return dict(supported_drift=drift, p95_pixels=p95, median_pixels=float(np.median(error)),
                    peripheral_p95_pixels=float(np.percentile(error[peripheral], 95)),
                    inverse_support_fraction=inverse_fraction, common_support_fraction=float(valid.mean()),
                    consistent=bool(valid.mean() >= .95 and p95 <= threshold_px
                                    and drift['p95_pixels'] <= threshold_px))

    result = measure(unit)
    if 'T_camera_lidar' in source and 'T_camera_lidar' in target:
        delta = np.asarray(target['T_camera_lidar']) @ np.linalg.inv(np.asarray(source['T_camera_lidar']))
        result['rig_projection'] = [
            dict(range_m=r, **measure(r * unit @ delta[:3, :3].T + delta[:3, 3]))
            for r in (1., 3., 10.)]
        result['consistent'] &= all(item['consistent'] for item in result['rig_projection'])
    return result


def worst_direction(a, b):
    """Conservative componentwise summary. Individual measurements remain available."""
    summary = {key: max(a[key], b[key]) for key in ('median_pixels', 'p95_pixels', 'peripheral_p95_pixels')}
    for key in ('common_support_fraction', 'inverse_support_fraction'):
        summary[key] = min(a[key], b[key])
    drift = {}
    for key, first in a['supported_drift'].items():
        second = b['supported_drift'][key]
        if key.endswith('_pixels'):
            drift[key] = max((v for v in (first, second) if v is not None), default=None)
        else:
            drift[key] = min(first, second)
    summary.update(supported_drift=drift, consistent=a['consistent'] and b['consistent'])
    if 'rig_projection' in a:
        summary['rig_projection'] = [
            dict(range_m=x['range_m'], **worst_direction(x, y))
            for x, y in zip(a['rig_projection'], b['rig_projection'], strict=True)]
    return summary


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
            if a.get('point_frame') and b.get('point_frame') and a['point_frame'] != b['point_frame']:
                raise ValueError('Mounting comparison requires the same point-cloud frame')
            w, h = a['width'], a['height']
            y, x = np.mgrid[0.05*h:0.95*h:31j, 0.05*w:0.95*w:51j]
            uv = np.column_stack([x.ravel(), y.ravel()])
            peripheral = np.max(np.abs(2*uv/[w, h] - 1), axis=1) > .65
            forward = directional_drift(a, b, uv, peripheral, threshold_px)
            reverse = directional_drift(b, a, uv, peripheral, threshold_px)
            results.append(dict(first=str(paths[i]), second=str(paths[j]),
                                forward=forward, reverse=reverse, **worst_direction(forward, reverse)))
    return dict(status='consistent' if all(r['consistent'] for r in results) else 'unstable',
                threshold_pixels=threshold_px, comparisons=results,
                note='Both directions must pass on the full grid and supported rays. Summary values use '
                     'the larger errors and lower support. Repeatability alone cannot establish accuracy.')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('calibrations',nargs='+')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threshold-px',type=float,default=5)
    a=p.parse_args()
    result=compare(a.calibrations,a.threshold_px)
    a.out.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
