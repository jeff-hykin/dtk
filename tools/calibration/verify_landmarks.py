"""Score frozen calibration parameters on separately measured 3D-to-pixel matches."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from calibration.fit import project, rays, transformed


def evaluate(calibration, measurements):
    for key in ('camera', 'point_frame', 'width', 'height'):
        if calibration[key] != measurements[key]:
            raise ValueError(f"Evaluation {key} differs from calibration")
    xyz = np.asarray(measurements['xyz_m'], float)
    uv = np.asarray(measurements['uv_px'], float)
    size = np.array([calibration['width'], calibration['height']])
    if xyz.ndim != 2 or xyz.shape[1] != 3 or uv.shape != (len(xyz), 2) or not len(xyz):
        raise ValueError("Expected paired nonempty XYZ and UV arrays")
    if not np.isfinite(xyz).all() or not np.isfinite(uv).all() or np.any((uv < 0) | (uv >= size)):
        raise ValueError("Invalid measurement coordinates")
    overlap = None
    if 'timestamps' in measurements:
        ts = np.asarray(measurements['timestamps'], float)
        if ts.shape != (len(xyz),) or not np.isfinite(ts).all():
            raise ValueError("Expected one finite timestamp per measurement")
        used = list(calibration.get('sampled_timestamps', []))
        window = calibration.get('comparison_window', {})
        used.extend(window.get('sampled_timestamps', []))
        used.extend(row['timestamp'] for row in window.get('frames', []))
        overlap = int(np.isin(ts, used).sum())
    _, indices = np.unique(np.column_stack((xyz, uv)), axis=0, return_index=True)
    duplicates = len(xyz) - len(indices)
    xyz, uv = xyz[indices], uv[indices]
    error, valid = projection_errors(calibration, xyz, uv)
    peripheral = np.max(abs(2*uv/size-1), axis=1) > .65
    masks = dict(center=~peripheral, periphery=peripheral)
    regions = {name: region_statistics(mask, error, valid, uv) for name, mask in masks.items()}
    passed = all(r['distinct_pixels'] >= 12 and r['valid'] == r['points'] and r['p90_px'] <= 5
                 for r in regions.values())
    report = dict(regions=regions, measured_geometry_passed=passed and not overlap, accepted=False,
                  duplicate_measurements_removed=duplicates, overlapping_observations=overlap,
                  threshold_p90_px=5, minimum_points_per_region=12)
    if 'initial_geometry' in calibration:
        before, before_valid = projection_errors(calibration['initial_geometry'], xyz, uv)
        common = valid & before_valid
        report['paired'] = {
            name: dict(total=int(mask.sum()), shared=int((mask & common).sum()),
                       baseline=region_statistics(mask & common, before, common, uv),
                       fitted=region_statistics(mask & common, error, common, uv),
                       improved=int((mask & common & (error < before)).sum()))
            for name, mask in masks.items()}
    return report


def region_statistics(mask, error, valid, uv):
    values = error[mask & valid]
    return dict(points=int(mask.sum()), valid=len(values),
                distinct_pixels=len(np.unique(np.floor(uv[mask]), axis=0)),
                failed_points=int(mask.sum() - (values <= 5).sum()),
                median_px=float(np.median(values)) if len(values) else None,
                p90_px=float(np.percentile(values, 90)) if len(values) else None)


def projection_errors(calibration, xyz, uv):
    k = np.asarray(calibration['K']).reshape(3, 3)
    d = np.asarray(calibration['D'])
    model = calibration['distortion_model']
    camera_xyz = transformed(xyz, np.asarray(calibration['T_camera_lidar']))
    prediction = project(camera_xyz, k, d, model)
    unit, valid = rays(prediction, k, d, model, return_valid=True)
    direction = camera_xyz / np.maximum(np.linalg.norm(camera_xyz, axis=1, keepdims=True), 1e-12)
    valid &= np.linalg.norm(unit-direction, axis=1) < 1e-5
    error = np.linalg.norm(prediction-uv, axis=1)
    return error, valid


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('calibration', type=Path)
    parser.add_argument('measurements', type=Path, help='Independent measurement JSON or tag survey with --survey')
    parser.add_argument('--survey', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    raw = args.calibration.read_bytes()
    measured = args.measurements.read_bytes()
    if args.survey:
        from tempfile import TemporaryDirectory
        from calibration.landmarks import extract_survey
        with TemporaryDirectory() as folder:
            matches = Path(folder) / 'matches.json'
            extract_survey(args.measurements, matches)
            measurements = json.loads(matches.read_text())
    else:
        measurements = json.loads(measured)
    report = evaluate(json.loads(raw), measurements)
    report.update(calibration_sha256=hashlib.sha256(raw).hexdigest(),
                  measurements_sha256=hashlib.sha256(measured).hexdigest())
    with args.out.open('x') as file:
        json.dump(report, file, indent=2)
    return 0 if report['measured_geometry_passed'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
