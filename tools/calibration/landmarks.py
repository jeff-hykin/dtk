"""Refine a depth-fit candidate against measured LiDAR-to-image landmarks."""
import json

import numpy as np
from scipy.optimize import least_squares

from calibration.fit import Geometry, project, transformed


def refine(path, camera, point_frame, shape, K, D, T, fit_mount):
    data = json.loads(path.read_text())
    h, w = shape
    if (data['camera'], data['point_frame'], data['width'], data['height']) != (camera, point_frame, w, h):
        raise ValueError("Landmark camera, point frame, and native resolution must match the recording")
    xyz = np.asarray(data['xyz_m'], float)
    pixels = np.asarray(data['uv_px'], float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or pixels.shape != (len(xyz), 2) or len(xyz) < 12:
        raise ValueError("Supply at least 12 paired XYZ and native pixel measurements")
    if not np.isfinite(xyz).all() or not np.isfinite(pixels).all() or np.any((pixels < 0) | (pixels >= [w,h])):
        raise ValueError("Invalid landmark measurements")
    geometry = Geometry(K, D, T, shape, fit_mount)

    def errors(params):
        k, d, transform = geometry.unpack(params)
        return (project(transformed(xyz, transform), k, d, 'equidistant') - pixels).ravel()

    result = least_squares(errors, geometry.start, bounds=(geometry.lower, geometry.upper),
                           loss='soft_l1', f_scale=2., x_scale='jac')
    if not result.success or np.linalg.matrix_rank(result.jac) < geometry.count:
        raise ValueError("Landmark refinement failed to constrain the requested parameters")
    return (*geometry.unpack(result.x), dict(points=len(xyz), file=str(path),
            training_median_px=float(np.median(np.linalg.norm(result.fun.reshape(-1,2), axis=1)))))
