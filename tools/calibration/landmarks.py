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


def extract_survey(path, output):
    """Join surveyed marker corners to decoded native-resolution capture images."""
    import cv2
    from pathlib import Path

    survey = json.loads(path.read_text())
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(dictionary, params)
    rows, diagnostics = [], []
    for capture in survey['captures']:
        image_path = path.parent / Path(capture['image'])
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if image is None or image.shape != (survey['height'], survey['width']):
            raise ValueError(f"Missing image or wrong native resolution: {image_path}")
        corners, ids, _ = detector.detectMarkers(image)
        observed = [] if ids is None else ids.ravel().tolist()
        if len(observed) != len(set(observed)):
            raise ValueError(f"Ambiguous repeated marker ID in {image_path}")
        matched = []
        for marker, uv in zip(observed, corners):
            measured = capture['corners_m'].get(str(marker))
            if measured is None:
                continue
            xyz = np.asarray(measured, float)
            if xyz.shape != (4, 3) or not np.isfinite(xyz).all():
                raise ValueError(f"Expected four surveyed XYZ corners for marker {marker}")
            rows.extend(zip(xyz.tolist(), uv.reshape(4, 2).tolist()))
            matched.append(marker)
        diagnostics.append(dict(image=str(image_path), detected=observed, matched=matched))
    if len(rows) < 12:
        raise ValueError(f"Only {len(rows)} surveyed corner observations matched; need at least 12")
    result = {k:survey[k] for k in ('camera','point_frame','width','height')}
    result.update(xyz_m=[xyz for xyz,_ in rows], uv_px=[uv for _,uv in rows], captures=diagnostics)
    with output.open('x') as file:
        json.dump(result, file, indent=2)
