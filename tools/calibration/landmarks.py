"""Refine a depth-fit candidate against measured LiDAR-to-image landmarks."""
import json

import numpy as np
from scipy.optimize import least_squares

from calibration.fit import Geometry, RefinementGeometry, project, transformed


def refine(path, camera, point_frame, shape, K, D, T, fit_mount, model="equidistant", training_timestamps=None,
           *, common_domain=False):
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
    if training_timestamps is not None and 'timestamps' in data:
        ts = np.asarray(data['timestamps'],float)
        if ts.shape != (len(xyz),):
            raise ValueError("Landmark timestamp count differs from measurement count")
        if not np.isfinite(ts).all():
            raise ValueError("Nonfinite landmark timestamp")
        keep = np.isin(ts, list(training_timestamps))
        xyz, pixels = xyz[keep], pixels[keep]
    # Filter the prefix first so later observations cannot suppress earlier matches.
    _, indices = np.unique(np.column_stack((xyz, pixels)), axis=0, return_index=True)
    indices.sort()
    duplicates = len(xyz) - len(indices)
    xyz, pixels = xyz[indices], pixels[indices]
    evidence = dict(points=len(xyz), duplicate_measurements_removed=duplicates, file=str(path))
    if len(np.unique(np.floor(pixels), axis=0)) < 12:
        return K, D, T, dict(evidence, status="insufficient_evidence")
    solver = RefinementGeometry if len(D) == 4 and np.all(D[2:] == 0) else Geometry
    geometry = solver(K, D, T, shape, fit_mount, common_domain=common_domain)

    def errors(params):
        k, d, transform = geometry.unpack(params)
        return (project(transformed(xyz, transform), k, d, model) - pixels).ravel()

    result = least_squares(errors, geometry.start, bounds=(geometry.lower, geometry.upper),
                           loss='soft_l1', f_scale=2., x_scale='jac')
    if not result.success or np.linalg.matrix_rank(result.jac) < geometry.count:
        raise ValueError("Landmark refinement failed to constrain the requested parameters")
    return (*geometry.unpack(result.x), dict(evidence, common_domain=common_domain,
            active_bounds=np.flatnonzero(result.active_mask).tolist(),
            training_median_px=float(np.median(np.linalg.norm(result.fun.reshape(-1,2), axis=1)))))


def board_corners(layout, measured):
    """Recover a rigid board pose from independently surveyed, labeled anchors."""
    anchors = layout["anchors_m"]
    if set(anchors) != set(measured) or len(anchors) < 4:
        raise ValueError("Measure every labeled anchor (at least four) in the point frame")
    local = np.asarray([anchors[k] for k in anchors], float)
    target = np.asarray([measured[k] for k in anchors], float)
    if (local.shape != (len(anchors), 3) or target.shape != local.shape
            or not np.isfinite(local).all() or not np.isfinite(target).all()):
        raise ValueError("Anchor coordinates must be finite XYZ triples in metres")
    centered = local - local.mean(0)
    u, singular, vt = np.linalg.svd(centered.T @ (target - target.mean(0)))
    if singular[1] <= max(1e-10, .001*singular[0]) or len(np.unique(local, axis=0)) != len(local):
        raise ValueError("Board anchors must span two independent directions")
    rotation = u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt
    offset = target.mean(0) - local.mean(0) @ rotation
    residual = np.linalg.norm(local @ rotation + offset - target, axis=1)
    if residual.max() > .003:
        raise ValueError("Board anchors disagree with the rigid layout by more than 3 mm")
    corners = {}
    for marker, positions in layout['corners_m'].items():
        xyz = np.asarray(positions, float)
        if xyz.shape != (4, 3) or not np.isfinite(xyz).all():
            raise ValueError("Specify four finite board-local XYZ corners for each tag")
        corners[marker] = (xyz @ rotation + offset).tolist()
    return corners, float(residual.max())


def bind_survey(survey, pairs, *, training):
    """Select once per stationary interval without consulting a camera model."""
    if not survey.get("placements") or 'captures' in survey:
        raise ValueError("Specify nonempty placements separately from explicit captures")
    available = [pair for i, pair in enumerate(pairs) if not training or i % 4 != 3]
    captures = []
    previous_end = 0.
    for placement in survey['placements']:
        if not all(isinstance(placement.get(k), (int, float)) for k in ('start', 'seconds')):
            raise ValueError("Fill each placement start and duration with measured recording seconds")
        start, seconds = placement['start'], placement['seconds']
        if (not np.isfinite([start, seconds]).all() or start < previous_end or seconds <= 0):
            raise ValueError("Use ordered, nonoverlapping stationary intervals in recording seconds")
        previous_end = start + seconds
        pair = next((p for p in available if start <= p["recording_seconds"] < previous_end), None)
        if pair is None:
            raise ValueError(f"No eligible sampled exposure in placement starting at {start:g}s")
        row = dict(timestamp=pair['ts'], recording_seconds=pair['recording_seconds'])
        if 'layout' in survey:
            if 'corners_m' in placement:
                raise ValueError("Supply either a board layout with anchors or direct corner measurements")
            row['corners_m'], row['max_anchor_error_m'] = board_corners(survey['layout'], placement['anchors_m'])
        else:
            row['corners_m'] = placement['corners_m']
        captures.append(row)
    if len({row['timestamp'] for row in captures}) != len(captures):
        raise ValueError("Repeated sensor timestamp across surveyed placements")
    return dict(survey, captures=captures)


def extract_recorded_survey(path, output, pairs, camera, *, training):
    """Bind target measurements to the decoded images for training or reserved evaluation."""
    import cv2
    survey = json.loads(path.read_text())
    h, w = pairs[0]['image'].shape[:2]
    if (survey['camera'], survey['point_frame'], survey['width'], survey['height']) != (
            camera, pairs[0]['lidar_frame'], w, h):
        raise ValueError("Survey must match recording camera, point frame and resolution")
    if 'placements' in survey:
        survey = bind_survey(survey, pairs, training=training)
    images = {p['ts']: p['image'] for i, p in enumerate(pairs) if not training or i % 4 != 3}
    folder = output.parent / "survey_exposures"
    folder.mkdir()
    for i, capture in enumerate(survey['captures']):
        ts = capture['timestamp']
        if ts not in images:
            raise ValueError("Survey timestamp is absent from eligible sampled exposures")
        capture['image'] = f'exposure_{i}.png'
        if not cv2.imwrite(str(folder/capture['image']), images[ts]):
            raise ValueError("Failed to export survey exposure")
    bound = folder/'survey.json'
    with bound.open('x') as stream:
        json.dump(survey, stream, indent=2)
    extract_survey(bound, output)


def extract_survey(path, output):
    """Join surveyed marker corners to decoded native-resolution capture images."""
    import cv2
    from pathlib import Path

    survey = json.loads(path.read_text())
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(dictionary, params)
    rows, diagnostics, timestamps = [], [], []
    timed = any("timestamp" in c for c in survey["captures"])
    for capture in survey['captures']:
        if timed:
            ts = capture.get("timestamp")
            if not isinstance(ts, (int, float)) or not np.isfinite(ts):
                raise ValueError("Each survey image requires a finite exposure timestamp")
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
            if timed:
                timestamps.extend([ts] * 4)
            matched.append(marker)
        diagnostics.append(dict(image=str(image_path), detected=observed, matched=matched))
    if len(rows) < 12:
        raise ValueError(f"Only {len(rows)} surveyed corner observations matched; need at least 12")
    result = {k:survey[k] for k in ('camera','point_frame','width','height')}
    result.update(xyz_m=[xyz for xyz,_ in rows], uv_px=[uv for _,uv in rows], captures=diagnostics)
    if timed:
        result["timestamps"] = timestamps
    with output.open('x') as file:
        json.dump(result, file, indent=2)



def export_training_pairs(pairs, camera, output):
    """Export the same non-held-out raw images and synchronized clouds used for fitting."""
    import cv2
    h, w = pairs[0]["image"].shape[:2]
    frame = pairs[0]["lidar_frame"]
    output.mkdir(parents=True, exist_ok=False)
    captures = []
    for index, pair in enumerate(pairs):
        if index % 4 == 3:
            continue
        if pair["image"].shape[:2] != (h, w) or pair["lidar_frame"] != frame:
            raise ValueError("Training pairs must share a point frame and native image size")
        image = f"frame_{index:04d}.png"
        cloud = f"points_{index:04d}.npy"
        if not cv2.imwrite(str(output / image), pair["image"]):
            raise OSError(f"Could not write {image}")
        np.save(output / cloud, pair["points"], allow_pickle=False)
        captures.append(dict(image=image, cloud=cloud, timestamp=float(pair["ts"]), corners_m={}))
    record = dict(camera=camera, point_frame=frame, width=w, height=h, captures=captures)
    (output / "survey.json").write_text(json.dumps(record, indent=2) + "\n")
