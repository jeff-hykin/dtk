"""One-shot evaluation of automatic calibrations on reserved recordings."""
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from calibration.edges import (MIN_CELLS, MIN_PERIPHERAL, MIN_SCORED, boundary_points,
                               compare_baseline, failure_counts, passes_boundary_check, score)
from calibration.fit import tile_image, tile_rotations
from calibration.recording import read_recording
from calibration.stability import compare
from calibration.verify_landmarks import evaluate


def digest(path):
    result = sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b''):
            result.update(chunk)
    return result.hexdigest()


def save(path, obj):
    payload = json.dumps(obj, indent=2, allow_nan=False) + '\n'
    with path.open('x') as stream:
        stream.write(payload)


def eligible(report):
    """Only called with the in-memory report from the current automatic run."""
    runs = report['runs']
    if (report['status'] != 'unvalidated' or len({r['fov'] for r in runs}) < 2
            or any(r['exit_code'] != 0 for r in runs)):
        raise ValueError("Every FOV start must pass development checks before final evaluation")
    paths = [Path(r['result']) for r in runs]
    if compare(paths)['status'] != 'consistent':
        raise ValueError("FOV starts disagree")
    candidates = []
    for path in paths:
        c = json.loads(path.read_text())
        validation = report['edge_validation'][str(path)]
        if (c['status'] != 'candidate' or c['map_body_frame'] or c['motion_warning']
                or c['comparison_window']['status'] != 'improved'
                or not c['comparison_window']['absolute_check_passed']
                or validation['frames'] < MIN_SCORED
                or validation['passing_frames'] <= validation['frames']/2):
            raise ValueError("Insufficient independent development evidence")
        counts = c['iterations'][0]['cumulative_training_frames']
        prefixes = sorted((path.parent/'iteration_1').glob('prefix_*.json'),
                          key=lambda p: json.loads(p.read_text())['frames'])
        if (len(prefixes) != 3 or len(counts) != 3 or not 0 < counts[0] < counts[1] < counts[2]
                or any(compare(pair)['status'] != 'consistent'
                       for pair in (prefixes[:2], prefixes[1:]))):
            raise ValueError("Both cumulative fitting increments must pass")
        full = json.loads(prefixes[-1].read_text())
        if any(not np.array_equal(np.ravel(c[key]), np.ravel(full[key]))
               for key in ('K', 'D', 'T_camera_lidar')):
            raise ValueError("Final parameters differ from the last cumulative fit")
        candidates.append(c)
    return candidates


def check_plan(path):
    plan = json.loads(path.read_text())
    if not isinstance(plan, dict) or plan.get('independent_scenes') is not True or plan.get('independent_measurements') is not True:
        raise ValueError("Confirm independent scenes and independently measured XYZ/pixel matches")
    scenes = plan['scenes']
    if not isinstance(scenes, list) or not scenes:
        raise ValueError("Reserve at least one independent final scene")
    identifiers = set()
    for scene in scenes:
        if not isinstance(scene, dict) or type(scene.get('survey', False)) is not bool:
            raise ValueError("Invalid scene or survey flag")
        name = scene['id']
        if not isinstance(name, str) or not name.strip() or name in identifiers:
            raise ValueError("Each scene needs a distinct nonempty id")
        identifiers.add(name)
        if (not np.isfinite([scene['start'], scene['seconds']]).all()
                or scene['start'] < 0 or scene['seconds'] <= 0
                or not isinstance(scene['frames'], int) or scene['frames'] < MIN_SCORED):
            raise ValueError("Invalid final sampling window")
        for key in ('recording', 'measurements'):
            scene[key] = str(path.parent.absolute() / scene[key])
    return plan


def scene_data(scene, candidate, options, windows, training_digest, folder):
    path = Path(scene['recording'])
    recording_digest = digest(path)
    if recording_digest == training_digest:
        raise ValueError("Final recording duplicates the development recording")
    pairs, _, _, camera, lidar = read_recording(
        path, candidate['camera'], candidate['lidar'], start=scene['start'],
        seconds=scene['seconds'], frames=scene['frames'], **options)
    if camera != candidate['camera'] or lidar != candidate['lidar'] or any(
            p['image'].shape[:2] != (candidate['height'], candidate['width'])
            or p['lidar_frame'] != candidate['point_frame']
            or p['camera_frame'] != candidate['camera_frame'] for p in pairs):
        raise ValueError("Final recording sensor frames or resolution differ")
    stamps = {p['ts'] for p in pairs}
    if len(stamps) != len(pairs) or len(stamps) < MIN_SCORED or not np.isfinite(list(stamps)).all():
        raise ValueError("Insufficient distinct final exposures")
    first, last = min(stamps), max(stamps)
    if any(first <= end and last >= start for start, end in windows):
        raise ValueError("Final exposure interval overlaps a previously used window")
    windows.add((first, last))
    source = Path(scene['measurements'])
    if scene.get('survey'):
        from calibration.landmarks import extract_survey
        # Detect corners in decoded reserved exposures, never in a substitute image.
        survey = json.loads(source.read_text())
        images = {p['ts']: p['image'] for p in pairs}
        for i, capture in enumerate(survey['captures']):
            ts = capture['timestamp']
            if ts not in images:
                raise ValueError("Survey timestamp is absent from the final recording sample")
            capture['image'] = f'exposure_{i}.png'
            if not cv2.imwrite(str(folder/capture['image']), images[ts]):
                raise ValueError("Failed to export reserved exposure")
        save(folder/'survey.json', survey)
        output = folder/'matches.json'
        extract_survey(folder/'survey.json', output)
    else:
        output = source
    measurements = json.loads(output.read_text())
    if not measurements.get('timestamps') or not set(measurements['timestamps']).issubset(stamps):
        raise ValueError("Each final landmark must identify a sampled exposure in its reserved scene")
    return pairs, measurements, dict(recording_sha256=recording_digest,
                                     measurements_sha256=digest(source), matches_sha256=digest(output))


def check_candidate(candidate, pairs, measurements):
    geometry = evaluate(candidate, measurements)
    paired = compare_baseline(pairs, candidate['initial_geometry'], candidate)
    rows = []
    for pair in pairs:
        row, _ = score(boundary_points(pair), pair['image'], candidate)
        rows.append(dict(timestamp=pair['ts'], **row))
    passing = sum(passes_boundary_check(row) for row in rows)
    shared = all(r['shared'] >= 12 for r in geometry['paired'].values())
    passed = (shared and geometry['measured_geometry_passed'] and geometry['overlapping_observations'] == 0
              and paired['status'] == 'improved' and paired['absolute_check_passed']
              and passing > len(rows)/2 and len(rows) >= MIN_SCORED)
    return dict(passed=passed, landmarks=geometry, paired_edges=paired, edges=rows,
                passing_frames=passing, failed_frames=len(rows)-passing,
                failure_counts=failure_counts(rows, len(pairs)))


def examples(folder, pairs, candidate, render):
    for label, model in [('before', candidate['initial_geometry']), ('after', candidate)]:
        k = np.asarray(model['K']).reshape(3, 3)
        d = np.asarray(model['D'])
        render(pairs, k, d, np.asarray(model['T_camera_lidar']), model['distortion_model'], folder, label)
        if not (folder/f'{label}_003.jpg').is_file():
            raise ValueError("Could not write final overlay")
        for i, rotation in enumerate(tile_rotations()):
            image, valid, _ = tile_image(pairs[3]['image'], k, d, model['distortion_model'], rotation)
            image[~valid] = 0
            if not cv2.imwrite(str(folder/f'{label}_view_{i}.png'), image):
                raise ValueError("Could not write final rectified view")


def finalize(args, report, render):
    """No reserved input is read until development passes and the protocol is written."""
    candidates = eligible(report)
    plan = check_plan(args.final_plan)
    options = dict(clock=args.clock, tolerance=args.max_dt, motion_compensate=not args.articulated_reference,
                   articulated_reference=args.articulated_reference, deskew=args.livox_deskew,
                   scan_latency=args.scan_arrival_latency, optical_frame=args.optical_frame,
                   info_topic=args.info_topic)
    root = args.out/'final'
    root.mkdir()
    lock = root/'protocol.json'
    training_digest = digest(args.recording)
    code = Path(__file__).parent
    sources = [*sorted(code.glob('*.py')), code.parent/'data_calibrate.py']
    protocol = dict(plan=plan, reader=options, training_sha256=training_digest,
                    candidates=candidates, selected_index=0, require_every_candidate_and_scene=True,
                    source_sha256={p.name: digest(p) for p in sources},
                    thresholds=dict(drift_p95_px=5, support=.95, landmark_p90_px=5,
                                    distinct_pixels_per_region=12, peripheral_radius=.65,
                                    median_px=5, minimum_peripheral=MIN_PERIPHERAL, minimum_cells=MIN_CELLS,
                                    minimum_scored=MIN_SCORED, strict_majority=True,
                                    control_offsets_px=[[30,0],[-30,0],[0,30],[0,-30]],
                                    require_paired_improvement=True))
    save(lock, protocol)
    frozen_hash = digest(lock)
    windows = set()
    for c in candidates:
        for times in (c['sampled_timestamps'], c['comparison_window']['sampled_timestamps']):
            if not times or not np.isfinite(times).all():
                raise ValueError("Missing development timestamps")
            windows.add((min(times), max(times)))
    results = []
    for i, scene in enumerate(plan['scenes']):
        folder = root/f'scene_{i}'
        folder.mkdir()
        pairs, matches, evidence = scene_data(scene, candidates[0], options, windows, training_digest, folder)
        checks = [check_candidate(c, pairs, matches) for c in candidates]
        examples(folder, pairs, candidates[0], render)
        results.append(dict(scene_id=scene['id'], checks=checks, **evidence))
        save(folder/'results.json', results[-1])
        del pairs
    if digest(lock) != frozen_hash:
        raise ValueError("Protocol changed during evaluation")
    passed = all(check['passed'] for scene in results for check in scene['checks'])
    save(root/'evaluation.json', dict(protocol_sha256=frozen_hash, scenes=results, accepted=passed))
    if passed:
        save(root/'calibration.json', dict(candidates[0], accepted=True, status='accepted',
             geometric_validation='independent_measurements_and_edges', protocol_sha256=frozen_hash))
    return passed, frozen_hash
