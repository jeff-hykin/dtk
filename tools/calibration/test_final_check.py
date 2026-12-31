"""Synthetic protocol regressions. No measured device accuracy is implied."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from calibration import final_check as fc
from calibration.fit import rays


def fixture(tmp_path):
    train = tmp_path/'train.mcap'
    train.write_bytes(b'development')
    test = tmp_path/'reserved.mcap'
    test.write_bytes(b'reserved')
    plan = tmp_path/'plan.json'
    scene = dict(id='unseen', start=0, seconds=10, frames=6,
                 recording=test.name, measurements='points.json')
    fc.save(plan, dict(independent_scenes=True, independent_measurements=True, scenes=[scene]))
    args = SimpleNamespace(recording=train, out=tmp_path, final_plan=plan, clock='sensor', max_dt=.04,
                           articulated_reference=None, livox_deskew=False, scan_arrival_latency=None,
                           optical_frame=None, info_topic=None)
    report = dict(status='unvalidated', runs=[], edge_validation={})
    meta = dict(camera='cam', point_frame='laser', width=640, height=480)
    k = np.array([[300., 0, 320], [0, 300., 240], [0, 0, 1.]])
    geom = dict(K=k.tolist(), D=[0.]*4, T_camera_lidar=np.eye(4).tolist(), distortion_model='equidistant')
    for angle in (140, 172):
        folder = tmp_path/str(angle)
        iteration = folder/'iteration_1'
        iteration.mkdir(parents=True)
        path = folder/'calibration.json'
        report['runs'].append(dict(fov=angle, exit_code=0, result=str(path)))
        report['edge_validation'][str(path)] = dict(frames=6, passing_frames=6)
        for n in (8, 16, 24):
            fc.save(iteration/f'prefix_{n}.json', dict(meta, **geom, frames=n))
        base = k.copy()
        base[0, 0] = base[1, 1] = 640 / np.deg2rad(angle)
        fc.save(path, dict(meta, **geom, initial_geometry=dict(geom, K=base.tolist()), lidar='scan',
                motion_warning=None, camera_frame='optical', map_body_frame=None,
                status='candidate', accepted=False, sampled_timestamps=list(range(24)),
                comparison_window=dict(status='improved', absolute_check_passed=True,
                                       sampled_timestamps=list(range(24, 30))),
                held_out=dict(before=dict(median_relative_inverse_range_error=.2),
                              after=dict(median_relative_inverse_range_error=.1)),
                iterations=[dict(warnings=[], evidence_sha256="a"*64, cumulative_training_frames=[6, 12, 18])]))
    pixels = np.array([[x, y] for y in (100, 200, 300) for x in (50, 80, 230, 270, 310, 350, 560, 590)])
    xyz = 3*rays(pixels, k, np.zeros(4), 'equidistant')
    fc.save(tmp_path/'points.json', dict(meta, xyz_m=xyz.tolist(), uv_px=pixels.tolist(),
                                        timestamps=[30]*len(pixels)))
    pairs = [dict(image=np.zeros((480, 640, 3), np.uint8), camera_frame='optical',
                  lidar_frame='laser', ts=i) for i in range(30, 36)]
    return args, report, pairs


def test_rejected_run_never_opens_plan_or_final_files(tmp_path):
    args, report, _ = fixture(tmp_path)
    args.final_plan.unlink()
    report['status'] = 'rejected'
    with pytest.raises(ValueError, match="development"):
        fc.finalize(args, report, None)
    assert not (tmp_path/'final').exists()


def test_freeze_rechecks_prefix_parameters(tmp_path):
    args, report, _ = fixture(tmp_path)
    file = tmp_path/'140/iteration_1/prefix_16.json'
    c = json.loads(file.read_text())
    c['K'][0][0] += 30
    file.write_text(json.dumps(c))
    with pytest.raises(ValueError, match="cumulative"):
        fc.finalize(args, report, None)
    assert not (tmp_path/'final').exists()


@pytest.mark.parametrize('failure', ['copy', 'overlap', 'unknown_timestamp', 'resolution', 'survey'])
def test_scene_reuse_or_mismatch_is_rejected(tmp_path, monkeypatch, failure):
    args, report, pairs = fixture(tmp_path)
    if failure == 'copy':
        (tmp_path/'reserved.mcap').write_bytes(args.recording.read_bytes())
    if failure == 'overlap':
        pairs[-1]['ts'] = 24.25
    if failure == 'unknown_timestamp':
        pairs[0]['ts'] = 40
    if failure == 'resolution':
        pairs[0]['image'] = pairs[0]['image'][::2]
    if failure == 'survey':
        plan = json.loads(args.final_plan.read_text())
        plan['scenes'][0]['survey'] = True
        args.final_plan.write_text(json.dumps(plan))
        (tmp_path/'points.json').write_text(json.dumps(dict(camera="cam", width=640, height=480, point_frame="laser", captures=[dict(timestamp=88)])))
    monkeypatch.setattr(fc, 'read_recording', lambda *a, **kw: (pairs, {}, None, 'cam', 'scan'))
    with pytest.raises(ValueError, match='duplicates|overlaps|exposure|resolution|timestamp'):
        fc.finalize(args, report, None)
    assert not (tmp_path/'final/calibration.json').exists()


@pytest.mark.parametrize('failure', ['landmarks', 'paired', 'standalone', 'none'])
def test_every_seed_must_pass_frozen_checks(tmp_path, monkeypatch, failure):
    args, report, pairs = fixture(tmp_path)
    root = tmp_path/'final'
    def read(*a, **kw):
        assert (root/'protocol.json').is_file()
        return pairs, {}, None, 'cam', 'scan'
    monkeypatch.setattr(fc, 'read_recording', read)
    monkeypatch.setattr(fc, 'boundary_points', lambda pair: np.empty((0, 3)))
    if failure == 'landmarks':
        source = tmp_path/'points.json'
        m = json.loads(source.read_text())
        m['uv_px'] = (np.array(m['uv_px']) + [15, 0]).tolist()
        source.write_text(json.dumps(m))
    monkeypatch.setattr(fc, 'compare_baseline', lambda pairs, baseline, candidate:
        dict(status='improved', absolute_check_passed=failure != 'paired' or baseline['K'][0][0] > 240))
    monkeypatch.setattr(fc, 'score', lambda *args: (dict(median_px=1, occupied_cells=10,
                  peripheral_points=30, better_than_all_controls=failure != 'standalone'), None))
    def render(pairs, k, d, t, model, folder, label):
        (folder/f'{label}_003.jpg').touch()
    ok, checksum = fc.finalize(args, report, render)
    assert ok == (failure == 'none')
    assert checksum == fc.digest(root/'protocol.json')
    assert (root/'calibration.json').exists() == ok
    assert (root/'scene_0/after_view_4.png').is_file()
    assert len(json.loads((root/'evaluation.json').read_text())['scenes'][0]['checks']) == 2


@pytest.mark.parametrize("same_evidence,same_lines", [(True, True), (False, True), (True, False)])
def test_automatic_protocol_keeps_reserved_inputs_out_of_child_fits(tmp_path, monkeypatch, same_evidence, same_lines):
    """Exercise CLI plumbing and actual edge/landmark scoring on synthetic data."""
    import cv2
    import shutil
    import data_calibrate as cli
    from calibration import edges
    args, _, pairs = fixture(tmp_path)
    out = tmp_path/'automatic'
    if not same_evidence:
        path = tmp_path / "172/calibration.json"
        candidate = json.loads(path.read_text())
        candidate["iterations"][0]["evidence_sha256"] = "b"*64
        path.write_text(json.dumps(candidate))
    pixels = np.array([(x, y) for x in [66, 135, 215, 320, 415, 500, 574]
                      for y in [60, 140, 240, 340, 420]], float)
    k = np.array([[300., 0, 320], [0, 300., 240], [0, 0, 1.]])
    samples = np.concatenate([pixels + [0, dy] for dy in (0, 2, 4)])
    pts = 3*rays(samples, k, np.zeros(4), 'equidistant')
    for pair in pairs:
        pair['points'] = pts
        for x, y in pixels.astype(int):
            cv2.rectangle(pair['image'], (x, y), (x+8, y+8), (255, 255, 255), -1)

    def run(command, **kwargs):
        child = cli.parser().parse_args(command[2:])
        assert child.final_plan is None and child.fixed_line_sampling
        shutil.copytree(tmp_path/str(int(child.fov)), child.out)
        path = child.out / "calibration.json"
        result = json.loads(path.read_text())
        hashes = ["1"*64, "2"*64, "3"*64]
        if child.fov == 172 and not same_lines:
            hashes[1] = "4"*64
        result["iterations"][0]["line_selections"] = hashes
        path.write_text(json.dumps(result))
        return SimpleNamespace(returncode=0)

    def development(command):
        dest = tmp_path/'automatic'/'validation'
        dest.mkdir()
        rows = [dict(calibration=path, median_px=1, occupied_cells=10, peripheral_points=30,
                     better_than_all_controls=True) for path in command[2:4] for _ in range(6)]
        fc.save(dest/'report.json', dict(results=rows))

    monkeypatch.setattr(cli.subprocess, 'run', run)
    monkeypatch.setattr(edges, 'main', development)
    monkeypatch.setattr(fc, 'read_recording', lambda *a, **kw: (pairs, {}, None, 'cam', 'scan'))
    monkeypatch.setattr(fc, 'boundary_points', lambda pair: pair['points'])
    monkeypatch.setattr(edges, 'boundary_points', lambda pair: pair['points'])
    code = cli.main([str(args.recording), 'cam', '--auto', '--line-boundaries',
                     '--fixed-line-sampling', '--final-plan', str(args.final_plan),
                     '--out', str(out)])
    report = json.loads((out/'multistart.json').read_text())
    assert report["identical_depth_evidence"] is same_evidence
    assert report["identical_line_selections"] is same_lines
    if not same_evidence or not same_lines:
        assert code == 2 and not report["accepted"]
        assert not (out / "final").exists()
        return
    assert code == 0 and report['accepted'], report.get('final_error')
    assert json.loads((out/'final/calibration.json').read_text())['accepted']
    for name in ('before_003.jpg', 'after_003.jpg', 'before_view_0.png', 'after_view_4.png'):
        assert (out/'final/scene_0'/name).stat().st_size > 0


def test_different_seed_evidence_prevents_opening_final_scene(tmp_path):
    _, report, _ = fixture(tmp_path)
    path = tmp_path / "172/calibration.json"
    c = json.loads(path.read_text())
    c["iterations"][0]["evidence_sha256"] = "b" * 64
    path.write_text(json.dumps(c))
    with pytest.raises(ValueError, match="identical synchronized"):
        fc.eligible(report)


def test_evidence_digest_detects_changed_pixels_depth_and_points():
    from data_calibrate import evidence_digest
    from calibration.fit import NativeObservation
    pair = dict(ts=1., dt=.01, image=np.zeros((20, 10, 3), np.uint8), points=np.eye(3))
    obs = NativeObservation(np.eye(3), np.zeros((20, 10)), 0)
    def fingerprint():
        return evidence_digest([pair], [obs])
    original = fingerprint()
    for array in (pair["image"], pair["points"], obs.points, obs.depth):
        array.flat[0] += 1
        assert original != fingerprint()
        array.flat[0] -= 1
        assert original == fingerprint()
