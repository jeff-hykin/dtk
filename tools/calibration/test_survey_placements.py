import json

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from calibration.landmarks import bind_survey, board_corners, extract_recorded_survey


def layout():
    return dict(anchors_m=dict(a=[0,0,0], b=[.7,0,0], c=[.7,.35,0], d=[.05,.35,0]),
                corners_m={str(i): [[.2*i+x,y,0] for x,y in
                                    ((.05,.04),(.21,.04),(.21,.20),(.05,.20))]
                           for i in range(3)})


def test_board_pose_uses_labeled_metres_without_scaling():
    board = layout()
    rotation = Rotation.from_rotvec([1., -.3, .4]).as_matrix()
    def move(xyz):
        return np.asarray(xyz) @ rotation.T + [.5, .2, 3]
    measured = {k: move(v) for k, v in reversed(list(board['anchors_m'].items()))}
    result, residual = board_corners(board, measured)
    assert residual < 1e-12
    for k, xyz in board['corners_m'].items():
        np.testing.assert_allclose(result[k], move(xyz))
    with pytest.raises(ValueError, match="3 mm"):
        board_corners(board, {k: v * 1.05 for k, v in measured.items()})
    with pytest.raises(ValueError, match="span"):
        board_corners(board, {k: [0, 0, 1] for k in measured})
    with pytest.raises(ValueError, match="finite"):
        board_corners(board, dict(measured, a=[None]*3))


def test_stationary_intervals_respect_holdout_and_timestamp():
    pairs = [dict(ts=100.+i, recording_seconds=i) for i in range(8)]
    survey = dict(placements=[dict(start=3, seconds=2, corners_m={})])
    assert bind_survey(survey, pairs, training=True)['captures'][0]['timestamp'] == 104.
    assert bind_survey(survey, pairs, training=False)['captures'][0]['timestamp'] == 103.
    survey['placements'][0]['seconds'] = 1
    with pytest.raises(ValueError, match='eligible'):
        bind_survey(survey, pairs, training=True)
    survey['placements'] *= 2
    with pytest.raises(ValueError, match='overlapping'):
        bind_survey(survey, pairs, training=False)


def test_recording_survey_detects_markers_in_selected_frame(tmp_path):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    image = np.full((240, 540), 255, np.uint8)
    for i in range(3):
        x = 20 + i*170
        image[40:140, x:x+100] = cv2.aruco.generateImageMarker(dictionary, i, 100)
    pairs = [dict(ts=123.+i, recording_seconds=i, lidar_frame='body',
                  image=cv2.cvtColor(image if i == 4 else image*0, cv2.COLOR_GRAY2BGR)) for i in range(6)]
    board = layout()
    survey = dict(camera='cam', width=540, height=240, point_frame='body', layout=board,
                  placements=[dict(start=3., seconds=2., anchors_m=board['anchors_m'])])
    source = tmp_path/'source.json'
    source.write_text(json.dumps(survey))
    out = tmp_path/'matches.json'
    extract_recorded_survey(source, out, pairs, 'cam', training=True)
    result = json.loads(out.read_text())
    assert result['timestamps'] == [127.] * 12
    assert len(result['xyz_m']) == 12
    assert json.loads((tmp_path/'survey_exposures/survey.json').read_text())['captures'][0]['recording_seconds'] == 4

    # Evaluation selects the first exposure in the interval, which is blank.
    final = tmp_path/'reserved'
    final.mkdir()
    with pytest.raises(ValueError, match='Only 0 surveyed'):
        extract_recorded_survey(source, final/'matches.json', pairs, 'cam', training=False)
