"""Geometry, binary decoding, synchronization and held-out recovery regressions."""
import json
from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from calibration.fit import Geometry, Observation, fit, project, rays, tile_rotations
from calibration.recording import points, image, resolve_tf, read_recording
from data_calibrate import initial_calibration


K = np.array([[290., 0, 310], [0, 300, 235], [0, 0, 1]])
D = np.array([-0.06, 0.01, 0, 0])


def test_fisheye_opencv_and_back_hemisphere():
    rng = np.random.default_rng(1)
    xyz = rng.normal(size=(200, 3)); xyz[:, 2] = abs(xyz[:, 2]) + 0.2
    expected = cv2.fisheye.projectPoints(xyz[:, None], np.zeros(3), np.zeros(3), K, D)[0][:, 0]
    np.testing.assert_allclose(project(xyz, K, D, "equidistant"), expected, atol=1e-8)
    theta = np.deg2rad([0, 40, 78, 95, 100])
    directions = np.column_stack([np.sin(theta), theta*0, np.cos(theta)])
    np.testing.assert_allclose(rays(project(directions, K, D, "equidistant"), K, D, "equidistant"), directions, atol=1e-8)


def test_pointcloud_padding_endian_and_nan():
    data = bytearray(64)
    expected = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9], [np.nan, 0, 0]])
    for axis in range(3):
        view = np.ndarray((2, 2), dtype=">f4", buffer=data, offset=axis*4, strides=(32, 12))
        view[:] = expected[:, axis].reshape(2, 2)
    msg = NS(fields=[NS(name=a, datatype=7, count=1, offset=i*4) for i, a in enumerate("xyz")],
             data=data, is_bigendian=True, width=2, height=2, row_step=32, point_step=12)
    np.testing.assert_allclose(points(msg), expected[:3])


def test_image_padding():
    msg = NS(encoding="rgb8", width=1, height=2, step=4, data=bytes([255, 0, 0, 99, 0, 255, 0, 99]))
    np.testing.assert_array_equal(image(msg), [[[0, 0, 255]], [[0, 255, 0]]])


def test_tf_direction_and_motion_rejection():
    a, b = np.eye(4), np.eye(4)
    a[:3, 3] = [1, 2, 3]
    b[:3, :3] = Rotation.from_euler("z", 40, degrees=True).as_matrix()
    edges = {("base", "lidar"): [a], ("base", "camera_optical"): [b]}
    np.testing.assert_allclose(resolve_tf(edges, "lidar", "camera_optical"), np.linalg.inv(b) @ a)
    moving = a.copy(); moving[0, 3] += 1
    edges[("base", "lidar")].append(moving)
    with pytest.raises(ValueError, match="No constant TF path"):
        resolve_tf(edges, "lidar", "camera_optical")


def test_resize_requires_explicit_assertion(tmp_path):
    path = tmp_path/"seed.json"
    path.write_text(json.dumps(dict(K=K.tolist(), D=D.tolist(), width=640, height=480,
                                    distortion_model="equidistant", T_camera_lidar=np.eye(4).tolist())))
    with pytest.raises(ValueError, match="known full-image resize"):
        initial_calibration(path, None, (240, 320), {}, {}, False)
    k, _, _, _ = initial_calibration(path, None, (240, 320), {}, {}, True)
    np.testing.assert_allclose(k[:2], K[:2]/2)


def synthetic_observations():
    """Analytic nonplanar scenes, independently raycast into seed-rectified tiles."""
    rng = np.random.default_rng(4)
    seed_K = K.copy(); seed_K[0, 0] *= 1.025; seed_K[1, 1] *= 0.98
    seed_K[0, 2] += 3; seed_K[1, 2] -= 2
    seed_D = D + [0.012, -0.004, 0, 0]
    result = []
    size, focal = 112, 72
    y, x = np.mgrid[:size, :size]
    tile_rays = np.column_stack([(x.ravel()-(size-1)/2)/focal, (y.ravel()-(size-1)/2)/focal, np.ones(size*size)])
    tile_rays /= np.linalg.norm(tile_rays, axis=1)[:, None]
    for frame in range(8):
        def inv_range(r):
            return 0.22 + 0.045*np.sin(9*r[:, 0]+frame) + 0.04*np.cos(10*r[:, 1]-frame*0.7) + 0.025*np.sin(7*r[:, 2]+frame)
        for rotation in tile_rotations()[:3]:
            raw = project(tile_rays @ rotation.T, seed_K, seed_D, "equidistant")
            truth = rays(raw, K, D, "equidistant")
            depth = (inv_range(truth)/tile_rays[:, 2]).reshape(size, size)
            valid = ((x.ravel() > 12) & (x.ravel() < size-13) & (y.ravel() > 12) & (y.ravel() < size-13)
                     & (raw[:, 0] > 15) & (raw[:, 0] < 625) & (raw[:, 1] > 15) & (raw[:, 1] < 465))
            selected = rng.choice(np.flatnonzero(valid), 180, replace=False)
            xyz = truth[selected] / inv_range(truth[selected])[:, None]
            result.append(Observation(xyz, depth*3.7+0.4, np.ones((size, size), bool), rotation, focal,
                                      frame, seed_K, seed_D, "equidistant", (480, 640)))
    return result, seed_K, seed_D


def test_recovers_perturbed_geometry_on_unseen_scenes():
    obs, seed_K, seed_D = synthetic_observations()
    k, d, _, report = fit(obs, Geometry(seed_K, seed_D, np.eye(4), (480, 640)), max_nfev=100)
    assert report["after"]["median_relative_inverse_range_error"] < report["before"]["median_relative_inverse_range_error"] * 0.2
    np.testing.assert_allclose(k[:2, :2], K[:2, :2], atol=1.5)
    np.testing.assert_allclose(k[:2, 2], K[:2, 2], atol=1)
    np.testing.assert_allclose(d[:2], D[:2], atol=0.008)


def test_mcap_pairs_by_sensor_time(tmp_path):
    from mcap_ros2.writer import Writer
    image_schema = """std_msgs/Header header
uint32 height
uint32 width
string encoding
uint8 is_bigendian
uint32 step
uint8[] data
================================================================================
MSG: std_msgs/Header
builtin_interfaces/Time stamp
string frame_id
================================================================================
MSG: builtin_interfaces/Time
int32 sec
uint32 nanosec
"""
    cloud_schema = """std_msgs/Header header
uint32 height
uint32 width
sensor_msgs/PointField[] fields
bool is_bigendian
uint32 point_step
uint32 row_step
uint8[] data
bool is_dense
================================================================================
MSG: std_msgs/Header
builtin_interfaces/Time stamp
string frame_id
================================================================================
MSG: builtin_interfaces/Time
int32 sec
uint32 nanosec
================================================================================
MSG: sensor_msgs/PointField
string name
uint32 offset
uint8 datatype
uint32 count
"""
    path = tmp_path/"sample.mcap"
    with open(path, "wb") as f:
        writer = Writer(f)
        im = writer.register_msgdef("sensor_msgs/msg/Image", image_schema)
        pc = writer.register_msgdef("sensor_msgs/msg/PointCloud2", cloud_schema)
        for i in range(9):
            header = dict(stamp=dict(sec=100+i, nanosec=0), frame_id="camera_optical")
            writer.write_message("/camera", im, dict(header=header, width=2, height=2, encoding="bgr8", is_bigendian=0, step=6, data=bytes(12)), log_time=(100+i)*10**9)
            cloud = dict(header=dict(stamp=dict(sec=100+i, nanosec=10_000_000), frame_id="lidar"),
                         width=2, height=1, fields=[dict(name=a, offset=j*4, datatype=7, count=1) for j, a in enumerate("xyz")],
                         is_bigendian=False, point_step=12, row_step=24, data=np.array([[1,2,3],[4,5,6]], "<f4").tobytes(), is_dense=True)
            writer.write_message("/cloud", pc, cloud, log_time=(100+i)*10**9+200_000_000)
        writer.finish()
    pairs, _, _, camera, lidar = read_recording(path, "camera", frames=20, seconds=20)
    assert len(pairs) == 9 and camera == "/camera" and lidar == "/cloud"
    later, *_ = read_recording(path, "camera", start=2, frames=20, seconds=6)
    assert later[0]['recording_seconds'] == 2 and later[0]['ts'] == 102
    from calibration.motion_fit import read_motion_frames
    image_pairs,_=read_motion_frames(path,"camera",frames=20,seconds=20)
    assert len(image_pairs)==9 and image_pairs[0]['ts']==100
    assert image_pairs[0]['image'].shape==(2,2,3)
    assert max(abs(p["dt"]-0.01) for p in pairs) < 1e-8
    with pytest.raises(ValueError, match="synchronized pairs"):
        read_recording(path, "camera", frames=20, seconds=20, clock="log")


def test_geometry_cannot_fold_fisheye():
    from calibration.fit import monotonic
    g=Geometry(K, np.zeros(4), np.eye(4), (480,640))
    for k1 in [-0.12, -0.08, 0, 0.12]:
        for k2 in [-0.06, 0, 0.06]:
            x=np.array([0,0,0,0,k1,k2])
            _,d,_=g.unpack(x)
            assert monotonic(d,np.deg2rad(100)).min() >= .06-1e-9


def test_stability_rejects_focal_disagreement(tmp_path):
    from calibration.stability import compare
    a=dict(width=640,height=480,camera="camera",K=K.ravel().tolist(),D=D.tolist(),distortion_model="equidistant")
    pa=tmp_path/"a.json";pb=tmp_path/"b.json"
    pa.write_text(json.dumps(a));pb.write_text(json.dumps(a))
    assert compare([pa,pb])["status"] == "consistent"
    a['K'][0] *= 1.15
    pb.write_text(json.dumps(a))
    assert compare([pa,pb])["status"] == "unstable"


def test_independent_edge_diagnostic_detects_misalignment():
    from calibration.edges import score
    image = np.zeros((480,640,3),np.uint8)
    image[:,320:] = 255
    k = np.array([[290.,0,320],[0,290,240],[0,0,1]])
    calibration = dict(K=k.ravel().tolist(),D=[0,0,0,0],T_camera_lidar=np.eye(4).tolist(),
                       distortion_model='equidistant')
    points = np.column_stack([np.zeros(100),np.linspace(-2,2,100),np.full(100,5)])
    aligned,_ = score(points,image,calibration)
    calibration['K'][2] += 20
    shifted,_ = score(points,image,calibration)
    assert aligned['median_px'] < 2
    assert shifted['median_px'] > 15


def test_insufficient_edges_are_not_a_success():
    from calibration.edges import score
    calibration=dict(K=K.ravel().tolist(),D=D.tolist(),T_camera_lidar=np.eye(4).tolist(),distortion_model='equidistant')
    result,_=score(np.array([[0.,0,5.]]),np.zeros((480,640,3),np.uint8),calibration)
    assert result['status']=='insufficient_edges'


def test_interpolated_motion_transform_direction():
    from calibration.recording import interpolate_pose
    a=np.eye(4);b=np.eye(4);b[0,3]=2
    history=[(100.,a),(100.2,b)]
    image_pose=interpolate_pose(history,100.1)
    np.testing.assert_allclose(image_pose[:3,3],[1,0,0],atol=1e-10)
    correction=np.linalg.inv(image_pose) @ interpolate_pose(history,100.)
    np.testing.assert_allclose((correction @ [5,0,0,1])[:3],[4,0,0],atol=1e-10)
    with pytest.raises(ValueError,match='extrapolation'):
        interpolate_pose(history,99.)
    with pytest.raises(ValueError,match='gap'):
        interpolate_pose([(0,a),(1,b)],.5)


def test_fixed_evidence_converges_from_distinct_initializations():
    obs, seed_K, seed_D = synthetic_observations()
    fitted=[]
    for factor in [.94,1.06]:
        initial=seed_K.copy()
        initial[0,0]*=factor;initial[1,1]*=factor
        k,d,_,report=fit(obs,Geometry(initial,seed_D,np.eye(4),(480,640)),max_nfev=100)
        assert report['optimizer_success']
        fitted.append((k,d))
    y,x=np.mgrid[60:420:12j,80:560:16j]
    uv=np.column_stack([x.ravel(),y.ravel()])
    directions=rays(uv,*fitted[0],'equidistant')
    other=project(directions,*fitted[1],'equidistant')
    assert np.percentile(np.linalg.norm(other-uv,axis=1),95)<1.5


def test_monotonic_parameterization_retains_a_gradient():
    g=Geometry(K,np.zeros(4),np.eye(4),(480,640))
    x=np.array([0.,0,0,0,-.12,-.06])
    _,a,_=g.unpack(x)
    x[5]+=1e-6
    _,b,_=g.unpack(x)
    assert (b[1]-a[1])/1e-6 > .01
    _,seed,_=g.unpack(np.zeros(6))
    np.testing.assert_allclose(seed,np.zeros(4),atol=1e-12)


def test_map_tf_chain_interpolates_multiple_moving_ancestors():
    from calibration.recording import resolve_tf_at
    a=np.eye(4);b=np.eye(4);b[0,3]=2
    c=np.eye(4);c[1,3]=3
    d=c.copy();d[1,3]=5
    mounting=np.eye(4);mounting[2,3]=.4
    edges={('world','premap'):[a,b],('world','body'):[c,d],('body','camera_optical'):[mounting]}
    history={('world','premap'):[(100,a),(100.2,b)],('world','body'):[(100,c),(100.2,d)]}
    transform=resolve_tf_at(edges,history,'premap','camera_optical',100.1)
    np.testing.assert_allclose(transform[:3,3],[1,-4,-.4],atol=1e-10)
    reverse=resolve_tf_at(edges,history,'camera_optical','premap',100.1)
    np.testing.assert_allclose(reverse@transform,np.eye(4),atol=1e-10)
    with pytest.raises(ValueError,match='extrapolation'):
        resolve_tf_at(edges,history,'premap','camera_optical',99)
    with pytest.raises(ValueError,match='No TF path'):
        resolve_tf_at(edges,history,'unknown','camera_optical',100.1)
    history[('world','body')].append((100,c+np.eye(4)))
    with pytest.raises(ValueError,match='Conflicting TF'):
        resolve_tf_at(edges,history,'premap','camera_optical',100.1)


def test_map_mode_requires_explicit_unique_tf_parent():
    from calibration.recording import resolve_tf_at
    with pytest.raises(ValueError,match='Ambiguous TF parents'):
        resolve_tf_at({('a','body'):[np.eye(4)],('b','body'):[np.eye(4)]},{},'a','body',100.)
    with pytest.raises(ValueError,match='separate modes'):
        read_recording('unused.mcap','camera',map_body_frame='body',motion_compensate=True)


def test_spherical_epipolar_known_motion_and_heldout_recovery():
    from calibration.motion_fit import epipolar_errors,fit_tracks
    rng=np.random.default_rng(201)
    tracks=[]
    for i in range(16):
        relative=np.eye(4)
        relative[:3,:3]=Rotation.from_rotvec(rng.normal(0,.18,3)).as_matrix()
        relative[:3,3]=rng.normal(0,.4,3)
        xyz=rng.uniform([-4,-3,2],[4,3,8],size=(150,3))
        other=xyz@relative[:3,:3].T+relative[:3,3]
        first=project(xyz,K,D,'equidistant');second=project(other,K,D,'equidistant')
        np.testing.assert_allclose(epipolar_errors(first,second,relative,K,D),0,atol=1e-8)
        tracks.append(dict(first=first,second=second,relative=relative,frame=i,next_frame=i+1))
    seed=K.copy();seed[0,0]*=1.05;seed[1,1]*=.95;seed[:2,2]+=[3,-4]
    k,d,report=fit_tracks(tracks,seed,D+[.01,0,0,0],(480,640))
    assert report['optimizer_success']
    assert set(report['training_frames']).isdisjoint(report['held_out_frames'])
    assert report['after']['median_sampson_px']<1e-4
    np.testing.assert_allclose(k,K,atol=.01)
    np.testing.assert_allclose(d,D,atol=1e-4)


def test_epipolar_pixel_residual_does_not_shrink_with_focal_length():
    from calibration.motion_fit import epipolar_errors
    relative=np.eye(4);relative[0,3]=.5
    errors=[]
    for focal in [200,400,800]:
        k=np.array([[focal,0,320],[0,focal,240],[0,0,1.]])
        errors.append(abs(epipolar_errors(np.array([[320.,240]]),np.array([[300.,243]]),relative,k,np.zeros(4))[0]))
    np.testing.assert_allclose(errors,3,atol=.02)


def test_fisheye_inverse_stays_on_optical_axis_branch():
    from calibration.fit import inverse_domain,inverse_domain_excess
    d=np.array([-.086,.003,0.,0.])
    limit,maximum=inverse_domain(d)
    angles=np.linspace(0,limit-.01,200)
    unit=np.column_stack([np.sin(angles),np.zeros(len(angles)),np.cos(angles)])
    uv=project(unit,K,d,'equidistant')
    recovered,valid=rays(uv,K,d,'equidistant',return_valid=True)
    assert valid.all()
    np.testing.assert_allclose(recovered,unit,atol=1e-7)
    outside=np.array([[K[0,2]+K[0,0]*(maximum+.1),K[1,2]]])
    _,valid=rays(outside,K,d,'equidistant',return_valid=True)
    assert not valid[0]
    assert inverse_domain_excess(outside,K,d)[0]>0


def test_relative_odometry_excludes_global_localization_corrections():
    from calibration.recording import resolve_tf_at
    a=np.eye(4);b=np.eye(4);b[0,3]=.2
    correction=np.eye(4);correction[1,3]=5
    edges={('world','map'):[a,correction],('map','base_link'):[a,b]}
    history={('world','map'):[(100,a),(100.2,correction)],('map','base_link'):[(100,a),(100.2,b)]}
    body_from_odom=resolve_tf_at(edges,history,'map','base_link',100.1)
    np.testing.assert_allclose(body_from_odom[:3,3],[-.1,0,0],atol=1e-10)


def test_motion_clock_offset_recovery_on_accelerating_trajectory():
    from calibration.motion_fit import fit_tracks
    from calibration.recording import interpolate_pose
    history=[]
    for ts in np.arange(99.5,105,.025):
        u=ts-100
        pose=np.eye(4)
        pose[:3,:3]=Rotation.from_rotvec([.15*np.sin(2*u),.2*np.cos(3*u),.25*np.sin(1.3*u)]).as_matrix()
        pose[:3,3]=[.4*np.sin(2*u),.3*np.cos(2.5*u),.2*u+.2*np.sin(3*u)]
        history.append((ts,pose))
    rng=np.random.default_rng(901);tracks=[]
    offset=.08
    for i in range(16):
        a=100.2+i*.2;b=a+.2
        relative=np.linalg.inv(interpolate_pose(history,b+offset)) @ interpolate_pose(history,a+offset)
        xyz=rng.uniform([-2,-2,3],[2,2,7],(80,3));other=xyz@relative[:3,:3].T+relative[:3,3]
        tracks.append(dict(first=project(xyz,K,D,'equidistant'),second=project(other,K,D,'equidistant'),
                           relative=relative,frame=i,next_frame=i+1,timestamps=[a,b]))
    epoch=1_790_000_000.
    history=[(ts+epoch,pose) for ts,pose in history]
    for t in tracks:t['timestamps']=[ts+epoch for ts in t['timestamps']]
    k,d,report=fit_tracks(tracks,K,D,(480,640),pose_history=history,mounting=np.eye(4))
    assert report['optimizer_success']
    assert abs(report['clock_offset_seconds']-offset)<.001
    assert report['after']['median_sampson_px']<.001


def test_multistart_geometry_uses_identical_physical_domains():
    a=K.copy();b=K.copy();a[0,0]=a[1,1]=640/np.deg2rad(140);b[0,0]=b[1,1]=640/np.deg2rad(172)
    ga=Geometry(a,np.zeros(4),np.eye(4),(480,640),common_domain=True)
    gb=Geometry(b,np.zeros(4),np.eye(4),(480,640),common_domain=True)
    np.testing.assert_allclose(ga.unpack(ga.start)[0],a)
    np.testing.assert_allclose(gb.unpack(gb.start)[0],b)
    for value in [ga.lower,ga.upper,(ga.lower+ga.upper)/2]:
        ka,da,_=ga.unpack(value);kb,db,_=gb.unpack(value)
        np.testing.assert_allclose(ka,kb);np.testing.assert_allclose(da,db)


def test_common_domain_rejects_outside_seed_without_silent_clipping():
    k=K.copy();k[0,0]=k[1,1]=640/np.deg2rad(60)
    with pytest.raises(ValueError,match='silently clipped'):
        Geometry(k,np.zeros(4),np.eye(4),(480,640),common_domain=True)


def test_stability_rejects_different_mounting_even_with_identical_intrinsics(tmp_path):
    from calibration.stability import compare
    a=dict(width=640,height=480,camera='camera',K=K.ravel().tolist(),D=D.tolist(),distortion_model='equidistant',T_camera_lidar=np.eye(4).tolist())
    first=tmp_path/'a.json';second=tmp_path/'b.json';first.write_text(json.dumps(a))
    a['T_camera_lidar'][0][3]=.1;second.write_text(json.dumps(a))
    report=compare([first,second])
    assert report['status']=='unstable'
    assert report['comparisons'][0]['p95_pixels']<1e-6
    assert report['comparisons'][0]['rig_projection'][0]['p95_pixels']>5


def test_edges_exclude_folded_fisheye_rays():
    from calibration.edges import score

    angle = 2.
    points_on_fold = np.tile([np.sin(angle), 0., np.cos(angle)], (30, 1))
    calibration = dict(K=K.tolist(), D=[-.2, 0., 0., 0.],
                       T_camera_lidar=np.eye(4).tolist(), distortion_model='equidistant')
    result, pixels = score(points_on_fold, np.zeros((480, 640, 3), np.uint8), calibration)
    assert result['points'] == len(pixels) == 0


def test_measured_landmarks_correct_known_focal_error(tmp_path):
    from calibration.landmarks import refine
    rng = np.random.default_rng(17)
    xyz = rng.uniform([-2., -1., 1.], [2., 1., 4.], (120, 3))
    pixels = project(xyz, K, D, 'equidistant')
    path = tmp_path/'measured.json'
    path.write_text(json.dumps(dict(camera='front', point_frame='body', width=640, height=480,
                                    xyz_m=xyz.tolist(), uv_px=pixels.tolist())))
    seed = K.copy()
    seed[0, 0] *= 1.09
    k, d, transform, report = refine(path, 'front', 'body', (480, 640), seed, D, np.eye(4), False)
    check = rng.uniform([-2., -1., 1.], [2., 1., 4.], (30, 3))
    assert np.max(abs(project(check, k, d, 'equidistant') - project(check, K, D, 'equidistant'))) < .01


def test_reflectance_dependence_monotone_and_shuffled():
    from calibration.reflectance import dependence
    x = np.arange(512)
    assert dependence(x, x**2) > 2
    assert dependence(x, np.random.default_rng(42).permutation(x)) < .15


def test_survey_matches_identified_image_corners(tmp_path):
    from calibration.landmarks import extract_survey
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    image = np.full((240, 540), 255, np.uint8)
    corners = {}
    for i in range(3):
        x = 20 + i*170
        image[40:140,x:x+100] = cv2.aruco.generateImageMarker(dictionary, i, 100)
        corners[str(i)] = [[x,40,1],[x+99,40,1],[x+99,139,1],[x,139,1]]
    cv2.imwrite(str(tmp_path/'capture.png'), image)
    survey = dict(camera='front', point_frame='body', width=540, height=240,
                  captures=[dict(image='capture.png', timestamp=123.456, corners_m=corners)])
    path = tmp_path/'survey.json'
    path.write_text(json.dumps(survey))
    out = tmp_path/'matches.json'
    extract_survey(path,out)
    result = json.loads(out.read_text())
    assert result['timestamps'] == [123.456] * 12
    assert len(result['uv_px']) == 12
    assert np.max(abs(np.array(result['xyz_m'])[:,:2]-result['uv_px'])) < 1


def test_frozen_landmark_check_detects_shift_and_missing_periphery():
    from calibration.verify_landmarks import evaluate
    uv = np.array([[x,y] for x in range(30,620,40) for y in range(30,460,50)], float)
    c = dict(camera='front', point_frame='base', width=640, height=480, K=K.tolist(),
             D=D.tolist(), T_camera_lidar=np.eye(4).tolist(), distortion_model='equidistant')
    m = dict(c, xyz_m=(3*rays(uv,K,D,'equidistant')).tolist(), uv_px=uv.tolist())
    assert evaluate(c,m)['measured_geometry_passed']
    assert not evaluate(c,dict(m,uv_px=(uv+[7,0]).tolist()))['measured_geometry_passed']
    inside = np.max(abs(2*uv/[640,480]-1),axis=1) < .6
    assert not evaluate(c,dict(m, uv_px=uv[inside], xyz_m=np.array(m['xyz_m'])[inside]))['measured_geometry_passed']


def test_native_inverse_z_matches_lidar_inverse_range():
    from calibration.fit import NativeObservation
    xyz = np.array([[0.,0.,2.], [.5,0.,2.], [.2,.3,2.]])
    k = np.array([[10.,0,10.],[0,10.,10.],[0,0,1.]])
    obs = NativeObservation(xyz, np.full((20,20), .5), 0)
    predicted, cosine, inverse_range, outside = obs.values(k, np.zeros(5), np.eye(4))
    np.testing.assert_allclose(predicted*cosine, inverse_range)
    np.testing.assert_array_equal(outside, 0.)


def test_livox_offsets_follow_named_field_and_xyz_filter():
    dtype = np.dtype([("x","<f4"),("y","<f4"),("z","<f4"),("intensity","<f4"),("offset_time","<u4")])
    data = np.zeros(3,dtype=dtype)
    data["x"] = [1,np.nan,3]
    data["offset_time"] = [0,123,40000000]
    fields = [NS(name=n, offset=dtype.fields[n][1], count=1, datatype=6 if n=="offset_time" else 7) for n in dtype.names]
    msg = NS(height=1,width=3,is_bigendian=False,point_step=20,row_step=64,
             fields=fields,data=data.tobytes()+bytes(4))
    xyz, offsets = points(msg,with_offsets=True)
    np.testing.assert_array_equal(xyz[:,0],[1,3])
    np.testing.assert_array_equal(offsets,[0,40000000])


def test_legacy_r1_camera_info_preserves_rational_denominator():
    coeffs = [.02, -.01, .001, -.002, .004, .01, .005, -.003]
    info = NS(K=K.ravel(), D=coeffs, distortion_model='plumb_bob', height=480, width=640)
    _, d, transform, model = initial_calibration(None, info, (480,640), {},
                                                dict(scan_to_camera=np.eye(4)), False)
    assert model == 'rational_polynomial'
    np.testing.assert_array_equal(d, coeffs)
    np.testing.assert_array_equal(transform, np.eye(4))


def test_lidar_surface_track_constraint():
    from calibration.surface_tracks import residual
    k = np.array([[300.,0,320],[0,300.,240],[0,0,1.]])
    d = np.zeros(5)
    xyz = np.array([[-1.,.2,3.],[.5,.4,3.],[1.,-.4,3.]])
    pose = np.eye(4)
    pose[0,3] = .4
    track = dict(first=project(xyz,k,d,'plumb_bob'),
                 second=project(xyz+pose[:3,3],k,d,'plumb_bob'),relative=pose,
                 normals=np.tile([0,0,1.],(3,1)),offset=xyz[:,2])
    np.testing.assert_allclose(residual(track,k,d,'plumb_bob'),0,atol=1e-8)
    wrong = k.copy()
    wrong[0,0] *= 1.1
    assert np.max(abs(residual(track,wrong,d,'plumb_bob'))) > 3


def test_pinhole_lidar_landmarks_recover_projection(tmp_path):
    from calibration.landmarks import refine
    rng = np.random.default_rng(71)
    xyz = rng.uniform([-.8,-.6,1.5],[.8,.6,3.5],(120,3))
    k = np.array([[380.,0,320],[0,385.,240],[0,0,1.]])
    d = np.array([-.07,.025,0.,0.,0.])
    uv = project(xyz,k,d,'plumb_bob')
    seed = k.copy()
    seed[0,0] *= .92
    path = tmp_path/'reference_matches.json'
    path.write_text(json.dumps(dict(camera='color',point_frame='scan',width=640,height=480,
        xyz_m=xyz.tolist(),uv_px=uv.tolist(),timestamps=list(range(120)))))
    fitted,radial,mount,_ = refine(path,'color','scan',(480,640),seed,d,np.eye(4),False,'plumb_bob',range(100))
    assert np.max(abs(project(xyz[100:],fitted,radial,'plumb_bob')-uv[100:])) < .01


def test_restricted_lens_recovers_focal_scale_and_k1():
    from calibration.lens import RadialGeometry
    observations, _, _ = synthetic_observations()
    seed = K.copy()
    seed[0, 0] *= 1.04
    seed[1, 1] *= 1.04
    geometry = RadialGeometry(seed, D + [.02, 0, 0, 0], np.eye(4), (480, 640))
    k, d, mount, report = fit(observations, geometry)
    assert report['optimizer_success']
    np.testing.assert_allclose(k, K, atol=.5)
    np.testing.assert_allclose(d, D, atol=.002)
    np.testing.assert_array_equal(mount, np.eye(4))


def test_pinhole_inverse_rejects_fold_and_supports_four_coefficients():
    d = np.array([-1., 0., 0., 0.])
    uv = np.array([[0., 0.], [.2, 0.], [.5, 0.]])
    unit, valid = rays(uv, np.eye(3), d, "plumb_bob", return_valid=True)
    assert valid.tolist() == [True, True, False]
    np.testing.assert_allclose(project(unit[valid], np.eye(3), d, "plumb_bob"), uv[valid], atol=1e-12)


def test_invalid_rays_do_not_masquerade_as_motion(tmp_path):
    from calibration.stability import compare
    model = dict(camera="wide", width=1920, height=1080, distortion_model="equidistant",
                 K=[[720, 0, 960], [0, 720, 540], [0, 0, 1]], D=[-.102, 0, 0, 0],
                 T_camera_lidar=np.eye(4).tolist())
    paths = [tmp_path / name for name in ("first.json", "second.json")]
    for path in paths:
        path.write_text(json.dumps(model))
    result = compare(paths)
    row = result["comparisons"][0]
    assert row["common_support_fraction"] < .95
    assert result["status"] == "unstable"
    assert row["supported_drift"]["p95_pixels"] < 1e-6
    assert row["rig_projection"][0]["supported_drift"]["peripheral_p95_pixels"] < 1e-6


def test_training_pair_export_keeps_native_coordinates_and_excludes_holdout(tmp_path):
    from calibration.landmarks import export_training_pairs
    pairs = [dict(image=np.full((10, 16, 3), i, np.uint8), points=np.array([[i, 1., 2.]]),
                  ts=i+.125, lidar_frame='body') for i in range(8)]
    dest = tmp_path/'pairs'
    export_training_pairs(pairs, 'camera', dest)
    manifest = json.loads((dest/'survey.json').read_text())
    assert [c['timestamp'] for c in manifest['captures']] == [.125, 1.125, 2.125, 4.125, 5.125, 6.125]
    for row in manifest['captures']:
        pair = pairs[int(row['timestamp'])]
        np.testing.assert_array_equal(cv2.imread(str(dest/row['image'])), pair['image'])
        np.testing.assert_array_equal(np.load(dest/row['cloud']), pair['points'])
    with pytest.raises(FileExistsError):
        export_training_pairs(pairs, 'camera', dest)


def test_cumulative_fit_cannot_inherit_future_data(capsys):
    from data_calibrate import main
    with pytest.raises(SystemExit):
        main(["unused.mcap", "camera", "--depth-convergence", "--iterations", "2"])
    assert "future data" in capsys.readouterr().err


def test_paired_alignment_requires_absolute_accuracy_controls_and_coverage():
    from calibration.edges import summarize_paired
    good = dict(median_px=4., occupied_cells=10, peripheral_points=30, better_than_all_controls=True)
    def check(total=6, **changes):
        candidate = dict(good, **changes)
        rows = [dict(before=12., after=candidate['median_px'], candidate=candidate) for _ in range(6)]
        return summarize_paired(rows, total)
    assert check()["status"] == "improved"
    for result in (check(median_px=6.), check(occupied_cells=9), check(peripheral_points=29),
                   check(better_than_all_controls=False), check(12)):
        assert result["relative_improvement"]
        assert result["status"] == "insufficient_alignment"
        assert not result["absolute_check_passed"]
    assert check(12)["unscored_frames"] == 6


def test_boundary_contrast_recovers_known_focal_and_center():
    from calibration.contrast import refine, distance_field
    rng = np.random.default_rng(57)
    truth = np.array([[430., 0, 320], [0, 430, 240], [0, 0, 1]])
    seed = truth.copy()
    seed[:2, 2] += [12, -9]
    seed[0, 0] *= 1.04
    seed[1, 1] *= 1.04
    samples = []
    for _ in range(12):
        image = np.zeros((480, 640, 3), np.uint8)
        uv = rng.integers([80, 80], [560, 400], (50, 2))
        for point in uv:
            cv2.circle(image, point, 2, (255, 255, 255), -1)
        xyz = np.c_[(uv-truth[:2, 2])/430, np.ones(len(uv))]
        samples.append((xyz, distance_field(image)))
    k, evidence = refine(samples, seed, np.zeros(5), np.eye(4), 'plumb_bob')
    assert not evidence["at_bound"]
    np.testing.assert_allclose(k, truth, atol=2.)
    with pytest.raises(ValueError, match="four training frames"):
        refine(samples[:3], seed, np.zeros(5), np.eye(4), 'plumb_bob')


def test_line_geometry_accepts_perspective_and_wide_angle_3d_segments():
    from calibration.line_boundaries import line_errors
    t = np.linspace(0, 1, 25)[:, None]
    starts = np.array([[-2., -1., 2.], [2., -1., 2.], [-1., .8, 1.]])
    ends = np.array([[2., -1., 2.], [1., 1., 1.], [1., 1., 3.]])
    xyz = starts[:, None] + t*(ends-starts)[:, None]
    for model, d in [('equidistant', D), ('plumb_bob', np.array([.1, .02, .001, 0, 0]))]:
        pixels = project(xyz.reshape(-1, 3), K, d, model).reshape(3, 25, 2)
        err, valid = line_errors(pixels, K, d, model)
        assert valid.all()
        assert err.max() < 1e-5
        wrong = K.copy()
        wrong[:2, 2] += [40, -20]
        assert np.median(line_errors(pixels, wrong, d, model)[0]) > .3


def test_line_refinement_rejects_texture_without_lidar():
    from calibration.line_boundaries import arcs, refine
    im = np.zeros((480, 640, 3), dtype=np.uint8)
    for x in range(40, 620, 40):
        cv2.line(im, (x, 30), (x, 430), (255, 255, 255), 3)
    assert len(list(arcs(im))) >= 10
    pairs = [dict(image=im, points=np.zeros((0, 3))) for _ in range(6)]
    with pytest.raises(ValueError, match="LiDAR boundary frames"):
        refine(pairs, K, D, np.eye(4), 'equidistant')


def test_geometry_prefix_uses_sparse_pairs_but_excludes_holdout_and_future():
    from data_calibrate import geometry_training_indices
    # In the first M20 rear prefix, frames 2 and 5 lack dense depth tiles.
    assert geometry_training_indices(10) == [0, 1, 2, 4, 5, 6, 8, 9]
    assert geometry_training_indices(8) == [0, 1, 2, 4, 5, 6]


def test_paired_coverage_bound_counts_unscored_frames_and_strict_majority():
    from calibration.edges import coverage_bound
    bound = coverage_bound([30]*14 + [29]*18)
    assert bound["status"] == "insufficient_baseline_returns"
    assert bound["max_passing_frames"] == 14
    assert bound["required_passing_frames"] == 17
    assert coverage_bound([30]*16 + [29]*16)["status"] == "insufficient_baseline_returns"
    assert coverage_bound([30]*17 + [29]*15)["status"] == "not_ruled_out"
    assert coverage_bound([30]*5 + [0])["status"] == "insufficient_baseline_returns"
    assert coverage_bound([30]*5 + [20])["status"] == "not_ruled_out"


def test_coverage_distinguishes_baseline_spread_from_an_impossible_point_count(monkeypatch):
    from calibration import edges
    monkeypatch.setattr(edges, "boundary_points", lambda pair: pair["points"])
    models = [dict(K=K, D=np.zeros(5), T_camera_lidar=np.eye(4), distortion_model="plumb_bob")]
    pairs = [dict(ts=i, image=np.zeros((480, 640, 3), np.uint8),
                  points=np.tile([0., 0., 2.], (31, 1))) for i in range(6)]
    report = edges.inspect_coverage(pairs, models)[0]
    assert report["baseline_spread_frames"] == 0
    assert report["status"] == "not_ruled_out"
    pairs[0]["points"] = np.empty((0, 3))
    report = edges.inspect_coverage(pairs, models)[0]
    assert report["observations"][0]["visible"] == 0
    assert report["status"] == "insufficient_baseline_returns"


def test_shared_line_domain_preserves_depth_seeds_and_limits():
    from calibration.fit import monotonic, radial_floor
    from calibration.fit import RefinementGeometry
    geoms = []
    for f, k1, slack in [(695., -.096, .001), (735., .055, .02)]:
        k = np.array([[f, 0, 930], [0, f, 555], [0, 0, 1]])
        d = np.array([k1, radial_floor(k1) + slack, 0., 0.])
        g = RefinementGeometry(k, d, np.eye(4), (1080, 1920))
        actual_k, actual_d, _ = g.unpack(g.start)
        np.testing.assert_allclose(actual_k, k, atol=1e-10)
        np.testing.assert_allclose(actual_d, d, atol=1e-12)
        geoms.append(g)
    a, b = geoms
    np.testing.assert_array_equal(a.lower, b.lower)
    np.testing.assert_array_equal(a.upper, b.upper)
    for k1 in np.linspace(-.3, .3, 13):
        x = np.array([0., 0., 0., 0., k1, a.lower[5]])
        d = a.unpack(x)[1]
        np.testing.assert_array_equal(d, b.unpack(x)[1])
        assert monotonic(d, np.deg2rad(100)).min() >= .06-1e-12
        x[5] += 1e-6
        assert a.unpack(x)[1][1] - d[1] == pytest.approx(1e-6)
    with pytest.raises(ValueError, match="outside"):
        RefinementGeometry(k, np.array([-.1, -.2, 0., 0.]), np.eye(4), (1080, 1920))


def test_motion_gradient_at_center_periphery_and_past_hemisphere():
    from calibration.motion_fit import ray_gradient_squared, epipolar_errors
    theta = np.deg2rad([0, 30, 65, 91, 100])
    xyz = np.c_[.6*np.sin(theta), -.8*np.sin(theta), np.cos(theta)]
    uv = project(xyz, K, D, "equidistant")
    normals = np.random.default_rng(70).normal(size=xyz.shape)
    expected = np.zeros(len(uv))
    for delta in np.eye(2)*1e-4:
        diff = rays(uv+delta, K, D, "equidistant") - rays(uv-delta, K, D, "equidistant")
        expected += ((diff*normals).sum(1)/2e-4)**2
    np.testing.assert_allclose(ray_gradient_squared(uv, xyz, normals, K, D),
                               expected, rtol=1e-6, atol=1e-12)
    with pytest.raises(ValueError, match="nonzero camera translation"):
        epipolar_errors(uv, uv+1, np.eye(4), K, D)


def test_measured_geometry_deduplicates_and_reports_baseline_and_overlap():
    from calibration.verify_landmarks import evaluate
    pixels = np.array([[x, y] for y in (100, 200, 300) for x in (50, 80, 230, 270, 310, 350, 560, 590)], float)
    xyz = 3*rays(pixels, K, D, 'equidistant')
    geom = dict(K=K.tolist(), D=D.tolist(), distortion_model='equidistant', T_camera_lidar=np.eye(4).tolist())
    meta = dict(camera='front', point_frame='body', width=640, height=480)
    baseline = K.copy()
    baseline[0, 2] += 8
    cal = dict(**meta, **geom, sampled_timestamps=[1.], comparison_window=dict(frames=[dict(timestamp=2.)], sampled_timestamps=[2., 4.]),
               initial_geometry=dict(geom, K=baseline.tolist()))
    measures = dict(**meta, xyz_m=xyz, uv_px=pixels, timestamps=np.full(len(xyz), 3.))
    result = evaluate(cal, measures)
    assert result['measured_geometry_passed'] and not result['accepted']
    for region in result['paired'].values():
        assert region['shared'] == region['improved'] == 12
        assert region['baseline']['p90_px'] == pytest.approx(8.)
        assert region['fitted']['failed_points'] == 0
    for ts in (1., 2., 4.):
        overlap = evaluate(cal, dict(measures, timestamps=np.full(len(xyz), ts)))
        assert not overlap['measured_geometry_passed']
        assert overlap['overlapping_observations'] == len(xyz)
    ids = np.repeat([0, 3], 12)
    repeated = evaluate(cal, dict(measures, xyz_m=xyz[ids], uv_px=pixels[ids]))
    assert not repeated['measured_geometry_passed']
    assert repeated['duplicate_measurements_removed'] == 22


def test_landmark_training_filters_prefix_before_removing_duplicates(tmp_path):
    from calibration.landmarks import refine
    pixels = np.array([[x, y] for y in (130, 210, 300) for x in (100, 250, 400, 510)], float)
    xyz = 3*rays(pixels, K, D, 'equidistant')
    ids = np.r_[np.arange(12), np.zeros(12, int), np.arange(12)]
    path = tmp_path/'repeats.json'
    path.write_text(json.dumps(dict(camera='front', point_frame='body', width=640, height=480,
        xyz_m=xyz[ids].tolist(), uv_px=pixels[ids].tolist(), timestamps=[3]*12+[1]*12+[2]*12)))
    args = (path, 'front', 'body', (480, 640), K, D, np.eye(4), False)
    first = refine(*args, training_timestamps=[1])[-1]
    assert first['status'] == 'insufficient_evidence' and first['points'] == 1
    second = refine(*args, training_timestamps=[1, 2])[-1]
    assert second['points'] == 12 and second['duplicate_measurements_removed'] == 12
    assert second['training_median_px'] < .01


def test_rigid_scan_boundaries_follow_cloud_translation():
    from calibration.edges import range_edges, boundary_points
    rng = np.random.default_rng(43)
    directions = np.column_stack((np.ones(300), rng.uniform(-.06, .06, (300, 2))))
    cloud = directions * np.where(directions[:, 1:2] > 0, 4., 2.)
    rotation = Rotation.from_rotvec([.08, .3, -.1]).as_matrix()
    origin = np.array([.05, .12, -.04])
    aligned = cloud @ rotation.T + origin
    expected = range_edges(cloud) @ rotation.T + origin
    assert len(expected) and len(range_edges(aligned)) != len(expected)
    np.testing.assert_allclose(boundary_points(dict(points=aligned, scan_origin=origin)), expected)


def test_native_pinhole_fovs_use_common_absolute_lens_domain():
    geoms = []
    for angle in (80., 100.):
        k, d, t, model = initial_calibration(None, None, (480, 640), {},
            dict(scan_to_camera=np.eye(4)), False, angle, pinhole=True)
        assert model == 'plumb_bob' and len(d) == 5
        assert 2*np.rad2deg(np.arctan(320/k[0, 0])) == pytest.approx(angle)
        d[:2] = [-.2, .04]
        g = Geometry(k, d, t, (480, 640), common_domain=True)
        for actual, expected in zip(g.unpack(g.start), (k, d, t)):
            np.testing.assert_allclose(actual, expected)
        geoms.append(g)
    for x in (geoms[0].start, geoms[1].start, np.zeros(6)):
        for a, b in zip(geoms[0].unpack(x), geoms[1].unpack(x)):
            np.testing.assert_allclose(a, b)
    with pytest.raises(ValueError, match='Pinhole'):
        initial_calibration(None, None, (480, 640), {}, {}, False, 180, pinhole=True)


@pytest.mark.parametrize("native", [False, True])
def test_auto_child_sampling_and_alignment_windows(tmp_path, monkeypatch, native):
    from pathlib import Path
    import data_calibrate as cli
    from calibration import edges
    children, evaluations = [], []

    def run(command, **kwargs):
        args = cli.parser().parse_args(command[2:])
        children.append(args)
        args.out.mkdir()
        result = dict(width=640, height=480, camera="camera", status="rejected",
                      iterations=[dict(warnings=["bound"])], motion_warning=None,
                      held_out=dict(before=dict(median_relative_inverse_range_error=.1),
                                    after=dict(median_relative_inverse_range_error=.2)),
                      K=K.tolist(), D=D.tolist(), distortion_model="equidistant")
        (args.out/"calibration.json").write_text(json.dumps(result))
        return NS(returncode=2)

    def evaluate(command):
        evaluations.append(command)
        folder = Path(command[command.index("--out")+1])
        folder.mkdir()
        (folder/"report.json").write_text(json.dumps(dict(results=[])))

    monkeypatch.setattr(cli.subprocess, "run", run)
    monkeypatch.setattr(edges, "main", evaluate)
    opts = ["--native-depth", "--articulated-reference", "odom", "--livox-deskew",
            "--scan-arrival-latency", ".03", "--comparison-window", "32", "10"] if native else []
    assert cli.main(["test.mcap", "camera", "--auto", "--start", "2", "--seconds", "28",
                     "--out", str(tmp_path/"fit"), *opts]) == 2
    assert [c.fov for c in children] == ([80, 100] if native else [140, 172])
    for c in children:
        assert c.depth_convergence and c.common_domain
        assert c.motion_compensate == (not native)
        assert c.native_sampling_fov == (80 if native else None)
        assert c.rectify_fov == (None if native else 156)
        assert c.seconds == (28 if native else 14)
        assert c.comparison_window == ([32, 10] if native else [16, 14])
    check, = evaluations
    assert float(check[check.index('--start')+1]) == children[0].comparison_window[0]
    assert float(check[check.index('--seconds')+1]) == children[0].comparison_window[1]
    assert ('--motion-compensate' in check) == (not native)
    if native:
        assert check[check.index('--articulated-reference')+1] == "odom"
        assert "--livox-deskew" in check
        assert float(check[check.index('--scan-arrival-latency')+1]) == .03


def test_native_shared_fov_recovery():
    from calibration.fit import NativeObservation, sample
    rng = np.random.default_rng(71)
    true_k = np.array([[320., 0., 326.], [0., 316., 233.], [0., 0., 1.]])
    true_d = np.array([-.12, .025, 0., 0., 0.])
    y, x = np.mgrid[:480, :640]
    obs = []
    for i in range(8):
        depth = .35 + .08*np.sin(x/60+i)*np.cos(y/72-i) + .06*np.cos((x+y)/43+i)
        xyz = np.column_stack([rng.uniform(-.75,.75,250),rng.uniform(-.56,.56,250),np.ones(250)])
        uv = project(xyz, true_k, true_d, "plumb_bob")
        xyz /= sample(depth,uv)[:,None]
        obs.append(NativeObservation(xyz, depth, i))
    check = rng.uniform([-.95, -.75, 1.], [.95, .75, 1.], (500, 3))
    estimates = []
    for angle in [80., 100.]:
        k, d, t, model = initial_calibration(None,None,(480,640),{},dict(scan_to_camera=np.eye(4)),
                                             False,angle,pinhole=True)
        geometry = Geometry(k,d,t,(480,640),common_domain=True)
        k,d,_,report = fit(obs,geometry,100)
        assert not report["warnings"]
        estimates.append(project(check, k, d, model))
        error = np.linalg.norm(estimates[-1] - project(check, true_k, true_d, model), axis=1)
        assert np.percentile(error, 95) <= 5
    np.testing.assert_allclose(*estimates, atol=.01, rtol=0)


def test_stability_rejects_one_way_drift_in_either_order(tmp_path):
    y, x = np.mgrid[24:456:31j, 32:608:51j]
    radius = np.percentile(np.hypot(x - 320, y - 240), 95)
    from calibration.stability import compare
    paths = []
    for name, focal in [('first', 320.), ('second', 320.*(1 - 4.99/radius))]:
        model = dict(width=640, height=480, camera="camera", distortion_model="plumb_bob",
                     K=[[focal, 0, 320], [0, focal, 240], [0, 0, 1]], D=[0.]*5,
                     T_camera_lidar=np.eye(4).tolist())
        path = tmp_path / (name + ".json")
        path.write_text(json.dumps(model))
        paths.append(path)
    first, second = [compare(order)['comparisons'][0] for order in (paths, paths[::-1])]
    assert first['forward']['consistent'] and not first['reverse']['consistent']
    assert first['forward'] == second['reverse']
    for row in (first, second):
        assert row['p95_pixels'] > 5 and not row['consistent']
        assert not row['rig_projection'][0]['consistent']
    assert first['p95_pixels'] == second['p95_pixels']


def test_common_support_requires_both_pixel_grids(tmp_path):
    from calibration.stability import compare
    paths = []
    for name, focal in [('narrow', 48.), ('wide', 36.)]:
        model = dict(width=32, height=24, camera="camera", distortion_model="plumb_bob",
                     K=[[focal, 0, 16], [0, focal, 12], [0, 0, 1]], D=[0.]*5)
        path = tmp_path / (name + ".json")
        path.write_text(json.dumps(model))
        paths.append(path)
    row = compare(paths, threshold_px=10)['comparisons'][0]
    assert row['forward']['common_support_fraction'] == 1.
    assert row['reverse']['common_support_fraction'] < .95
    assert row['common_support_fraction'] == row['reverse']['common_support_fraction']
    assert not row['consistent']


@pytest.mark.parametrize("common_domain", [False, True])
@pytest.mark.parametrize("slack", [0., 1e-12])
def test_landmark_refinement_leaves_monotonic_boundary(tmp_path, common_domain, slack):
    from calibration.fit import radial_floor, transformed
    from calibration.landmarks import refine
    rng = np.random.default_rng(34)
    uv = rng.uniform([12., 12.], [628., 468.], (160, 2))
    xyz = rays(uv, K, D, "equidistant") * rng.uniform(1., 5., (len(uv), 1))
    path = tmp_path / "matches.json"
    path.write_text(json.dumps(dict(camera="front", point_frame="cloud", width=640, height=480,
                                    xyz_m=xyz.tolist(), uv_px=uv.tolist())))
    mount = np.eye(4)
    mount[:3, 3] = [.02, -.01, .03]
    for f in ([190., 370.] if common_domain else [300.]):
        initial = K.copy()
        initial[0, 0] = initial[1, 1] = f
        seed = np.array([-.07, radial_floor(-.07) + slack, 0., 0.])
        with np.errstate(over="raise", invalid="raise"):
            k, d, t, report = refine(path, "front", "cloud", (480, 640), initial, seed,
                                     mount, True, common_domain=common_domain)
        assert not report["active_bounds"]
        np.testing.assert_allclose(t, np.eye(4), atol=1e-6)
        np.testing.assert_allclose(project(transformed(xyz, t), k, d, "equidistant"), uv, atol=1e-4)


def test_radial_search_near_floor_has_finite_invertible_steps():
    from calibration.fit import radial_floor, radial_slack, radial_step
    with np.errstate(all="raise"):
        for seed in (-radial_floor(0.), 1e-6, 1e-12):
            steps = sorted(set([-.06, -3*seed, -seed, 0., seed, 3*seed, .06]))
            values = [radial_slack(seed, step) for step in steps]
            assert min(values) > 0 and np.all(np.diff(values) > 0)
            np.testing.assert_allclose([radial_step(seed, v) for v in values], steps, atol=1e-16)
        for x in np.linspace(-.06, .06, 101):
            seed = -radial_floor(0.)
            assert radial_slack(seed, x) == seed * np.exp(x / seed)


def test_fit_failures_preserve_simultaneous_causes():
    from data_calibrate import fit_failures
    error = dict(median_relative_inverse_range_error=.1)
    result = dict(iterations=[dict(warnings=["bound"]), dict(warnings=["bound"])],
                  motion_warning="missing poses", held_out=dict(before=error, after=error),
                  comparison_window=dict(status="insufficient_evidence", reason="sparse edges"))
    assert fit_failures(result) == ["bound", "missing poses",
        "Final held-out depth error did not improve over the initial lens", "sparse edges"]


def test_coverage_separates_missing_returns_from_missing_depth_jumps(monkeypatch):
    from calibration import edges
    monkeypatch.setattr(edges, "boundary_points", lambda pair: pair["points"][:1])
    model = dict(K=K, D=np.zeros(5), T_camera_lidar=np.eye(4), distortion_model="plumb_bob")
    uv = np.array([[70, 65], [550, 65], [310, 235], [10, 10], [70, 400]])
    xyz = np.column_stack((uv, np.ones(len(uv)))) @ np.linalg.inv(K).T
    pairs = [dict(ts=0, image=np.zeros((480, 640, 3)), points=xyz)]
    result = edges.inspect_coverage(pairs, [model])[0]
    assert result["observations"][0]["peripheral"] == 1
    q = result["outer_quadrants"]
    assert q["top_left"]["median_boundaries"] == q["top_left"]["median_returns"] == 1
    assert q["top_right"]["frames_without_boundaries"] == 1
    assert q["top_right"]["frames_without_returns"] == 0
    assert q["bottom_left"]["median_returns"] == 1
    assert q["bottom_right"]["frames_without_returns"] == 1


def test_fixed_line_sampling_keeps_selected_returns_and_weights_across_starts(monkeypatch):
    from calibration import line_boundaries as lb
    rng = np.random.default_rng(25)
    cloud = rng.uniform([-3, -2, 1], [3, 2, 2], (300, 3))
    sampling = dict(K=K, D=D, T_camera_lidar=np.eye(4), distortion_model="equidistant")
    pairs = [dict(image=np.zeros((480, 640, 3), np.uint8), points=cloud)] * 4
    contours = [np.column_stack([np.linspace(50, 550, 25), np.full(25, y)])
                for y in range(90, 400, 50)]
    monkeypatch.setattr(lb, "arcs", lambda image: contours)
    monkeypatch.setattr(lb, "boundary_points", lambda pair: pair["points"])
    monkeypatch.setattr(lb, "distance_field", lambda image: np.ones(image.shape[:2]))
    def solve(focal, reference):
        k = K.copy()
        k[0, 0] = k[1, 1] = focal
        _, _, result = lb.refine(pairs, k, D, np.eye(4), "equidistant", max_nfev=1,
                                 common_domain=True, sampling=reference)
        return result["selection_sha256"]
    assert solve(220., None) != solve(340., None)
    assert solve(220., sampling) == solve(340., sampling)
    points, weights = lb.select_boundaries(cloud, (480, 640), sampling)
    assert 20 <= len(points) < len(cloud)
    assert weights @ weights == pytest.approx(1.)
