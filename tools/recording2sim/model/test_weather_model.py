"""Small geometry and input-safety checks; real Blender/M20 bakes are the integration proof."""
import numpy as np
import pytest
from weather_model import parse_args, signed_edges, Noise3, weather, edge_highlight


def test_curvature_distinguishes_convex_and_concave():
    # A closed tetrahedron: all six bends are convex; reversing it makes them concave.
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    for indices, sign in [(faces, 1), (faces[:, ::-1], -1)]:
        _, _, bend = signed_edges(points, np.full(4, 3), indices.ravel(), 1e-6, np.ones(4))
        assert len(bend) == 6
        assert (bend * sign > 60).all()


def test_seed_is_repeatable_but_changes_pattern():
    points = np.random.default_rng(9).random((100, 3))
    assert np.array_equal(Noise3(3)(points), Noise3(3)(points))
    assert not np.allclose(Noise3(3)(points), Noise3(4)(points))


def test_refuses_invalid_scale_and_existing_output(tmp_path):
    with pytest.raises(SystemExit):
        parse_args(["model.usda", "--out", "out", "--noise-scale", "0"])
    src = tmp_path / "src"
    src.mkdir()
    model = src / "model.usda"
    model.write_text("#usda 1.0")
    out = tmp_path / "out"
    out.mkdir()
    sentinel = out / "keep.txt"
    sentinel.write_text("keep")
    with pytest.raises(SystemExit, match="already exists"):
        weather(parse_args([str(model), "--out", str(out)]))
    assert sentinel.read_text() == "keep"
    with pytest.raises(SystemExit, match="separate"):
        weather(parse_args([str(model), "--out", str(src)]))
    assert model.read_text() == "#usda 1.0"


def test_light_wear_does_not_chalk_unworn_black_plastic():
    # Corners with wear disabled or outside the breakup mask must retain their
    # original colour. Even a fully exposed worn corner stays close to dark paint.
    paint = np.full((3, 3), 0.01, np.float32)
    result = edge_highlight(paint, np.ones(3), np.ones(3),
                            np.array([0., 1., 1.]), np.array([1., 0., 1.]))
    assert np.array_equal(result[:2], paint[:2])
    assert (result[2] > paint[2]).all() and (result[2] < 0.04).all()


@pytest.mark.parametrize("knob,value", [("--noise-scale", "nan"),
    ("--underlayer-color", "1,2"), ("--grime-color", "0,0,256"),
    ("--edge-light", "inf"), ("--threads", "0")])
def test_rejects_nonfinite_and_malformed_inputs(knob, value):
    with pytest.raises(SystemExit):
        parse_args(["model.usda", "--out", "out", knob, value])


def test_profile_notches_cannot_create_chips_away_from_edges():
    from weather_model import edge_strip
    pos=np.random.default_rng(3).uniform(-1,1,(100,3))
    chips,_=edge_strip(np.full(100,.1),pos,np.ones(100),1)
    assert np.count_nonzero(chips)==0
    chips,_=edge_strip(np.zeros(100),pos,np.zeros(100),1)
    assert np.count_nonzero(chips)==0


def test_scratch_normal_groove_direction_and_zero_strength():
    from weather_model import blend_relief_normal
    base = np.tile([0., 0., 1.], (3, 1))
    result = blend_relief_normal(base, np.array([-1., 0., 1.]), np.zeros(3), .2)
    assert result[0, 0] > 0 and result[2, 0] < 0
    assert np.allclose(np.linalg.norm(result, axis=1), 1)
    assert (result[:, 2] > .9).all()  # shallow grooves, not huge dents
    assert np.array_equal(blend_relief_normal(base, np.ones(3), np.ones(3), 0), base)
    result = blend_relief_normal(base, np.zeros(3), np.ones(3), .2)
    assert (result[:, 1] > 0).all()  # image-down gradient becomes tangent +v


def test_exact_edge_distance_excludes_flat_and_concave_edges():
    from weather_model import incident_edge_distance, edge_strip
    a = np.array([[0,0,0], [0,.1,0], [0,.2,0]], float)
    b = a + [1,0,0]
    edges = a,b,np.array([90,0,-90]),np.array([[0,1],[2,3],[4,5]])
    p = np.array([[.5,0,0],[.5,.001,0],[.5,.1,0],[.5,.2,0]])
    distance = incident_edge_distance(p,np.array([0,0,2,4]),edges)
    assert np.allclose(distance[:2],[0,.001]) and np.isinf(distance[2:]).all()
    coverage,_ = edge_strip(distance,p,np.ones(4),0,width=.003)
    assert coverage[0] > 0 and np.all(coverage[2:] == 0)


def test_coplanar_triangulation_does_not_create_internal_edges():
    points=np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0]],float)
    a,b,bend=signed_edges(points,np.array([3,3]),np.array([0,1,2,0,2,3]),1e-6,np.ones(2))
    assert len(a)==4  # open outer perimeter only, no triangle diagonal


def test_internal_neighbor_edge_cannot_stamp_unrelated_face():
    from weather_model import incident_edge_distance
    a=np.array([[0.,0.,0.]]);b=np.array([[1.,0.,0.]])
    edges=(a,b,np.array([90]),np.array([[0,1]]))
    p=np.array([[.5,.001,0],[.5,.001,0]])
    d=incident_edge_distance(p,np.array([0,2]),edges)
    assert np.isclose(d[0],.001) and np.isinf(d[1])


def test_edge_coverage_antialias_preserves_strip_width():
    from weather_model import edge_strip
    # Fixed phase away from notches: 50% contour stays at the authored width.
    pos=np.zeros((5,3));amount=np.ones(5);width=.002
    effective=width*1.3
    distances=effective+np.array([-.002,-.0005,0,.0005,.002])
    narrow,_=edge_strip(distances,pos,amount,1,width,footprint=.0003)
    aa,_=edge_strip(distances,pos,amount,1,width,footprint=.002)
    assert np.isclose(narrow[2],.5) and np.isclose(aa[2],.5)
    assert np.allclose(aa,[1,.75,.5,.25,0])
    assert np.isclose(aa[1]+aa[3],1)  # balanced coverage, not a dilated band


def test_rubber_patch_response_is_dark_nonmetal_and_optional():
    from weather_model import rubber_patch_response, rgb
    color=np.tile(rgb("26,26,26"),(3,1));rough=np.full(3,.88)
    same,r0=rubber_patch_response(color,rough,np.ones(3),np.ones(3),0)
    assert np.array_equal(same,color) and np.array_equal(r0,rough)
    weathered,r=rubber_patch_response(color,rough,np.array([-1,0,1]),np.array([1,0,-1]),.8)
    assert not np.allclose(weathered,color)
    assert weathered.max()<.08 and r.min()>=.75 and r.max()<=1


def test_corner_guard_does_not_fill_triangle_centres():
    from weather_model import bounded_strip_width, edge_strip
    radius=np.array([.0001,.0006,.002,.01]);foot=np.full(4,.0005)
    width,resolved=bounded_strip_width(radius,foot,.0008)
    assert not resolved[0] and resolved[1:].all()
    coverage,_=edge_strip(radius,np.zeros((4,3)),np.ones(4),1,width,foot)
    assert not np.any(coverage[resolved])


def test_partial_edge_coverage_leaves_long_clean_stretches():
    from weather_model import edge_strip
    pos=np.zeros((2000,3));pos[:,0]=np.linspace(0,1,2000)
    c,_=edge_strip(np.zeros(2000),pos,np.full(2000,.48),1,.0008,.0005,.35)
    assert 0 < np.count_nonzero(c)/len(c) < .35
