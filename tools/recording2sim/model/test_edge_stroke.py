import numpy as np
from edge_stroke import convex_chains,sample_curves,curve_strokes


def test_connected_segments_share_arc_coordinates_and_keep_face_ownership():
    a=np.array([[0.,0,0],[.03,0,0],[0,.1,0]])
    b=a+np.array([[.03,0,0],[.03,0,0],[.08,0,0]])
    curves=convex_chains((a,b,np.array([90,90,0]),np.array([[0,0],[1,1],[2,2]])))
    assert len(curves['a'])==2
    assert curves['chain'][0]==curves['chain'][1]
    assert np.allclose(curves['total'],[.06])
    p=np.array([[.015,.0002,0],[.045,.0002,0],[.015,.0002,0]])
    distance,arc,ids,total=sample_curves(p,np.array([0,1,9]),curves)
    assert np.allclose(distance[:2],.0002) and np.isinf(distance[2])
    assert np.isclose(abs(arc[1]-arc[0]),.03)


def test_pressure_stroke_follows_curve_and_tapers_once():
    arc=np.linspace(0,.2,201)
    mask=curve_strokes(np.full(201,.0015),arc,np.zeros(201),np.full(201,.2),.0012,.0001)
    active=mask>.9
    assert active.any() and not active[0] and not active[-1]
    transitions=np.diff(np.r_[False,active,False].astype(int))
    assert (transitions==1).sum()==1 and (transitions==-1).sum()==1
    # At a slight offset from the centerline, only the thick middle remains.
    narrow=curve_strokes(np.full(201,.0024),arc,np.zeros(201),np.full(201,.2),.0012,.0001)
    assert narrow[90]>.9 and narrow[25]==0 and narrow[165]==0
    away=curve_strokes(np.full(201,.01),arc,np.zeros(201),np.full(201,.2),.0012,.0001)
    assert not away.any()


def test_micro_chain_and_concave_bends_are_excluded():
    a=np.array([[0.,0,0],[0,.1,0]]);b=a+np.array([[.01,0,0],[.05,0,0]])
    c=convex_chains((a,b,np.array([90,-90]),np.array([[0,0],[1,1]])))
    d,*_=sample_curves(np.array([[.005,0,0]]),np.array([0]),c)
    assert np.isinf(d[0])


def test_planar_patches_connect_triangles_not_disconnected_surfaces():
    from edge_stroke import planar_face_patches
    p=np.array([[0.,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,.001],[1,0,.001],[0,1,.001]])
    patch=planar_face_patches(p,np.array([3,3,3]),np.array([0,1,2,0,2,3,4,5,6]))
    assert patch[0]==patch[1] and patch[2]!=patch[0]


def test_distributed_runs_cover_complete_loop_and_remain_deterministic():
    from edge_stroke import distributed_pressure
    arc=np.linspace(0,.8,8000,endpoint=False);d=np.zeros(len(arc));total=np.full(len(arc),.8);chain=np.zeros(len(arc))
    a=distributed_pressure(d,arc,total,chain,.001,.0001,.7,.14)
    assert np.array_equal(a,distributed_pressure(d,arc,total,chain,.001,.0001,.7,.14))
    # Every quarter of the loop receives a run and retains a gap.
    for quarter in np.array_split(a,4):assert quarter.max()>.9 and quarter.min()==0
    fewer=distributed_pressure(d,arc,total,chain,.001,.0001,.3,.14)
    assert (fewer>.5).mean() < (a>.5).mean()
    assert not distributed_pressure(np.full(len(arc),.01),arc,total,chain,.001,.0001,.7,.14).any()


def test_generic_structural_contours_preserve_straight_two_point_edges():
    from edge_stroke import structural_contours
    points=np.array([[0.,0,0],[.1,0,0],[0,.1,0]])
    edges=(points[[0]],points[[1]],np.array([90.]),np.array([[0,0]]))
    curves=structural_contours(points,np.array([3]),np.array([0,1,2]),edges,np.array([0]))
    assert len(curves['total'])==1 and np.isclose(curves['total'][0],.1)
    assert np.allclose(curves['a'][:,1:],0)
