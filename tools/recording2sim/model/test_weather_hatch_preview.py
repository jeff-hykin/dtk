import numpy as np
from weather_hatch_preview import hatch_gate


def test_edge_mode_has_no_shadow_leak_outside_band():
    distance=np.array([0.,.002,.005,.006,.02,np.inf])
    light=np.full(6,.1)
    mask=hatch_gate(distance,distance,light,.006,1.5,'convex')
    assert mask[0] == 1
    assert mask[1] > mask[2] > 0
    assert not mask[3:].any()
    assert (hatch_gate(distance,distance,light,.006,1.5,'surface')[3:] > 0).all()


def test_convex_filter_and_falloff_are_independent():
    crease=np.array([.001,.001]);convex=np.array([np.inf,.003]);light=np.ones(2)
    a=hatch_gate(crease,convex,light,.006,1,'convex')
    b=hatch_gate(crease,convex,light,.006,2,'convex')
    assert a[0] == b[0] == 0 and 0 < b[1] < a[1]
    assert (hatch_gate(crease,convex,light,.006,2,'crease') > 0).all()


def test_original_uv_repeat_and_distinct_source_coordinates():
    from weather_hatch_preview import sample_albedo
    image=np.array([[[255,0,0],[0,255,0]],[[0,0,255],[255,255,255]]],np.uint8)
    clean=sample_albedo(image,np.array([[1.25,.75]]),repeat_u=True)
    worn=sample_albedo(image,np.array([[.75,.25]]))
    assert np.array_equal(clean,[[1,0,0]])
    assert np.array_equal(worn,[[1,1,1]])


def test_zero_hatch_uses_selected_baseline_without_added_marks():
    import io
    from PIL import Image
    from weather_hatch_preview import render
    cache=dict(size=1,valid=np.ones((1,1),bool),u=np.array([0.]),v=np.array([0.]),
        footprint=.001,illum=np.array([.8]),distance=np.array([0.]),convex_distance=np.array([0.]),
        clean_color=np.array([[.9,.8,.7]]),color=np.array([[.2,.3,.4]]))
    for base,key in [('clean','clean_color'),('worn','color')]:
        png,_=render(cache,{'strength':0,'base':base})
        actual=np.asarray(Image.open(io.BytesIO(png)))[0,0]
        assert np.array_equal(actual,(cache[key][0]*.8*255).astype(np.uint8))


def test_live_wear_is_independent_and_leaves_panel_center_clean():
    import io
    from PIL import Image
    from weather_hatch_preview import render
    cache=dict(size=2,valid=np.ones((2,2),bool),u=np.zeros(4),v=np.zeros(4),
        position=np.zeros((4,3)),footprint=.0002,illum=np.ones(4),
        distance=np.array([0.,.1,.1,.1]),convex_distance=np.array([0.,.1,.1,.1]),
        clean_color=np.full((4,3),.9),color=np.full((4,3),.2))
    clean,_=render(cache,{'strength':0,'wear_amount':0})
    worn,_=render(cache,{'strength':0,'wear_amount':1,'wear_breakup':0,'wear_seed':2})
    a=np.asarray(Image.open(io.BytesIO(clean))).reshape(-1,3)
    b=np.asarray(Image.open(io.BytesIO(worn))).reshape(-1,3)
    assert not np.array_equal(a[0],b[0])
    assert np.array_equal(a[1:],b[1:])


def test_progressive_raster_dimensions_framing_and_cancellation():
    import pytest
    from weather_hatch_preview import prepare
    points=np.array([[0.,0,0],[0,.1,0],[0,0,.1]])
    scene=dict(points=points,counts=np.array([3]),indices=np.array([0,1,2]),
        triangles=[np.array([0,1,2])],tuv=[np.array([[0,0],[1,0],[0,1]])],
        clean_tuv=[np.array([[0,0],[1,0],[0,1]])],faces=[0],
        image=np.full((2,2,3),200,np.uint8),cleanimage=np.full((2,2,3),200,np.uint8),
        edges=(points[[0]],points[[1]],np.array([60.]),np.array([[0,0]])))
    with pytest.raises(InterruptedError):
        prepare(size=64,scene=scene,cancelled=lambda:True)
    low=prepare(size=64,scene=scene);high=prepare(size=128,scene=scene)
    assert low['valid'].shape==(64,64) and high['valid'].shape==(128,128)
    for axis in [0,1]:
        a=np.where(low['valid'])[axis]/64;b=np.where(high['valid'])[axis]/128
        assert abs(a.min()-b.min())<=1/64 and abs(a.max()-b.max())<=1/64


def test_adaptive_ink_uses_source_brightness_and_explicit_override():
    from weather_hatch_preview import contrast_ink
    source=np.array([[.04,.04,.04],[.9,.9,.9]])
    target=contrast_ink(source)
    assert (target[0]>.6).all() and (target[1]<.05).all()
    assert np.array_equal(contrast_ink(source,'dark')[0],contrast_ink(source,'dark')[1])
    assert np.array_equal(contrast_ink(source,'light')[0],contrast_ink(source,'light')[1])


def test_adaptive_hatch_lightens_dark_edges_without_bleaching_center():
    import io
    from PIL import Image
    from weather_hatch_preview import render
    cache=dict(size=2,valid=np.ones((2,2),bool),u=np.full(4,.01),v=np.zeros(4),
        position=np.zeros((4,3)),footprint=.0002,illum=np.full(4,.8),
        distance=np.array([0.,.1,.1,.1]),convex_distance=np.array([0.,.1,.1,.1]),
        clean_color=np.full((4,3),.04),color=np.full((4,3),.04))
    clean,_=render(cache,{'strength':0})
    light,_=render(cache,{'strength':1,'angle':0,'contrast':'adaptive'})
    dark,_=render(cache,{'strength':1,'angle':0,'contrast':'dark'})
    arrays=[np.asarray(Image.open(io.BytesIO(p))).reshape(-1,3) for p in [clean,light,dark]]
    assert (arrays[1][0]>arrays[2][0]+50).all()
    assert np.array_equal(arrays[0][1:],arrays[1][1:])
