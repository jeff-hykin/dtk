import numpy as np
from calibration.edges import failure_counts, paired_regions, regional_summary


def test_reasons_distinguish_overlapping_failures_and_unscored_frames():
    good = dict(median_px=5., occupied_cells=11, peripheral_points=30, better_than_all_controls=True)
    rows = [good, dict(good, median_px=6.), dict(good, median_px=6., occupied_cells=8),
            dict(good, peripheral_points=2, better_than_all_controls=False), dict(status="insufficient_edges")]
    report = failure_counts(rows, 6)
    assert report['any_failure'] == 5
    assert report['by_reason'] == dict(median=2, grid=1, periphery=1, controls=1, unscored=2)
    assert report['only_reason'] == dict(median=1, grid=0, periphery=0, controls=0, unscored=2)


def test_paired_regions_keep_baseline_membership_when_pixels_cross_boundary():
    distance = np.abs(np.arange(200, dtype=float)[None, :] - 100).repeat(120, axis=0)
    before = np.array([[100., 60.], [180., 60.]])
    after = before[::-1].copy()
    stats = paired_regions(before, after, distance)
    assert stats["center"]["before_px"] == stats["periphery"]["after_px"] == 0
    assert stats["periphery"]["before_px"] == stats["center"]["after_px"] == 80
    empty = paired_regions(before[:1], after[:1], distance)
    assert empty["periphery"]["after_px"] is None
    result = regional_summary([dict(paired_regions=x) for x in (stats, empty)])
    assert result["center"]["frames"] == 2 and result["center"]["after_failed_points"] == 2
    assert result["periphery"]["points"] == result["periphery"]["before_failed_points"] == 1
