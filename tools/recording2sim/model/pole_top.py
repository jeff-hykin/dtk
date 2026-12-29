"""A pole's top as the lidar saw it, head and all: build_objects.py fits the pole's model to it (one uniform scale),
pole_top_check.py compares each placed pole's model top with it."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


def pole_top(points: np.ndarray, tree: cKDTree, xy, z: float, reach: float) -> float:
    """The top above ground z of the map points (tree: a cKDTree of their xy) within reach of the shaft at xy (a street
    light's reach is its arm: the head stands out over the road, above the shaft's own top): the highest 99th percentile
    of any cluster of 20+ points 0.25 m apart (a lidar ring's spacing at street range, as build_objects' trunk_at), so a
    few stray returns are not a top and a head of 70 points over a tree's 13000 is; 0.0 where nothing is seen."""
    p = points[tree.query_ball_point(np.asarray(xy, float)[:2], reach)]
    p = p[(p[:, 2] > z + 0.5) & (p[:, 2] < z + 15)]
    if len(p) < 20:
        return 0.0
    pairs = cKDTree(p).query_pairs(0.25, output_type="ndarray")
    _, label = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(p), len(p))), directed=False)
    tops = [float(np.percentile(p[label == k, 2], 99)) for k in np.flatnonzero(np.bincount(label) >= 20)]
    return max(tops) - z if tops else 0.0


def reach_of(dec: dict) -> float:
    """How far from its shaft a pole's top may stand: 0.4 m around the shaft, plus a street light's arm."""
    return 0.4 + float(dec.get("arm", 0.0))
