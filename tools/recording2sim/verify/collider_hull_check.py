"""Colliders whose convex hull covers walkable ground they do not: MuJoCo collides a mesh as its convex hull (and the
sim's lidar sees that hull), so a concave or sparse collider roofs or walls in the ground around it. For every collider
mesh of the composed scene, the part of its xy hull its own faces do not cover is tested against the street's drawn
ground (road, sidewalk, filler); over one map voxel of that ground covered by hull alone is a problem. And no collider
may span over the road above the robot's height (a roof over the street: a ceiling fitted past the hall it stands for;
the robot's height is its USD's, --robot, the M20's by default), over one voxel of it.

usage: collider_hull_check.py SCENE.usda [--map map_points.npz] [--robot m20.usda] [--json OUT]
       [--instead LIVE_LAYER STAGED_LAYER]  (a generator's gate: the scene with its staged layer in place of its live one)
exit 1 when any collider's hull covers ground it does not.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np


def faces_xy(prim, xc):
    from pxr import UsdGeom

    m = UsdGeom.Mesh(prim)
    pts = np.asarray(m.GetPointsAttr().Get() or [], float)
    counts = np.asarray(m.GetFaceVertexCountsAttr().Get() or [], int)
    if not len(pts) or not len(counts):
        return None, None
    M = np.asarray(xc.GetLocalToWorldTransform(prim), float)
    w = pts @ M[:3, :3] + M[3, :3]
    idx = np.asarray(m.GetFaceVertexIndicesAttr().Get(), int)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    return w, [w[idx[s:s + c]] for s, c in zip(starts, counts)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scene", type=Path)
    ap.add_argument("--map", type=Path, default=None)
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--robot", type=Path, default=None)
    ap.add_argument("--instead", type=Path, nargs=2, default=None)
    a = ap.parse_args()
    from pxr import Usd, UsdGeom, UsdPhysics
    from shapely import STRtree
    from shapely.geometry import MultiPoint, Polygon
    from shapely.ops import unary_union

    tol = float(np.load(a.map or a.scene.resolve().parents[1] / "map_points.npz")["voxel_size"])
    import importlib.util

    robot = Usd.Stage.Open(str(a.robot or Path(importlib.util.find_spec("dimos").submodule_search_locations[0]) / "packages" / "m20" / "assets" / "m20.usda"))
    robot_h = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"]).ComputeWorldBound(robot.GetDefaultPrim()).ComputeAlignedRange().GetMax()[2]
    st = Usd.Stage.Open(str(a.scene))
    if a.instead:
        live_layer, staged = a.instead
        st.MuteLayer(str(live_layer.resolve()))
        st.GetSessionLayer().subLayerPaths.append(str(staged.resolve()))
    root = st.GetDefaultPrim().GetName()
    xc = UsdGeom.XformCache()
    # the walkable ground: the street layer's drawn ground at the level the scene shows
    vis = next((v for v in (st.GetPrimAtPath(f"/{root}/ground/street/{lv}/visual") for lv in ("low", "medium", "high")) if v and v.IsActive()), None)
    ground, road, road_pts = [], [], []
    for p in (vis.GetChildren() if vis else []):
        if p.IsA(UsdGeom.Mesh):
            _, faces = faces_xy(p, xc)
            polys = [Polygon(f[:, :2]).buffer(0) for f in faces or [] if len(f) >= 3]
            ground += polys
            if p.GetName() in ("asphalt", "gutter"):
                road += polys
                road_pts += [f for f in faces or []]
    ground = [g for g in ground if g.area > 0]
    tree = STRtree(ground)
    road = unary_union([g for g in road if g.area > 0])
    road_pts = np.concatenate(road_pts) if road_pts else np.zeros((0, 3))
    hits = {}
    for p in st.Traverse():
        path = str(p.GetPath())
        if not p.HasAPI(UsdPhysics.CollisionAPI) or not p.IsA(UsdGeom.Mesh) or "/ground/street/" in path or "/spawns/" in path:
            continue
        w, faces = faces_xy(p, xc)
        if w is None:
            continue
        hull = MultiPoint(w[:, :2]).convex_hull
        if hull.geom_type != "Polygon" or hull.area <= tol * tol:
            continue
        own = unary_union([Polygon(f[:, :2]).buffer(0) for f in faces if len(f) >= 3])
        # spanning the road over the robot's head: a ceiling or beam over the street
        over_road = hull.intersection(road).area
        lo_, hi_ = w[:, :2].min(0), w[:, :2].max(0)
        under = road_pts[(road_pts[:, :2] >= lo_).all(1) & (road_pts[:, :2] <= hi_).all(1), 2]
        if over_road > tol * tol and len(under) and w[:, 2].min() > under.max() + robot_h:
            hits[path] = {"hull_m2": round(hull.area, 1), "own_m2": round(own.area, 1), "over_road_m2": round(over_road, 1)}
            continue
        extra = hull.difference(own.buffer(tol))
        if extra.area <= tol * tol:
            continue
        over = sum(extra.intersection(ground[k]).area for k in tree.query(extra))
        if over > tol * tol:
            hits[path] = {"hull_m2": round(hull.area, 1), "own_m2": round(own.area, 1), "ground_under_hull_only_m2": round(over, 1)}
    for path, h in sorted(hits.items(), key=lambda x: -max(x[1].values())):
        print(f"{path}: " + ", ".join(f"{k} {v}" for k, v in h.items()))
    print(f"{len(hits)} collider(s) whose hull covers walkable ground they do not")
    if a.json:
        a.json.write_text(json.dumps(hits, indent=1))
    sys.exit(1 if hits else 0)


if __name__ == "__main__":
    main()
