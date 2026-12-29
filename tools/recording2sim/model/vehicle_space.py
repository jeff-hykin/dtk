"""The space recorded vehicles fill, for the generators of static structure: a car was really there, so no wall piece,
facade detail or pillar goes through one (a wall bay with a car in it was an opening; a pillar through a parked truck
was found in the truck's own points).

A vehicle's body is every mesh of it (objects/objN.usda: its collision hull and its visual model, world space): its xy convex hull and height
range, both shrunk by a tolerance (the map's voxel size: nearer than one voxel is touching, not through). Its height
range reaches up by the most the live settle layer lifts it at any level (a level's street can sit higher), since the
rule holds at every level.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def _body(pts: np.ndarray, tol: float) -> dict | None:
    from shapely.geometry import MultiPoint

    if len(pts) < 4:
        return None
    hull = MultiPoint(pts[:, :2]).convex_hull.buffer(-tol, join_style="mitre")
    if hull.is_empty or hull.geom_type != "Polygon":
        return None
    xy = np.asarray(hull.exterior.coords)[:-1]
    if np.cross(xy[1] - xy[0], xy[2] - xy[1]) < 0:  # counter-clockwise: inside is left of every edge
        xy = xy[::-1]
    zlo, zhi = pts[:, 2].min() + tol, pts[:, 2].max() - tol
    return {"tol": tol, "hull": xy, "zlo": zlo, "zhi": zhi, "lo": np.r_[xy.min(0), zlo], "hi": np.r_[xy.max(0), zhi], "poly": hull}


def _prim_points(prim, cache) -> np.ndarray:
    from pxr import Usd, UsdGeom

    meshes = [p for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)) if p.IsA(UsdGeom.Mesh)]
    out = []
    for p in meshes:  # the visual model as well as the collision hull: the model can reach past the hull
        pts = np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get() or [], float)
        if len(pts):
            xf = np.asarray(cache.GetLocalToWorldTransform(p), float)
            out.append(pts @ xf[:3, :3] + xf[3, :3])
    return np.concatenate(out) if out else np.zeros((0, 3))


def load_vehicles(objects: Path | None, tol: float, prim=None, cache=None) -> list[dict]:
    """Every object built as a car (objects/obj*.json build "car") with its body; or the one composed `prim`."""
    from pxr import Usd, UsdGeom

    if prim is not None:
        b = _body(_prim_points(prim, cache or UsdGeom.XformCache()), tol)
        from object_names import oid_of

        return [dict(b, id=oid_of(prim))] if b else []
    out = []
    for f in sorted(Path(objects).glob("obj*.json")):
        d = json.loads(f.read_text())
        u = f.with_suffix(".usda")
        if d.get("build") != "car" or not u.exists():
            continue
        st = Usd.Stage.Open(str(u))
        b = _body(_prim_points(st.GetDefaultPrim(), UsdGeom.XformCache()), tol)
        if b:
            out.append(dict(b, id=d.get("id", f.stem)))
    return out


def settle_lifts(settle: Path) -> dict[str, float]:
    """Per object, the largest z the settle layer (layers/settle.usda: per-level translate overs) moves it up by."""
    import re

    lifts, cur = {}, None
    for line in settle.read_text().splitlines() if settle.exists() else []:
        if m := re.match(r'\s*over "(obj\w+)"', line):
            cur = m.group(1)
        elif cur and (m := re.search(r"xformOp:translate = \(([^)]*)\)", line)):
            lifts[cur] = max(lifts.get(cur, 0.0), float(m.group(1).split(",")[2]))
    return lifts


def load_for(sim_build: Path, objects: Path) -> list[dict]:
    """The vehicles a generator run must keep clear of: tolerance = the map's voxel size, lifted by the live settle
    layer of the workspace the sim build's inputs come from (scene_ws staging links them from it), when there is one."""
    npz = Path(sim_build) / "map_points.npz"
    out = load_vehicles(objects, float(np.load(npz)["voxel_size"]))
    lifts = settle_lifts(npz.resolve().parent / "live" / "layers" / "settle.usda")
    for v in out:
        v["zhi"] += lifts.get(v["id"], 0.0)
        v["hi"][2] = v["zhi"]
    return out


def triangles_in_vehicle(tris: np.ndarray, v: dict) -> np.ndarray:
    """Per triangle (T, 3, 3 world points): does any part of it lie inside the vehicle's body (xy hull x height range)?
    Each triangle is clipped by the hull's edges (Sutherland-Hodgman) and what is left is tested against the heights."""
    lo, hi = v["lo"], v["hi"]
    tlo, thi = tris.min(1), tris.max(1)
    cand = np.where((tlo <= hi).all(1) & (thi >= lo).all(1))[0]
    out = np.zeros(len(tris), bool)
    hull = v["hull"]
    edges = list(zip(hull, np.roll(hull, -1, 0)))
    for i in cand:
        poly = list(tris[i])
        for a, b in edges:
            d = b - a
            side = [d[0] * (p[1] - a[1]) - d[1] * (p[0] - a[0]) for p in poly]
            nxt = []
            for k in range(len(poly)):
                p, q, sp, sq = poly[k], poly[(k + 1) % len(poly)], side[k], side[(k + 1) % len(poly)]
                if sp >= 0:
                    nxt.append(p)
                if (sp >= 0) != (sq >= 0):
                    nxt.append(p + (q - p) * (sp / (sp - sq)))
            poly = nxt
            if not poly:
                break
        if poly:
            z = np.array([p[2] for p in poly])
            # the clipped piece is planar: its height span over the hull is [min z, max z]
            out[i] = z.min() < v["zhi"] and z.max() > v["zlo"]
    return out


def footprint_hits(xy: np.ndarray, zlo: float, zhi: float, vehicles: list[dict]) -> list[str]:
    """The vehicles a vertical prism (xy polygon or polyline, heights zlo..zhi) passes through: for a generator's own
    piece before it is meshed (a wall bay's base line, a pillar's square)."""
    from shapely.geometry import LineString, Polygon

    xy = np.asarray(xy, float)
    g = Polygon(xy) if len(xy) >= 3 else LineString(xy)
    return [v["id"] for v in vehicles if zlo < v["zhi"] and zhi > v["zlo"] and g.intersects(v["poly"])]
