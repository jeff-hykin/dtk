"""The traffic's walkways against the ground people walk on: every walkway centreline point (dimos sim2's traffic map,
the z an agent walking there is given) against the street layer's drawn ground straight under or over it (the
surface nearest in z, so a deck or awning above does not count). A point more than --tol m off it floats or sinks
the people walking there.

usage: walkway_ground_check.py TRAFFIC_OR_SCENE.usda --street STREET.usda [--tol 0.15] [--json OUT]
Run with the dimos venv's python (it imports dimos.packages.sim2.traffic.map). Exit 1 when any point is off the
ground by more than --tol; points with no drawn ground under them are listed, not failed (a hole is the street's own
check: ground_collision_check.py).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

OVERLAYS = ("joints", "wells", "covers", "paint", "decal")


def ground_mesh(street: Path):
    """The street layer's drawn ground (its visual meshes but the overlays) as one trimesh."""
    import trimesh
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(street))
    xc = UsdGeom.XformCache()
    verts, faces, off = [], [], 0
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if not prim.IsA(UsdGeom.Mesh) or "/visual/" not in path or any(o in path.rsplit("/", 1)[-1] for o in OVERLAYS):
            continue
        m = UsdGeom.Mesh(prim)
        pts = np.asarray(m.GetPointsAttr().Get() or [], float)
        counts = np.asarray(m.GetFaceVertexCountsAttr().Get() or [], int)
        if not len(pts) or not len(counts):
            continue
        M = np.asarray(xc.GetLocalToWorldTransform(prim), float)
        idx = np.asarray(m.GetFaceVertexIndicesAttr().Get(), int)
        starts = np.r_[0, np.cumsum(counts)[:-1]]
        tris = [(idx[s], idx[s + k], idx[s + k + 1]) for s, c in zip(starts, counts) for k in range(1, c - 1)]
        verts.append(pts @ M[:3, :3] + M[3, :3])
        faces.append(np.array(tris) + off)
        off += len(pts)
    return trimesh.Trimesh(np.vstack(verts), np.vstack(faces), process=False)


def height_above_ground(mesh, xyz: np.ndarray) -> np.ndarray:
    """Each point's z minus the drawn ground nearest it in z straight under or over it (NaN where none)."""
    from trimesh.ray.ray_triangle import RayMeshIntersector

    origins = xyz.copy()
    origins[:, 2] += 50.0
    hits, ray, _ = RayMeshIntersector(mesh).intersects_location(
        origins, np.tile([0.0, 0.0, -1.0], (len(xyz), 1)), multiple_hits=True)
    out = np.full(len(xyz), np.nan)
    for i in range(len(xyz)):
        d = xyz[i, 2] - hits[ray == i, 2]
        if len(d):
            out[i] = d[np.argmin(np.abs(d))]
    return out


def main() -> int:
    try:
        from dimos.sim2.traffic.map import TrafficMap
    except ModuleNotFoundError:  # dimos before its packages were flattened
        from dimos.packages.sim2.traffic.map import TrafficMap

    ap = argparse.ArgumentParser()
    ap.add_argument("traffic", type=Path)
    ap.add_argument("--street", type=Path, required=True)
    ap.add_argument("--tol", type=float, default=0.15)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    mesh = ground_mesh(a.street)
    report, off_total, points = {}, 0, 0
    for w in TrafficMap.from_usd(a.traffic).walkways:
        dz = height_above_ground(mesh, w.centerline)
        off = np.nonzero(np.abs(dz) > a.tol)[0]
        none = np.nonzero(np.isnan(dz))[0]
        off_total += len(off)
        points += len(dz)
        report[w.name] = {
            "points": len(dz), "off": len(off), "no_ground": len(none),
            "worst": float(np.nanmax(np.abs(dz))) if np.isfinite(dz).any() else None,
            "off_points": [[*map(float, w.centerline[i].round(2)), float(round(dz[i], 2))] for i in off[:50]],
            "no_ground_points": [[*map(float, w.centerline[i].round(2))] for i in none[:50]],
        }
        print(f"{w.name}: {len(dz)} points, {len(off)} more than {a.tol} m off the drawn ground (worst "
              f"{report[w.name]['worst']}), {len(none)} with no drawn ground under them")
        for x, y, z, d in report[w.name]["off_points"][:10]:
            print(f"    ({x}, {y}, {z}) is {d:+.2f} m off")
    if a.json:
        a.json.write_text(json.dumps({"tol": a.tol, "points": points, "off": off_total, "walkways": report}, indent=1))
    print(f"walkway_ground_check: {off_total} of {points} walkway points more than {a.tol} m off the ground")
    return 1 if off_total else 0


if __name__ == "__main__":
    raise SystemExit(main())
