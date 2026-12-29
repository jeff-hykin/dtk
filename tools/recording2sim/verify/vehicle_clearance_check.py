"""Static structure through a recorded vehicle: the composed scene's static meshes (walls, facade detail, dock pillars,
buildings, other objects) tested triangle by triangle against every recorded vehicle's body (vehicle_space.py: its
meshes' world xy hull and height range, shrunk by the map's voxel size). Real cars were there, so a piece through one is wrong.

usage: vehicle_clearance_check.py SCENE.usda [--map map_points.npz] [--json OUT] [--near X Y R] [--street]
exit 1 when any vehicle is intersected.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
from vehicle_space import load_vehicles, triangles_in_vehicle  # noqa: E402
from object_names import oid_of  # noqa: E402

# not static structure: traffic, markings and decals, the sky and far city (things/: every object but the vehicles)
SKIP = ("lamps", "spawns", "traffic", "markings", "decals", "sky", "far", "night", "look", "Looks_high")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scene", type=Path)
    ap.add_argument("--map", type=Path, default=None)
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--near", type=float, nargs=3, default=None)
    ap.add_argument("--street", action="store_true", help="also the street layer (ground/street: curbs, slabs)")
    a = ap.parse_args()
    from pxr import Usd, UsdGeom

    live = a.scene.parent
    tol = float(np.load(a.map or live.parent / "map_points.npz")["voxel_size"])
    vehicles = load_vehicles(live / "objects", tol)
    st = Usd.Stage.Open(str(a.scene))
    root = st.GetDefaultPrim()
    # the composed things/<kind>_<id> transform carries any placement over the build pose
    cache = UsdGeom.XformCache()
    things = st.GetPrimAtPath(root.GetPath().AppendChild("things"))
    by_id = {oid_of(c): c for c in (things.GetChildren() if things else [])}
    for v in vehicles:
        p = by_id.get(v["id"])
        if p:
            v.update(load_vehicles(None, tol, prim=p, cache=cache)[0], id=v["id"])
    ids = {v["id"] for v in vehicles}
    names = {by_id[i].GetName() for i in ids if i in by_id}
    if a.near:
        x, y, r = a.near
        vehicles = [v for v in vehicles if np.hypot(*(v["hull"].mean(0) - (x, y))) < r]
    hits: dict[str, list[str]] = {}
    pred = Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)
    for top in root.GetChildren():
        if top.GetName() in SKIP:
            continue
        for p in Usd.PrimRange(top, pred):
            if not p.IsA(UsdGeom.Mesh) or (top.GetName() == "things" and p.GetPath().pathElementCount > 2 and p.GetPath().GetPrefixes()[2].name in names):
                continue
            if not a.street and str(p.GetPath()).startswith(f"/{root.GetName()}/ground/street"):
                continue
            purpose = UsdGeom.Imageable(p).ComputePurpose()
            if purpose == UsdGeom.Tokens.guide:
                continue
            m = UsdGeom.Mesh(p)
            pts = np.asarray(m.GetPointsAttr().Get() or [], float)
            counts = np.asarray(m.GetFaceVertexCountsAttr().Get() or [], int)
            if len(pts) == 0 or len(counts) == 0:
                continue
            xf = np.asarray(cache.GetLocalToWorldTransform(p), float)
            w = pts @ xf[:3, :3] + xf[3, :3]
            lo, hi = w.min(0), w.max(0)
            near = [v for v in vehicles if (lo[:2] <= v["hi"][:2]).all() and (hi[:2] >= v["lo"][:2]).all() and lo[2] <= v["hi"][2] and hi[2] >= v["lo"][2]]
            if not near:
                continue
            idx = np.asarray(m.GetFaceVertexIndicesAttr().Get(), int)
            starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
            tris = np.array([(idx[s], idx[s + k], idx[s + k + 1]) for s, c in zip(starts, counts) for k in range(1, c - 1)])
            for v in near:
                if triangles_in_vehicle(w[tris], v).any():
                    hits.setdefault(v["id"], []).append(str(p.GetPath()))
    for vid, paths in sorted(hits.items()):
        print(f"{vid}: {len(paths)} piece(s): " + ", ".join(paths[:6]) + (" ..." if len(paths) > 6 else ""))
    print(f"{len(hits)} of {len(vehicles)} vehicles intersected by static geometry (tolerance {tol:.3f} m)")
    if a.json:
        a.json.write_text(json.dumps({"tolerance": tol, "vehicles": len(vehicles), "hits": hits}, indent=1))
    sys.exit(1 if hits else 0)


if __name__ == "__main__":
    main()
