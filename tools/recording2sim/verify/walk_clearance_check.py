"""What the sim robot would collide with where the recording's robot walked: every collider of the composed scene
(walls, roll-ups, dock fills, objects; not the street ground it walks on) tested triangle by triangle against the robot's
body at every step of the recorded walk (traj.npz camera poses). The body is the M20's (its USD's bounds, placed so its
front camera is at the recorded camera, facing where the camera faced), shrunk by the map's voxel size. The robot was
there, so a collider through it is wrong, unless the map's rules allow its kind (RULES: {"allow": [layout piece or object kinds]},
e.g. doors and roll-ups, which a robot walks through and closes behind it).

usage: walk_clearance_check.py SCENE.usda --rules RULES.json [--traj traj.npz] [--map map_points.npz] [--robot m20.usda]
       [--pieces pieces.json] [--json OUT] [--only LAYER.usda]  (a staged layer tested on its own: a generator's gate)
exit 1 when any collider is in the robot's way.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
from vehicle_space import _body, triangles_in_vehicle  # noqa: E402

# not what the robot could walk into: traffic, paint, decals, the sky and far city
SKIP = ("lamps", "spawns", "traffic", "markings", "decals", "sky", "far", "night", "look", "Looks_high")


def robot_shape(usd: Path) -> dict:
    """The robot's body from its USD: xy box and height range relative to the front camera on the ground below it."""
    from pxr import Usd, UsdGeom

    st = Usd.Stage.Open(str(usd))
    # Hardware-only M20 USD keeps its collision geometry hidden with guide purpose.
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy", "guide"], False, True).ComputeWorldBound(st.GetDefaultPrim()).ComputeAlignedRange()
    if box.IsEmpty():
        raise ValueError(f"robot USD has no geometry for clearance bounds: {usd}")
    cam = next(p for p in st.Traverse() if p.GetName() == "front_camera")
    c = UsdGeom.Xformable(cam).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()
    lo, hi = np.array(box.GetMin()), np.array(box.GetMax())
    # body x (forward) and y relative to the camera; heights relative to the camera's
    return {"x": (lo[0] - c[0], hi[0] - c[0]), "y": (lo[1], hi[1]), "z": (lo[2] - c[2], hi[2] - c[2])}


def walk_bodies(traj: Path, shape: dict, tol: float) -> list[dict]:
    """The body at each step of the walk where the camera moved at least the voxel size since the last kept step."""
    T = np.load(traj)["T_map_cam"]
    out, last = [], None
    for M in T:
        p = M[:3, 3]
        if last is not None and np.linalg.norm(p - last) < tol:
            continue
        last = p
        # the optical frame looks along its z: the robot's heading is that axis on the ground
        f = M[:3, 2][:2]
        if np.linalg.norm(f) < 1e-6:
            continue
        f = f / np.linalg.norm(f)
        left = np.array([-f[1], f[0]])
        corners = [p[:2] + f * x + left * y for x in shape["x"] for y in shape["y"]]
        pts = np.array([[*xy, p[2] + z] for xy in corners for z in shape["z"]])
        b = _body(pts, tol)
        if b is not None:
            b["at"] = [round(float(p[0]), 2), round(float(p[1]), 2)]
            out.append(b)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("scene", type=Path)
    ap.add_argument("--traj", type=Path, default=None)
    ap.add_argument("--map", type=Path, default=None)
    ap.add_argument("--robot", type=Path, default=None)
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--only", type=Path, default=None)
    ap.add_argument("--rules", type=Path, required=True)
    ap.add_argument("--pieces", type=Path, default=None)
    a = ap.parse_args()
    from pxr import Usd, UsdGeom, UsdPhysics

    live = a.scene.resolve().parent
    tol = float(np.load(a.map or live.parent / "map_points.npz")["voxel_size"])
    robot = a.robot or Path(importlib.util.find_spec("packages.m20").submodule_search_locations[0]) / "assets" / "m20.usda"
    bodies = walk_bodies(a.traj or live.parent / "traj.npz", robot_shape(robot), tol)
    lo_all = np.array([b["lo"] for b in bodies])
    hi_all = np.array([b["hi"] for b in bodies])
    # a staged layer is tested on its own (a generator's gate), else the whole composed scene
    st = Usd.Stage.Open(str(a.only or a.scene))
    root = st.GetDefaultPrim()
    allow = set(json.loads(a.rules.read_text()).get("allow", []))
    # layout pieces by name (their meshes) and by index (their colliders, c<index>)
    pieces = json.loads((a.pieces or live.parent / "model" / "layout" / "pieces.json").read_text())["pieces"]
    kind_of = {p["name"]: p["kind"] for p in pieces} | {f"c{i:05d}": p["kind"] for i, p in enumerate(pieces)}
    cache = UsdGeom.XformCache()
    hits: dict[str, list] = {}
    pred = Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)
    cube = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) / 2
    cube_tris = np.array([(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)])
    for top in root.GetChildren():
        if top.GetName() in SKIP:
            continue
        for p in Usd.PrimRange(top, pred):
            path = str(p.GetPath())
            if not p.HasAPI(UsdPhysics.CollisionAPI) or "/ground/street" in path:
                continue
            # a layout piece's kind by its name, an object's by its prim (things/<kind>_<id>)
            if any(kind_of.get(name, name.rsplit("_obj", 1)[0]) in allow for name in path.split("/")):
                continue
            if p.IsA(UsdGeom.Cube):
                pts, tri_idx = cube * UsdGeom.Cube(p).GetSizeAttr().Get(), cube_tris
            elif p.IsA(UsdGeom.Mesh):
                m = UsdGeom.Mesh(p)
                pts = np.asarray(m.GetPointsAttr().Get() or [], float)
                counts = np.asarray(m.GetFaceVertexCountsAttr().Get() or [], int)
                if len(pts) == 0 or len(counts) == 0:
                    continue
                idx = np.asarray(m.GetFaceVertexIndicesAttr().Get(), int)
                starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
                tri_idx = np.array([(idx[s], idx[s + k], idx[s + k + 1]) for s, c in zip(starts, counts) for k in range(1, c - 1)])
            else:
                continue
            xf = np.asarray(cache.GetLocalToWorldTransform(p), float)
            w = pts @ xf[:3, :3] + xf[3, :3]
            lo, hi = w.min(0), w.max(0)
            near = np.where((lo <= hi_all).all(1) & (hi >= lo_all).all(1))[0]
            if not len(near):
                continue
            tris = w[tri_idx]
            for i in near:
                if triangles_in_vehicle(tris, bodies[i]).any():
                    hits.setdefault(path, []).append(bodies[i]["at"])
    for path, at in sorted(hits.items()):
        print(f"{path}: in the robot's way at {len(at)} step(s), first at {at[0]}")
    print(f"{len(hits)} collider(s) where the recording's robot walked ({len(bodies)} steps of its body, tolerance {tol:.3f} m)")
    if a.json:
        a.json.write_text(json.dumps({"tolerance": tol, "steps": len(bodies), "hits": hits}, indent=1))
    sys.exit(1 if hits else 0)


if __name__ == "__main__":
    main()
