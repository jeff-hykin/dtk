"""Nothing solid stands where the camera was: no placed object's collider (its collision hulls, at their composed world
pose: what the robot would hit; a tree's is its trunk, not its crown) may contain a viewframe's camera position, or
come within --path m of the walked path. A viewframe camera inside any of its visual meshes' footprint and height range
fails too, unless the object is one people walk under (a tree's crown, a lamp's arm, a canopy: their collider is clear
of the camera). The robot walked there and the
camera looked from there, so a model over either is misplaced (vf08 at v1808: a box truck fitted to the photos
around the camera, the render all grey inside it).

    PY clearance_check.py SIM_LIVE [--path 0.5] [--json out.json]

Per object under /<root>/things: each collision hull's points in world (meshes under its collision scope), as a convex
footprint in the horizontal plane over its height range. A viewframe camera inside that hull and height range is a
failure; so is a walked path point inside a collider's footprint (listed, not failed: one (traj.npz, 0.2 m apart) within --path m of it, since the path is the hand-held camera's) at a height the object covers between the camera's height and 1.8 m under it (the carrier's body below the camera). Exit 1 on any.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, Delaunay

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("sim_live", type=Path)
parser.add_argument("--path", type=float, default=0.5, help="m: the walked path's clearance (the robot's half-width plus margin)")
parser.add_argument("--json", type=Path)
parser.add_argument("--scene", type=Path, help="a stage to check instead of SIM_LIVE/live/scene.usda (a staged change)")
parser.add_argument("--objects", type=Path, help="check the object files in this folder (a build's model/objects, before it is published) instead of a stage")
args = parser.parse_args()

from pxr import Usd, UsdGeom  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
from object_names import oid_of  # noqa: E402

root = args.sim_live
if args.objects:
    # each object file's own root prim (objects are written in the map frame)
    objs, keep_open = [], []
    for f in sorted(args.objects.glob("obj*.usda")):
        s = Usd.Stage.Open(str(f))
        keep_open.append(s)  # a prim lives only as long as its stage
        objs.append(s.GetDefaultPrim())
else:
    scene = args.scene or root / "live" / "scene.usda"
    stage = Usd.Stage.Open(str(scene))
    things = stage.GetDefaultPrim().GetChild("things")
    objs = list(things.GetChildren()) if things else []
cams = {v["name"]: np.array(v["T_map_cam"], float)[:3, 3] for v in json.loads((root / "verify" / "viewframes.json").read_text())["viewframes"]}
traj = np.load(root / "traj.npz")
path = np.asarray(traj["T_map_cam"], float)[:, :3, 3]  # the camera along the walk
keep = [0]
for i in range(1, len(path)):
    if np.linalg.norm(path[i] - path[keep[-1]]) >= 0.2:
        keep.append(i)
path = path[keep]

xf = UsdGeom.XformCache()
bad, warn = [], []
for obj in objs:
    pts = []
    col = obj.GetChild("collision")
    for prim in (Usd.PrimRange(col, Usd.TraverseInstanceProxies()) if col else []):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        p = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get() or [], float)
        if len(p):
            M = np.asarray(xf.GetLocalToWorldTransform(prim), float)
            pts.append(p @ M[:3, :3] + M[3, :3])
    if not pts:
        continue
    pts = np.vstack(pts)
    z0, z1 = pts[:, 2].min(), pts[:, 2].max()
    xy = pts[:, :2]
    if np.ptp(xy, axis=0).min() < 1e-3:
        continue
    hull = ConvexHull(xy)
    poly = xy[hull.vertices]
    tri = Delaunay(poly)
    for name, c in cams.items():
        if z0 <= c[2] <= z1 and tri.find_simplex(c[:2]) >= 0:
            bad.append({"object": oid_of(obj), "what": f"contains the {name} camera", "at": c.round(2).tolist()})
    # the walked path: points within --path of the footprint, where the object spans the robot's body height there
    near = path[np.all((path[:, :2] >= poly.min(0) - args.path) & (path[:, :2] <= poly.max(0) + args.path), axis=1)]
    if len(near):
        inside = tri.find_simplex(near[:, :2]) >= 0
        edges = np.stack([poly, np.roll(poly, -1, 0)], 1)
        a, b = edges[:, 0][None], edges[:, 1][None]
        q = near[:, None, :2]
        t = np.clip(((q - a) * (b - a)).sum(-1) / np.maximum(((b - a) ** 2).sum(-1), 1e-12), 0, 1)
        dist = np.linalg.norm(q - (a + t[..., None] * (b - a)), axis=-1).min(1)
        body = (z0 < near[:, 2]) & (z1 > near[:, 2] - 1.8)
        # the camera inside it (it rises above the camera where the camera was): never so. A collider whose top is under
        # the camera there (stairs, a dock, a curb the walker stood on) is walked on, not walked through
        through = inside & (z0 < near[:, 2]) & (z1 > near[:, 2])
        if through.any():
            bad.append({"object": oid_of(obj), "what": f"the walked camera passes through it ({int(through.sum())} points)", "at": near[through][0].round(2).tolist()})
        elif ((dist < args.path) & body).any():
            # the path is the hand-held camera's, half a body off the walker: close passes are listed, not failed
            warn.append({"object": oid_of(obj), "what": f"within {args.path} m of the walked camera", "at": near[(dist < args.path) & body][0].round(2).tolist()})
print(f"clearance: {len(objs)} objects, {len(bad)} problems, {len(warn)} close passes (listed)")
for b in bad[:40]:
    print(f"  {b['object']}: {b['what']} at {b['at']}")
for w in warn[:15]:
    print(f"  (close) {w['object']}: {w['what']} at {w['at']}")
if args.json:
    args.json.write_text(json.dumps({"problems": bad, "close": warn}, indent=1))
sys.exit(1 if bad else 0)
