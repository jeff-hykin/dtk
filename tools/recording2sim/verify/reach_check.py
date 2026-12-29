"""Whether the robot can get from a road into the centre of the walked loop, on a top-down grid: every collider of the
composed scene in the robot's height band over the ground blocks its cells (dilated by the robot's radius); a flood
fill from every road cell (ground.npz labels) and the robot spawn (<root>/spawns/robot) over the rest. The loop's
centre: inside the walk's loop (traj.npz) and behind the nearest laid wall's face (layout walls.json). Reports the
reachable centre (m2) and each way in (where the flood crosses from street to centre); --closures writes each way in
as a segment across it, which layout.py lays a wall along.

    PY reach_check.py SIM_LIVE [--cell 0.25] [--radius 0.3] [--band 0.2 1.0] [--png OUT] [--closures model/closures.json]

Exit code 1 when any of the centre is reachable.
"""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("sim_live", type=Path)
parser.add_argument("--cell", type=float, default=0.25)
parser.add_argument("--radius", type=float, default=0.3, help="robot radius (m)")
parser.add_argument("--band", type=float, nargs=2, default=[0.2, 1.0], help="robot body height band over the ground (m)")
parser.add_argument("--png", type=Path)
parser.add_argument("--closures", type=Path, help="write each way in as a segment across it (layout.py lays a wall along each)")
args = parser.parse_args()
sl = args.sim_live.resolve()


stage = Usd.Stage.Open(str(sl / "live" / "scene.usda"))
root = stage.GetDefaultPrim()
spawn = stage.GetPrimAtPath(root.GetPath().AppendPath("spawns/robot"))
start = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(spawn).ExtractTranslation())[:2]
g = np.load(sl / "ground.npz")
height, origin, gcell = g["height"].astype(float), g["origin_xy"].astype(float), float(g["cell"])
from scipy import ndimage  # noqa: E402
seen = np.isfinite(height)
_, (ni, nj) = ndimage.distance_transform_edt(~seen, return_indices=True)
height = height[ni, nj]
lo = origin
nx, ny = int(height.shape[0] * gcell / args.cell), int(height.shape[1] * gcell / args.cell)
blocked = np.zeros((nx, ny), np.uint8)
bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.guide, UsdGeom.Tokens.proxy, UsdGeom.Tokens.render])
skip = ("spawns", "traffic", "markings", "decals", "sky", "far", "night", "look", "lamps")
n = 0
for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
    rel = str(prim.GetPath().MakeRelativePath(root.GetPath()))
    if rel.split("/")[0] in skip:
        continue
    if not (prim.HasAPI(UsdPhysics.CollisionAPI) and prim.IsA(UsdGeom.Gprim)):
        continue
    box = bbox.ComputeWorldBound(prim)
    rng = box.GetRange()
    if rng.IsEmpty():
        continue
    m = np.array(box.GetMatrix())
    mn, mx = np.array(rng.GetMin()), np.array(rng.GetMax())
    corners = np.array([[x, y, z, 1] for x in (mn[0], mx[0]) for y in (mn[1], mx[1]) for z in (mn[2], mx[2])]) @ m
    xy = corners[:, :2]
    c = xy.mean(0)
    gi = np.clip(((c - lo) / gcell).astype(int), 0, np.array(height.shape) - 1)
    gz = height[gi[0], gi[1]]
    if corners[:, 2].max() < gz + args.band[0] or corners[:, 2].min() > gz + args.band[1]:
        continue
    hull = cv2.convexHull(((xy - lo) / args.cell).astype(np.float32)).astype(np.int32)[:, 0, ::-1]
    cv2.fillConvexPoly(blocked, hull, 1)
    n += 1
r = max(1, int(round(args.radius / args.cell)))
blocked = cv2.dilate(blocked, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
free = (blocked == 0).astype(np.uint8)
si = tuple(np.clip(((start - lo) / args.cell).astype(int), 0, [nx - 1, ny - 1]))
if not free[si]:
    print("the robot spawn is inside a collider (after the radius)")
_, lab = cv2.connectedComponents(free, connectivity=4)
# from any road: every free component holding a road cell (ground.npz labels), and the spawn's
road = np.zeros((nx, ny), bool)
gl = np.argwhere(g["labels"] == list(g["label_names"]).index("road"))
road[np.clip((gl[:, 0] * gcell / args.cell).astype(int), 0, nx - 1), np.clip((gl[:, 1] * gcell / args.cell).astype(int), 0, ny - 1)] = True
starts = set(np.unique(lab[road & (free > 0)]).tolist()) | {int(lab[si])}
reach = np.isin(lab, list(starts - {0}))
inside = np.ones((nx, ny), np.uint8)  # the loop's centre: inside the walk's loop and behind the walls (below)
# the block the walk went around: the footprints inside the walk's loop (the camera path closed on itself), not the
# buildings across the streets (far buildings with no colliders, never walked to)
walk = np.load(sl / "traj.npz")["T_map_cam"][:, :2, 3]
# the loop's inside: everything the walk's path encloses (not reached from the map's border without crossing the path)
path_px = np.zeros((nx, ny), np.uint8)
cv2.polylines(path_px, [((walk - lo) / args.cell).astype(np.int32)[:, ::-1]], False, 1, thickness=3)
_, lab_out = cv2.connectedComponents((path_px == 0).astype(np.uint8), connectivity=4)
border = set(np.unique(np.concatenate([lab_out[0], lab_out[-1], lab_out[:, 0], lab_out[:, -1]])).tolist())
loop = (~np.isin(lab_out, list(border)) & (path_px == 0)).astype(np.uint8)
inside &= loop
# behind the laid walls only: an OSM outline is the roof's, and under an overhang (an arcade, the parking levels) the
# ground floor's face stands metres inside it, with street in front of it; a cell is inside when it is behind the
# nearest wall line's face (the layout's walls.json, normals toward the street) by more than the robot's radius
walls = json.loads((sl / "model" / "layout" / "walls.json").read_text())["walls"]
cells = np.argwhere(inside > 0)
if len(cells):
    xy_c = cells * args.cell + lo + args.cell / 2
    best_d, best_s = np.full(len(cells), np.inf), np.zeros(len(cells))
    for w in walls:
        a_, b_ = np.array(w["f0"], float), np.array(w["f1"], float)
        t_ = np.clip((xy_c - a_) @ (b_ - a_) / max((b_ - a_) @ (b_ - a_), 1e-9), 0, 1)
        dist_ = np.linalg.norm(a_ + t_[:, None] * (b_ - a_) - xy_c, axis=1)
        side = (xy_c - a_) @ np.array(w["normal"], float)
        closer = dist_ < best_d
        best_d, best_s = np.where(closer, dist_, best_d), np.where(closer, side, best_s)
    front = best_s > -args.radius
    inside[cells[front, 0], cells[front, 1]] = 0
# a stretch the walk itself went through (a parking level under a building, a passage) is not the centre: drop every
# piece of it the walk's path touches
wcells = np.clip(((walk - lo) / args.cell).astype(int), 0, [nx - 1, ny - 1])
n_in, lab_in = cv2.connectedComponents(inside, connectivity=8)
walked_on = set(np.unique(lab_in[wcells[:, 0], wcells[:, 1]]).tolist()) - {0}
print(f"loop centre: {int((inside > 0).sum() * args.cell ** 2)} m2 behind the walls, " + ", ".join(
    f"{int((lab_in == k).sum() * args.cell ** 2)} m2 walked through" for k in sorted(walked_on)))
inside[np.isin(lab_in, list(walked_on))] = 0
leak = reach & (inside > 0)
print(f"{n} colliders in the robot's band; {int(reach.sum() * args.cell ** 2)} m2 reachable from the spawn; "
      f"{int(leak.sum() * args.cell ** 2)} m2 of it in the loop's centre")
if leak.any():
    lab2, k = ndimage.label(leak)
    for i in range(1, k + 1):
        cells = np.argwhere(lab2 == i)
        if len(cells) * args.cell ** 2 >= 4:
            c = cells.mean(0) * args.cell + lo
            print(f"  {len(cells) * args.cell ** 2:.0f} m2 around ({c[0]:.1f}, {c[1]:.1f})")
# where the robot gets in: reachable cells on a footprint's edge (inside, next to a reachable cell outside), clustered
edge = leak & (cv2.dilate((reach & (inside == 0)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
lab3, k3 = ndimage.label(cv2.dilate(edge.astype(np.uint8), np.ones((5, 5), np.uint8)))
doors = []
for i in range(1, k3 + 1):
    cells = np.argwhere((lab3 == i) & edge)
    if len(cells):
        doors.append((len(cells) * args.cell, cells.mean(0) * args.cell + lo))
print(f"{len(doors)} ways in (footprint edge stretches the robot crosses):")
for w_, c in sorted(doors, key=lambda d: -d[0])[:40]:
    print(f"  {w_:.1f} m at ({c[0]:.1f}, {c[1]:.1f})")
if args.closures:
    # each way in as a segment across it: the line through its crossing cells (their principal axis), end to end
    segs = []
    for i in range(1, k3 + 1):
        cells = np.argwhere((lab3 == i) & edge) * args.cell + lo + args.cell / 2
        if len(cells) < 2:
            continue
        m_ = cells.mean(0)
        _, _, vt = np.linalg.svd(cells - m_, full_matrices=False)
        s_ = (cells - m_) @ vt[0]
        segs.append({"p0": (m_ + vt[0] * (s_.min() - args.radius)).round(3).tolist(), "p1": (m_ + vt[0] * (s_.max() + args.radius)).round(3).tolist()})
    args.closures.write_text(json.dumps({"how": "reach_check.py: each way from a road into the walked loop's centre", "segments": segs}, indent=1))
    print(f"{len(segs)} closures -> {args.closures}")
if args.png:
    img = np.zeros((nx, ny, 3), np.uint8)
    img[blocked > 0] = (90, 90, 90)
    img[reach] = (60, 160, 60)
    img[inside > 0] = img[inside > 0] // 2 + np.array([0, 0, 90], np.uint8)
    img[leak] = (0, 0, 255)
    cv2.imwrite(str(args.png), np.flipud(img.transpose(1, 0, 2)))
sys.exit(1 if leak.any() else 0)
