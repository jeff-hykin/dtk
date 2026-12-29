"""The scene's traffic as data: where cars drive and park and where people walk, measured from the recording and
written as a USD layer of plain prims (dimos sim2's traffic map: lanes, walkways, walk areas, crosswalks, parking
spots, attractors, obstacles, flow; no geometry, so physics, lidars and cameras never see it).

- curbs: the fitted curb polylines the layout kit is laid along (<model>/layout/pieces.json `curb_lines`, from
  model/ground/curbs.json), each with its sidewalk side from curbs.json;
- lanes: from each curb, out into the road: a parking band (as wide as the parked cars there sit), a lane with the
  curb on its right, the lane the other way; pieces joined into a graph by connectors (straight across a gap, curved
  round a corner, a U-turn where nothing follows), marked `inferred`;
- parking: each parked car (model/objects/index.json) is an occupied spot (its occupant the car's prim); a kerb gap
  of a car length or more, on road, not painted yellow/red, is a free spot;
- walkways: the walk itself (traj.npz), smoothed and centred on the sidewalk under it, as wide as that sidewalk;
- walk areas: the sidewalk/road/grass label polygons (model/ground/labels.npz) with costs per agent kind;
- crosswalks: guessed at each corner (marked `guessed`): the walk never crossed a street;
- attractors: benches (sit) and doors (stand); obstacles: poles, trees, bins, planters, ... as circles.

usage: python traffic_layer.py <sim_build> <out_dir> [--curb-lines pieces.json] [--scene scene.usda] [--seed 0]
  writes <out_dir>/traffic.usda, check.png, meta.json; --scene also adds the layer (and a `traffic` spawn point
  covering it) to that scene.usda, beside its other references, with its sha256.
Run with the dimos venv's python (it imports dimos.packages.sim2.traffic.map).
"""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import shapely
from scipy import ndimage
from scipy.spatial import ConvexHull, cKDTree

from dimos.packages.sim2.traffic.map import (
    Attractor,
    Crosswalk,
    Flow,
    Junction,
    Lane,
    ParkingSpot,
    TrafficMap,
    WalkArea,
    Walkway,
)

parser = argparse.ArgumentParser()
parser.add_argument("sim_build", type=Path)
parser.add_argument("out", type=Path)
parser.add_argument("--curb-lines", type=Path, help="layout.py's pieces.json (default <sim_build>/model/layout/pieces.json)")
parser.add_argument("--scene", type=Path, help="a scene.usda to add the layer to (copied beside it as traffic/traffic.usda)")
parser.add_argument("--root-prim", default=None, help="the scene's default prim (read from --scene)")
parser.add_argument("--osm", type=Path, help="a geo folder (gps_fit.json, osm_roads.json: recording2sim_model/scripts/osm_roads.py): lanes from OpenStreetMap's streets (count, direction, centreline), moved across onto the layout's curbs")
parser.add_argument("--watch", type=float, nargs=6, metavar=("X", "Y", "Z", "TX", "TY", "TZ"),
                    help="the watch camera's spawn point: at X Y Z looking at TX TY TZ (default: across the street from the walk, 25 m along it)")
parser.add_argument("--live", type=Path, help="a live scene (sim_live/live/scene.usda): objects are where it composes them (placement edits included), and an owner layer for scene_ws.py put is written to <out>/layer.usda")
args = parser.parse_args()
SB, OUT = args.sim_build, args.out
OUT.mkdir(parents=True, exist_ok=True)

# Street sizes where the recording does not show them (US city street).
LANE_W, PARK_W, CAR_LEN = 3.4, 2.4, 6.0
OBSTACLE_R = {"pole": 0.25, "sign_pole": 0.2, "tree": 0.6, "planter": 0.8, "bollard": 0.2, "bench": 0.9,
              "wheelie_bin": 0.45, "trash_can": 0.4, "hydrant": 0.3, "column": 0.45, "bike_rack": 0.8,
              "traffic_cone": 0.3, "manhole": 0.0, "bicycle": 0.9, "motorcycle": 1.1, "scooter": 0.7}

# ---------------------------------------------------------------- the ground: labels and heights
lab_npz = np.load(SB / "model" / "ground" / "labels.npz")
LABELS, CELL, ORIGIN = lab_npz["labels"], float(lab_npz["cell"]), lab_npz["origin_xy"].astype(float)
ROAD, SIDEWALK, GRASS = 1, 2, 3
g = np.load(SB / "ground.npz")
HEIGHT = g["height"].astype(float)
hv = ~np.isnan(HEIGHT)
_, (hi, hj) = ndimage.distance_transform_edt(~hv, return_indices=True)
HEIGHT = HEIGHT[hi, hj]
# the layout's walls (each wall bay's and corner's collider footprint) are no ground anyone walks: the walkway's width
# stops at them and no walk area (where walkers go and waypoints are sampled) reaches into a building (the labels stay
# as they are: lanes and curbs read them)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
import layout_kit  # noqa: E402

walls = np.zeros(LABELS.shape[::-1], np.uint8)  # cv2's (y=j, x=i)
for piece_ in json.loads((args.curb_lines or SB / "model" / "layout" / "pieces.json").read_text()).get("pieces", []):
    box_ = layout_kit.PIECES.get(piece_["kind"], {}).get("collider")
    if piece_.get("part") != "walls" or not box_:
        continue
    (x0_, y0_, _), (x1_, y1_, _) = box_
    rot_, s_, at_ = np.array(piece_["rot"]), np.array(piece_["scale"]), np.array(piece_["anchor"])
    foot_ = np.array([at_ + rot_ @ (s_ * np.array([x_, y_, 0.0])) for x_, y_ in ((x0_, y0_), (x1_, y0_), (x1_, y1_), (x0_, y1_))])[:, :2]
    cv2.fillPoly(walls, [((foot_ - ORIGIN) / CELL - 0.5).round().astype(np.int32)], 1)
# walkway widths stop at the walls' own cells; walk areas lose the walls grown one cell (no gap past a thin diagonal)
WALL_CELLS = walls.T > 0
WALLS = cv2.dilate(walls, np.ones((3, 3), np.uint8)).T > 0
# sidewalk is only the street's curb-to-frontage strips (street_builder.py's `slab` meshes); the rest of the ground
# that is not road is filler (plazas, lots, garages, the block's interior: street_builder.py's filler_*), never walked
from pxr import Usd as _Usd, UsdGeom as _UsdGeom  # noqa: E402

strips = np.zeros(LABELS.shape[::-1], np.uint8)
_street = (args.live.parent if args.live else SB / "live") / "layers" / "street.usda"
_st = _Usd.Stage.Open(str(_street))
_mesh = _st.GetPrimAtPath(f"/{_st.GetDefaultPrim().GetName()}/ground/street/high/visual/slab") if _st else None
if _mesh and _mesh.IsValid():
    _m = _UsdGeom.Mesh(_mesh)
    _xf = np.asarray(_UsdGeom.XformCache().GetLocalToWorldTransform(_mesh))
    _pts = (np.asarray(_m.GetPointsAttr().Get(), float) @ _xf[:3, :3] + _xf[3, :3])[:, :2]
    _idx, _counts = np.asarray(_m.GetFaceVertexIndicesAttr().Get()), np.asarray(_m.GetFaceVertexCountsAttr().Get())
    _starts = np.r_[0, np.cumsum(_counts)[:-1]]
    cv2.fillPoly(strips, [((_pts[_idx[a:a + c]] - ORIGIN) / CELL - 0.5).round().astype(np.int32) for a, c in zip(_starts, _counts)], 1)
STRIPS = strips.T > 0
print(f"sidewalk: {STRIPS.sum() * CELL * CELL:.0f} m2 of the street's curb-to-frontage strips ({_street})")


def cell_of(xy):
    xy = np.atleast_2d(xy)
    i = np.clip(((xy[:, 0] - ORIGIN[0]) / CELL).astype(int), 0, LABELS.shape[0] - 1)
    j = np.clip(((xy[:, 1] - ORIGIN[1]) / CELL).astype(int), 0, LABELS.shape[1] - 1)
    return i, j


def label_at(xy):
    return LABELS[cell_of(xy)]


def z_at(xy):
    return HEIGHT[cell_of(xy)]


def xyz(xy):
    xy = np.atleast_2d(xy)
    return np.c_[xy, z_at(xy)]


def resample(xy, step):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    t = np.linspace(0, s[-1], max(2, int(np.ceil(s[-1] / step)) + 1))
    return np.c_[np.interp(t, s, xy[:, 0]), np.interp(t, s, xy[:, 1])]


def tangents(xy):
    d = np.gradient(xy, axis=0)
    return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)


def smooth(a, k):
    pad = np.pad(a, ((k, k), (0, 0)), mode="edge")
    out = np.stack([np.convolve(pad[:, c], np.ones(2 * k + 1) / (2 * k + 1), "valid") for c in range(a.shape[1])], 1)
    out[0], out[-1] = a[0], a[-1]
    return out


# ---------------------------------------------------------------- walkway: the walk, centred on its sidewalk
traj = np.load(SB / "traj.npz")["T_map_cam"][:, :2, 3]
keep = np.r_[True, np.linalg.norm(np.diff(traj, axis=0), axis=1) > 0.02]
walk = resample(traj[keep], 1.0)
walk = smooth(walk, 3)
walk = resample(walk, 1.0)
tw = tangents(walk)
nw = np.c_[-tw[:, 1], tw[:, 0]]
steps = np.arange(0.0, 6.0, CELL / 2)
shift, width = np.zeros(len(walk)), np.zeros(len(walk))
for i, (p, n) in enumerate(zip(walk, nw)):
    ext = []
    for sgn in (1, -1):
        ray = p + sgn * steps[:, None] * n
        labs = label_at(ray)
        # the sidewalk ends where the street's sidewalk strip does, and at a wall
        bad = np.nonzero(~STRIPS[cell_of(ray)] | WALL_CELLS[cell_of(ray)])[0]
        ext.append(steps[bad[0]] if len(bad) else steps[-1])
    left, right = ext
    if left + right < 1.2:  # off the labelled sidewalk here (a driveway, a gap): keep the walk's own line
        left = right = 1.0
    shift[i], width[i] = (left - right) / 2, left + right
k = 4
shift = smooth(shift[:, None], k)[:, 0]
width = np.clip(smooth(width[:, None], k)[:, 0], 1.5, 8.0)
centre = walk + shift[:, None] * nw
# smoothing (and the 1.5 m floor) can carry the band's edge over a wall: each side ends at the first wall cell
for i, (p, n) in enumerate(zip(centre, nw)):
    for sgn in (1, -1):
        hit = np.nonzero(WALL_CELLS[cell_of(p + sgn * steps[:, None] * n)])[0]
        if len(hit) and steps[hit[0]] > 0:
            width[i] = min(width[i], 2 * steps[hit[0]])
# A walk that comes back to where it began is a loop: it is cut where it last passes its start (a walk usually runs a
# little past it), so the loop's end meets its start; uncut, the overlap made people at the seam aim back to the start
# and turn round, and they piled up there.
back = np.linalg.norm(centre - centre[0], axis=1)
returns = np.nonzero((back < 15.0) & (np.arange(len(centre)) > 100))[0]
closed = bool(len(returns))
if closed:
    last = returns[-1]
    window = np.arange(max(last - 40, 0), last + 1)
    cut = int(window[np.argmin(back[window])])
    # ... and its last point is its first again, so walking on past the end is walking on along it
    centre, width = np.vstack([centre[:cut], centre[:1]]), np.r_[width[:cut], width[:1]]
wander = round(float(np.clip(np.median(width) / 2 - 0.4, 0.3, 1.5)), 2)
walkways = [Walkway("walk_00", xyz(centre), width, wander, [], closed, "measured")]
print(f"walkway: {len(centre)} m along the walk, width median {np.median(width):.1f} m, closed {closed}")

# ---------------------------------------------------------------- the street edge: the block's outline against the road, on the layout's curbs
# The walk circles a block, so its streets are the road ring round the non-road around the walk. The layout's curb
# polylines (pieces.json `curb_lines`) cover part of it; the label boundary fills between them, and the edge is
# snapped onto a curb line wherever one is within 2 m, so the lanes and the kit's curb pieces agree.
pieces = args.curb_lines or SB / "model" / "layout" / "pieces.json"
curb_lines = [np.array(l, float) for l in json.loads(pieces.read_text())["curb_lines"]]
curb_pts = np.vstack([resample(l[:, :2], 0.5) for l in curb_lines if len(l) >= 2])
raw = json.loads((SB / "model" / "ground" / "curbs.json").read_text())
raw_pts = np.vstack([np.array(r, float) for r in raw["curbs"]])

# The ground the layout laid (its road slabs and road leftovers, its sidewalk slabs and other leftovers) on the labels'
# grid: what cars drive on is the layout's road, not the labels (which stop where the lidar stopped seeing road).
layout_json = json.loads(pieces.read_text())
SURF_ROAD, SURF_WALK = 1, 2
surface = np.zeros(LABELS.shape[::-1], np.uint8)  # cv2's (y=j, x=i)


def _surface_px(xy):
    return np.c_[(xy[:, 0] - ORIGIN[0]) / CELL, (xy[:, 1] - ORIGIN[1]) / CELL].round().astype(np.int32)


for slab_ in layout_json.get("slabs", []):
    cv2.fillPoly(surface, [_surface_px(np.array(slab_["outline"]))], SURF_ROAD if slab_["look"] in ("asphalt", "concrete_road") else SURF_WALK)
for piece_ in layout_json.get("pieces", []):
    kind_ = piece_["kind"]
    if not (kind_.startswith("road_slab") or kind_ == "sidewalk_slab"):
        continue
    rot_, at_ = np.array(piece_["rot"]), np.array(piece_["anchor"])[:2]
    half_ = 1.5 if kind_.startswith("road_slab") else 0.75
    ax_, ay_ = rot_[:2, 0] * half_ * piece_["scale"][0], rot_[:2, 1] * half_ * piece_["scale"][1]
    cv2.fillPoly(surface, [_surface_px(np.array([at_ + ax_ + ay_, at_ - ax_ + ay_, at_ - ax_ - ay_, at_ + ax_ - ay_]))],
                 SURF_ROAD if kind_.startswith("road_slab") else SURF_WALK)
surface = surface.T


def surface_at(xy):
    return surface[cell_of(xy)]


# The curbs a lane follows: the layout's curb lines, each point with the way to its road (away from the sidewalk),
# kept only where that side is the layout's road (a step along a building or a plaza is not a street's curb).
_curb_side = cKDTree(raw_pts[:, :2]).query(curb_pts)[1]
curb_road_n = -raw_pts[_curb_side, 4:6]
curb_road_n /= np.maximum(np.linalg.norm(curb_road_n, axis=1, keepdims=True), 1e-9)
street_curb = (surface_at(curb_pts + 2.0 * curb_road_n) == SURF_ROAD) & (surface_at(curb_pts - 1.0 * curb_road_n) != SURF_ROAD)
street_curb_pts, street_curb_n = curb_pts[street_curb], curb_road_n[street_curb]
street_curb_tree = cKDTree(street_curb_pts)
print(f"street curbs: {street_curb.mean():.0%} of the layout's curb points have the layout's road beside them")
# The block, scanned from the walk: from each metre of the walk, both ways across it, the first stretch of road at
# least 4 m deep is the street (the nearer, if both); the block is everything between the walk and those edges,
# closed over 10 m and filled. Its outline is the street edge. (The walk crosses itself and goes round part of the
# block twice, so it is not used as the outline itself.)
tw = tangents(walk)
nw = np.c_[-tw[:, 1], tw[:, 0]]
steps = np.arange(0.0, 16.0, CELL)
deep = int(round(4.0 / CELL))
block = np.zeros(LABELS.shape[::-1], np.uint8)  # cv2 draws (x=i, y=j) on a (j, i) image


def to_cv(xy):
    i, j = cell_of(xy)
    return np.c_[i, j].astype(np.int32)


hits = 0
for p, n in zip(walk, nw):
    best = None
    for sgn in (1, -1):
        road = (label_at(p + sgn * steps[:, None] * n) == ROAD).astype(int)
        run = np.convolve(road, np.ones(deep, int), "valid") == deep
        if run.any() and (best is None or steps[np.argmax(run)] < best[0]):
            best = (steps[np.argmax(run)], sgn)
    if best is not None:
        hits += 1
        cv2.line(block, *map(tuple, to_cv(np.array([p, p + best[1] * best[0] * n]))), 1, 3)
cv2.polylines(block, [to_cv(walk)], False, 1, 3)
ksize = int(round(10.0 / CELL)) | 1
block = cv2.morphologyEx(block, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize)))
block = ndimage.binary_fill_holes(block).astype(np.uint8)
contours, _ = cv2.findContours(block, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
ring = max(contours, key=cv2.contourArea)[:, 0, :].astype(float)  # (x=i, y=j)
edge = np.c_[ORIGIN[0] + (ring[:, 0] + 0.5) * CELL, ORIGIN[1] + (ring[:, 1] + 0.5) * CELL]
if np.sum(edge[:, 0] * np.roll(edge[:, 1], -1) - np.roll(edge[:, 0], -1) * edge[:, 1]) < 0:
    edge = edge[::-1]  # counter-clockwise: the block on the left
edge = resample(np.vstack([edge, edge[:1]]), 1.0)[:-1]
print(f"street scans: {hits} of {len(walk)} walk metres found the street")


def smooth_loop(a, k):
    pad = np.vstack([a[-k:], a, a[:k]])
    return np.stack([np.convolve(pad[:, c], np.ones(2 * k + 1) / (2 * k + 1), "valid") for c in range(a.shape[1])], 1)


def loop_tangents(a):
    d = np.roll(a, -1, 0) - np.roll(a, 1, 0)
    return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)


edge = smooth_loop(edge, 3)
d, k = cKDTree(curb_pts).query(edge)
snapped = d < 2.0
edge[snapped] = curb_pts[k[snapped]]
edge = smooth_loop(edge, 1)
te = loop_tangents(edge)
ne = np.c_[-te[:, 1], te[:, 0]]  # toward the sidewalk (the block is on the left)
_, near_raw = cKDTree(raw_pts[:, :2]).query(edge)
paint = np.where(np.linalg.norm(raw_pts[near_raw, :2] - edge, axis=1) < 1.5, raw_pts[near_raw, 6], 0).astype(int)
N = len(edge)
print(f"street edge: {N} m round the block, {snapped.mean():.0%} on the layout's curb lines")

# corners: where the edge turns 60 deg or more within 20 m
ang = np.unwrap(np.arctan2(te[:, 1], te[:, 0]))
W = 10
turn = np.array([np.angle(np.exp(1j * (ang[(i + W) % N] - ang[i - W]))) for i in range(N)])
corners = []
for i in np.argsort(-np.abs(turn)):
    if abs(turn[i]) < np.radians(60):
        break
    if all(min(abs(i - c), N - abs(i - c)) > 40 for c in corners):
        corners.append(int(i))
corners = sorted(corners) or [0]
print(f"corners at {[tuple(edge[c].round(0)) for c in corners]}")
segments = [(corners[j], corners[(j + 1) % len(corners)]) for j in range(len(corners))]


def seg_idx(a, b):
    return np.arange(a, b + 1) if b > a else np.r_[np.arange(a, N), np.arange(0, b + 1)]


seg_of = np.zeros(N, int)
for j, (a, b) in enumerate(segments):
    seg_of[seg_idx(a, b)[:-1]] = j
corner_near = np.min([np.minimum(np.abs(np.arange(N) - c), N - np.abs(np.arange(N) - c)) for c in corners], 0)

# ---------------------------------------------------------------- parked cars: how far from the curb they sit
index = json.loads((SB / "model" / "objects" / "index.json").read_text())
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
from object_names import oid_of, prim_name  # noqa: E402

# each object's prim name under things (<kind>_<id>): the live scene's, else the one its index entry gives it
names = {o["id"]: prim_name(o, SB / "model" / "library") for o in index}
if args.live:
    # Where the live scene has each object now: a placement edit is a transform on the object's prim, applied on top
    # of the pose its model was built at (index.json), so the pose is moved by it.
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.OpenMasked(str(args.live), Usd.StagePopulationMask(["/dimpi5_loop/things"]))
    cache = UsdGeom.XformCache()
    things = stage.GetPrimAtPath("/dimpi5_loop/things")
    moved = {}
    for prim in things.GetChildren() if things else []:
        moved[oid_of(prim)] = np.array(cache.GetLocalToWorldTransform(prim))  # row vectors: p' = p @ m
        names[oid_of(prim)] = prim.GetName()
    placed = []
    for o in index:
        m = moved.get(o["id"])
        if m is None:
            continue
        x, y, z, yaw = o["pose"]
        p = np.array([x, y, z, 1.0]) @ m
        placed.append({**o, "pose": [p[0], p[1], p[2], yaw + float(np.arctan2(m[0, 1], m[0, 0]))]})
    index = placed
    print(f"objects: {len(index)} where the live scene composes them")
cars = [o for o in index if o["build"] == "car"]
CAR_SIZE = {"truck": (7.5, 2.5), "bus": (12.0, 2.6), "van": (5.3, 2.0), "suv": (4.9, 1.95), "pickup": (5.6, 2.0)}
edge_tree = cKDTree(edge)
for car in cars:
    x, y, _, yaw = car["pose"]
    car["xy"], car["yaw"] = np.array([x, y]), float(yaw)
    length, width = CAR_SIZE.get(car["decision"].get("kind", "sedan"), (4.7, 1.85))
    car["size"] = (length, car["decision"].get("width", width))
    _, k = edge_tree.query(car["xy"])
    car["k"] = int(k)
    car["out"] = float((car["xy"] - edge[k]) @ -ne[k])
    car["along"] = abs(np.cos(yaw) * te[k, 0] + np.sin(yaw) * te[k, 1])
    car["kerb"] = 0.3 < car["out"] < 3.5 and car["along"] > 0.85
park_off = []
for j in range(len(segments)):
    outs = [c["out"] for c in cars if c["kerb"] and seg_of[c["k"]] == j]
    park_off.append(float(np.median(outs)) if outs else 1.2)
print(f"cars: {len(cars)}, {sum(c['kerb'] for c in cars)} at the kerb; kerb offsets per street {[round(p, 2) for p in park_off]}")


def road_width(idx):
    widths = []
    for p, n in zip(edge[idx][::3], ne[idx][::3]):
        steps = np.arange(0.5, 26.0, CELL)
        labs = label_at(p - steps[:, None] * n)
        hit, unknown = np.nonzero(labs == SIDEWALK)[0], np.nonzero(labs == 0)[0]
        if len(hit) and (not len(unknown) or hit[0] < unknown[0]) and steps[hit[0]] > 7:
            widths.append(steps[hit[0]])
    return float(np.median(widths)) if len(widths) >= max(3, 0.3 * len(idx[::3])) else None


# ---------------------------------------------------------------- lanes: per street, one each way, joined round the corners
# Offsets are taken from a smoother edge (+-8 m), so a lane does not dive into each driveway or lot mouth.
ref = smooth_loop(edge, 8)
tr = loop_tangents(ref)
nr = np.c_[-tr[:, 1], tr[:, 0]]


def on_curb(line, offset, out_n):
    """Each lane point moved to ``offset`` m from the street curb beside it (the nearest layout curb whose road side
    faces the same way, within offset + 25 m). Between curb points (a driveway, a gap in the curb line) the correction
    is interpolated, up to 15 m; further from any curb a point keeps the street edge's offset. Smoothed over +-6 m.
    So lanes sit in the road between the curbs, parking lanes at the curb."""
    delta = np.full((len(line), 2), np.nan)
    for k, (p, n) in enumerate(zip(line, -out_n)):  # n: from the sidewalk out into the road
        best = None
        for h in street_curb_tree.query_ball_point(p, offset + 25.0):
            if street_curb_n[h] @ n < 0.7:  # the curb's road side must point out the same way
                continue
            # the point on this curb across from p
            if abs((p - street_curb_pts[h]) @ np.array([-street_curb_n[h][1], street_curb_n[h][0]])) > 0.6:
                continue
            d = abs((p - street_curb_pts[h]) @ street_curb_n[h] - offset)
            if best is None or d < best[0]:
                best = (d, street_curb_pts[h] + offset * street_curb_n[h])
        if best is None:
            # no curb line here (the curb detector missed it): the edge of the layout's sidewalk toward the road
            # nearest to where the curb should be stands in for it
            t = np.arange(-20.0, 20.0, CELL)
            surf = surface_at(p[None] + t[:, None] * n[None])
            edge_t = t[:-1][(surf[:-1] == SURF_WALK) & (surf[1:] == SURF_ROAD)]
            if len(edge_t):
                e = edge_t[np.argmin(np.abs(edge_t + offset))]
                if abs(e + offset) < 15.0:
                    best = (0.0, p + (e + offset) * n)
        if best is not None:
            delta[k] = best[1] - p
    found = np.nonzero(~np.isnan(delta[:, 0]))[0]
    on_curb.found.append(len(found) / max(len(line), 1))
    if not len(found):
        return line
    k_all = np.arange(len(line))
    gap_to_found = np.abs(k_all[:, None] - found[None]).min(1)
    filled = np.stack([np.interp(k_all, found, delta[found, c]) for c in range(2)], 1)
    filled[gap_to_found > 15] = 0.0
    k = 6
    pad = np.pad(filled, ((k, k), (0, 0)), mode="edge")
    filled = np.stack([np.convolve(pad[:, c], np.ones(2 * k + 1) / (2 * k + 1), "valid") for c in range(2)], 1)
    return line + filled


on_curb.found = []


def runs_of(good, least):
    """(start, end) of every run of True in ``good`` at least ``least`` long, end exclusive."""
    out, start = [], None
    for k, g in enumerate(np.r_[good, False]):
        if g and start is None:
            start = k
        elif not g and start is not None:
            if k - start >= least:
                out.append((start, k))
            start = None
    return out


lanes: dict[str, Lane] = {}
streets = []
for j, (a, b) in enumerate(segments):
    idx = seg_idx(a, b)
    seen = road_width(idx)
    park_w = max(PARK_W, 2 * park_off[j])
    road_w = seen or 2 * (park_w + LANE_W)
    lane_w = float(np.clip(road_w / 2 - park_w, 2.8, 3.7))
    near = ref[idx] - (park_w + lane_w / 2) * nr[idx]
    far = ref[idx] - (park_w + 1.5 * lane_w) * nr[idx]
    near, far = on_curb(near, park_w + lane_w / 2, nr[idx]), on_curb(far, park_w + 1.5 * lane_w, nr[idx])
    # Lanes only where both land on the layout's road: a stretch over sidewalk (a plaza, a building's frontage where
    # the road is elsewhere or unseen) has none, and each stretch of 20 m or more on road is a pair of lanes of its
    # own, turning round at a break. A few metres over sidewalk (a lane cutting a corner, a driveway's apron) do not
    # break it, and a stretch that stops within 8 m of a corner is carried on to it, so it joins the next street.
    on_road = (surface_at(near) == SURF_ROAD) & (surface_at(far) == SURF_ROAD)
    on_road = ndimage.binary_closing(np.r_[True, on_road, True], np.ones(9, bool))[1:-1] | on_road
    runs = runs_of(on_road, 20)
    if runs:
        runs[0] = (0 if runs[0][0] <= 8 else runs[0][0], runs[0][1])
        runs[-1] = (runs[-1][0], len(idx) if len(idx) - runs[-1][1] <= 8 else runs[-1][1])
    wander = round(max(0.15, (lane_w - 2.0) / 2 * 0.7), 2)
    pairs = []
    for r, (r0, r1) in enumerate(runs):
        tag = "" if len(runs) == 1 else f"_{r}"
        a_name, b_name = f"street{j}{tag}_cw", f"street{j}{tag}_ccw"
        n_ = r1 - r0
        # clockwise (the block on the right) runs against the edge's order; the other lane with it
        lanes[a_name] = Lane(a_name, xyz(near[r0:r1][::-1]), np.full(n_, lane_w), 11.0, wander, [], b_name, "measured")
        lanes[b_name] = Lane(b_name, xyz(far[r0:r1]), np.full(n_, lane_w), 11.0, wander, [], a_name, "measured" if seen else "inferred")
        pairs.append((a_name, b_name))
    streets.append({"idx": idx, "park_w": park_w, "road_w": road_w, "seen": seen is not None, "runs": runs, "pairs": pairs,
                    "lanes": pairs[0] if pairs else (None, None), "drivable": bool(runs),
                    "whole": (bool(runs) and runs[0][0] == 0, bool(runs) and runs[-1][1] == len(idx)),
                    "on_road": float(on_road.mean())})
    covered = sum(r1 - r0 for r0, r1 in runs)
    print(f"street {j}: {len(idx)} m, lanes on the curb for {on_curb.found[-2]:.0%} / {on_curb.found[-1]:.0%}, "
          f"on the layout's road {on_road.mean():.0%}: lanes on {covered} m in {len(runs)} stretch(es) {runs}")


def lanes_at(k):
    """The (cw, ccw) lane pair beside edge point ``k``, or None (no lanes there)."""
    st = streets[seg_of[k]]
    where = int(np.nonzero(st["idx"] == k)[0][0]) if np.any(st["idx"] == k) else -1
    for (r0, r1), pair in zip(st["runs"], st["pairs"]):
        if r0 + 3 <= where < r1 - 3:
            return pair
    return None


def lane_reaches(k):
    """Whether edge point ``k`` is beside lanes."""
    return lanes_at(k) is not None


# A street's lanes go on round the corner only when both streets' lanes reach it.
J = len(streets)
for j, st in enumerate(streets):
    if not st["drivable"]:
        continue
    after, before = streets[(j + 1) % J], streets[(j - 1) % J]
    if st["whole"][1] and after["drivable"] and after["whole"][0]:
        lanes[st["pairs"][-1][1]].next = [after["pairs"][0][1]]
    if st["whole"][0] and before["drivable"] and before["whole"][1]:
        lanes[st["pairs"][0][0]].next = [before["pairs"][-1][0]]
# A lane whose next street has none turns round onto the lane beside it (a U-turn across the road).
uturns = 0
for name, lane in list(lanes.items()):
    if lane.next and all(n in lanes for n in lane.next):
        continue
    other = lanes[lane.opposite]
    p0, p1 = lane.centerline[-1, :2], other.centerline[0, :2]
    d0 = lane.centerline[-1, :2] - lane.centerline[-3, :2]
    d0 /= np.linalg.norm(d0)
    mid = (p0 + p1) / 2 + d0 * 4.0
    t = np.linspace(0, 1, 15)[:, None]
    pts = (1 - t) ** 2 * p0 + 2 * (1 - t) * t * mid + t**2 * p1
    u = f"uturn_{uturns:02d}"
    uturns += 1
    lanes[u] = Lane(u, xyz(pts), np.full(len(pts), lane.width[-1]), 3.0, 0.0, [other.name], None, "inferred")
    lane.next = [u]
print("streets: " + ", ".join(f"{j}: {len(s['idx'])} m, road {s['road_w']:.1f} m{'' if s['seen'] else ' (assumed)'}" for j, s in enumerate(streets)))

# ---------------------------------------------------------------- lanes from OpenStreetMap (--osm)
# OSM is the prior for how many lanes a street has, which way they run and where its centreline is; the layout's
# curb on the block side sets the exact edge: each way's lanes are moved across together so the lane nearest that
# curb sits a parking band (where cars park) and half a lane out from it. Lanes are kept only on the layout's road.
OSM_LANE_W = 3.3


def robust_smooth(values, window=51, mean=31):
    """``values`` (NaN where unmeasured) as a smooth line along a street: gaps filled from their neighbours, then a
    running median over ``window`` m (the curb's noise and its driveways and gaps drop out) and a running mean over
    ``mean`` m; so a straight street keeps one offset and a bend turns smoothly."""
    values = np.asarray(values, float)
    known = np.nonzero(~np.isnan(values))[0]
    if not len(known):
        return np.zeros(len(values))
    filled = np.interp(np.arange(len(values)), known, values[known])
    filled = ndimage.median_filter(filled, size=min(window, len(filled) | 1), mode="nearest")
    k = min(mean // 2, max((len(filled) - 1) // 2, 0))
    pad = np.pad(filled, (k, k), mode="edge")
    return np.convolve(pad, np.ones(2 * k + 1) / (2 * k + 1), "valid")


def osm_lanes(geo):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
    from osm_roads import Streets  # noqa: E402

    streets_ = Streets(geo)
    walk_tree = cKDTree(walk[::2])
    kerb_cars = np.array([c["xy"] for c in cars if c["kerb"]]).reshape(-1, 2)
    parked_boxes = np.array([[*c["xy"], c["yaw"], *c["size"]] for c in cars]).reshape(-1, 5)
    out = {}
    for w in streets_.ways:
        xy = resample(np.asarray(w["xy"], float), 1.0)
        if len(xy) < 2:
            continue
        near_walk = walk_tree.query(xy)[0] < 40.0
        if near_walk.sum() < 10:
            continue
        t = tangents(xy)
        left = np.c_[-t[:, 1], t[:, 0]]
        k = max(int(w["lanes"]), 1)
        if w["oneway"]:
            sets = [((i - (k - 1) / 2) * OSM_LANE_W, w["oneway"]) for i in range(k)]
        else:
            half = max(k // 2, 1)
            sets = [(-(i + 0.5) * OSM_LANE_W, 1) for i in range(half)] + [((i + 0.5) * OSM_LANE_W, -1) for i in range(half)]
        # the curb beside the way: per point, the street curb within 15 m whose road side faces the way
        shift = np.full(len(xy), np.nan)
        curb_side_of, curb_lat_of, band_of = (np.full(len(xy), np.nan) for _ in range(3))
        for q, (p, n) in enumerate(zip(xy, left)):
            for side in (1, -1):
                hits = street_curb_tree.query_ball_point(p, 15.0)
                best = None
                for h in hits:
                    to_curb = street_curb_pts[h] - p
                    if to_curb @ (side * n) <= 0 or street_curb_n[h] @ (-side * n) < 0.7:
                        continue
                    lateral = to_curb @ (side * n)
                    if best is None or lateral < best:
                        best = lateral
                if best is None:
                    continue
                outer = max(off * side for off, _ in sets)  # the lane nearest this curb, from the centreline
                parked = len(kerb_cars) and np.min(np.linalg.norm(kerb_cars - (p + side * n * best), axis=1)) < 12
                band = PARK_W if parked or w["tags"].get("parking:both") or w["tags"].get(f"parking:{'left' if side > 0 else 'right'}") else 0.6
                want = best - band - OSM_LANE_W / 2  # where that lane should be, from p, toward the curb
                move = side * (want - outer)
                if np.isnan(shift[q]) or abs(move) < abs(shift[q]):
                    shift[q] = move
                    curb_side_of[q], curb_lat_of[q], band_of[q] = side, side * best, band
        found = np.nonzero(~np.isnan(shift))[0]
        shift = np.clip(robust_smooth(shift), -6.0, 6.0) if len(found) else np.zeros(len(xy))
        # Two-way streets with a curb on one side and a row of parked cars on the other (angled or parallel stalls,
        # as the lidar saw them): the lanes are spread evenly between the two, the curb's parking band and the
        # stalls' inner edge, so cars drive beside the stalls they park in.
        offs = np.array([off for off, _ in sets], float)
        lateral = offs[None, :] + shift[:, None]  # (points, lanes), from the OSM centreline, + is left
        if not w["oneway"] and len(parked_boxes):
            edge_of, width_of, sides = (np.full(len(xy), np.nan) for _ in range(3))
            for q, (p, n) in enumerate(zip(xy, left)):
                if np.isnan(curb_side_of[q]):
                    continue
                s_ = curb_side_of[q]  # +1: the curb is on the left
                near_edge = curb_lat_of[q] - s_ * band_of[q]
                rel = parked_boxes[:, :2] - p
                along = rel @ t[q]
                lat_ = rel @ n
                far = (np.abs(along) < 6.0) & (lat_ * s_ < 0) & (np.abs(lat_) < 22.0)
                if not far.any():
                    continue
                reach = np.abs(np.cos(parked_boxes[far, 2] - math.atan2(n[1], n[0]))) * parked_boxes[far, 3] / 2 + \
                    np.abs(np.sin(parked_boxes[far, 2] - math.atan2(n[1], n[0]))) * parked_boxes[far, 4] / 2
                far_edge = lat_[far] + s_ * reach  # each car's side nearest the road's middle
                far_edge = far_edge[np.argmin(np.abs(far_edge - near_edge))] + s_ * 0.3
                span = abs(far_edge - near_edge)
                if not (2 * 2.8 <= span <= 2 * 4.5 + 4.0):
                    continue
                edge_of[q], width_of[q], sides[q] = near_edge, min(span / len(sets), 4.0), s_
            # the street's edge and lane width as smooth, robust lines along it (a straight street: straight,
            # parallel lanes at one width), used along the whole way once most of it has both a curb and a row
            if np.mean(~np.isnan(edge_of[near_walk])) > 0.3:
                edge_s, width_s = robust_smooth(edge_of), robust_smooth(width_of)
                s_ = float(np.sign(np.nanmedian(sides)))
                order = np.argsort(-s_ * offs)  # nearest the curb first
                for rank, li in enumerate(order):
                    # lanes from the curb out: the right-hand lanes (the way's direction) sit on the right (s_ = -1)
                    lateral[:, li] = edge_s - s_ * (rank + 0.5) * width_s
        for li, (off, sign) in enumerate(sets):
            line = xy + left * lateral[:, li][:, None]
            # clear of the parked cars: a lane passing closer than a car's half width plus the parked car's half width
            # (and 0.3 m) moves sideways away from it, by a smooth amount up to 1.5 m; where that is not enough it is
            # cut (cars would drive through the parked one)
            clear = np.zeros(len(line), bool)
            if len(parked_boxes):
                need = np.zeros(len(line))
                for cx, cy, cyaw, clen, cwid in parked_boxes:
                    rel = line - (cx, cy)
                    along = rel @ (math.cos(cyaw), math.sin(cyaw))
                    lat = rel @ (-math.sin(cyaw), math.cos(cyaw))
                    near_car = np.abs(along) < clen / 2 + 1.0
                    deficit = (1.85 / 2 + cwid / 2 + 0.3) - np.abs(lat)
                    hit = near_car & (deficit > 0)
                    # push along this lane's own left normal, away from the car
                    away = np.sign(np.sum((line - (cx, cy)) * left, axis=1))
                    away[away == 0] = 1.0
                    need[hit] = np.where(np.abs(away[hit] * deficit[hit]) > np.abs(need[hit]), away[hit] * deficit[hit], need[hit])
                if np.any(need):
                    k = 9
                    shift_by = np.convolve(np.pad(need, k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), "same")[k:-k]
                    shift_by = np.where(np.abs(need) > np.abs(shift_by), need, shift_by)
                    moved = np.clip(shift_by, -1.5, 1.5)
                    # never into the next lane of the street: two lanes closer than a lane's width have their cars
                    # blocking each other (oncoming ones head on); there the lane is cut, as it is where 1.5 m is short
                    others = [lj for lj in range(len(sets)) if lj != li]
                    squeezed = np.zeros(len(line), bool)
                    for lj in others:
                        squeezed |= np.abs(lateral[:, li] + moved - lateral[:, lj]) < 2.8
                    clear = (np.abs(shift_by) > 1.5) | (squeezed & (moved != 0))
                    line = line + left * moved[:, None]
            # drive lanes on road the lidar saw or nothing saw (beyond it: the far carriageway, filled from OSM);
            # never on the layout's sidewalk or the lidar's sidewalk or grass
            good = (surface_at(line) != SURF_WALK) & ~np.isin(label_at(line), (SIDEWALK, GRASS)) & near_walk & ~clear
            good = ndimage.binary_closing(np.r_[True, good, True], np.ones(9, bool))[1:-1] & near_walk
            for r, (r0, r1) in enumerate(runs_of(good, 20)):
                seg = line[r0:r1] if sign > 0 else line[r0:r1][::-1]
                name = f"osm_{''.join(ch for ch in w['name'].lower() if ch.isalnum())}_{w['id']}_{li}_{r}"
                out[name] = Lane(name, xyz(seg), np.full(len(seg), OSM_LANE_W), 11.0 if w["highway"] != "primary" else 13.0,
                                 round((OSM_LANE_W - 2.0) / 2 * 0.7, 2), [], None, "osm")
    # junctions: each lane stops at the box (out to the stop lines) and connectors cross it
    JUNCTIONS[:] = junction_boxes(streets_)
    out = cut_at_boxes(out, JUNCTIONS)
    # opposite lanes: the nearest lane running the other way alongside
    for a in out.values():
        mid = a.centerline[len(a.centerline) // 2, :2]
        da = a.centerline[min(len(a.centerline) // 2 + 2, len(a.centerline) - 1), :2] - a.centerline[max(len(a.centerline) // 2 - 2, 0), :2]
        best = None
        for b in out.values():
            if b is a:
                continue
            j = int(np.argmin(np.linalg.norm(b.centerline[:, :2] - mid, axis=1)))
            d = float(np.linalg.norm(b.centerline[j, :2] - mid))
            db = b.centerline[min(j + 2, len(b.centerline) - 1), :2] - b.centerline[max(j - 2, 0), :2]
            if d < 12 and da @ db < 0 and (best is None or d < best[0]):
                best = (d, b.name)
        a.opposite = best[1] if best else None
    # links: from a lane's end on to any lane starting within 25 m ahead of it, turning at most 135 deg (straight
    # on, or round a corner at an intersection); none: a U-turn onto the nearest lane the other way
    def end_pose_(lane, at_end):
        p = lane.centerline[:, :2]
        if at_end:
            d = p[-1] - p[max(len(p) - 3, 0)]
            return p[-1], d / max(np.linalg.norm(d), 1e-9)
        d = p[min(2, len(p) - 1)] - p[0]
        return p[0], d / max(np.linalg.norm(d), 1e-9)

    connectors = {}
    for a in list(out.values()):
        pa, da = end_pose_(a, True)
        box = next((jb for jb in JUNCTIONS if jb["near"].contains_point(pa)), None)
        if box is not None:
            # into a junction: on to every lane leaving the same box, straight on or round a corner (no U-turn)
            for b in out.values():
                pb, db = end_pose_(b, False)
                turn = math.degrees(math.acos(float(np.clip(da @ db, -1, 1))))
                if b is not a and box["near"].contains_point(pb) and turn < 135:
                    pts = bezier(pa, da, pb, db, 1.0)
                    cname = f"conn_{len(connectors):03d}"
                    connectors[cname] = Lane(cname, xyz(pts), np.full(len(pts), OSM_LANE_W), 6.0, 0.0, [b.name], None, "inferred")
                    a.next.append(cname)
                    box["lanes"].append(cname)
            if a.next:
                continue
        options = []
        for b in out.values():
            if b is a:
                continue
            pb, db = end_pose_(b, False)
            v = pb - pa
            dist = float(np.linalg.norm(v))
            turn = math.degrees(math.acos(float(np.clip(da @ db, -1, 1))))
            if dist < 25 and v @ da > -1.0 and turn < 135 and not (a.opposite == b.name and turn > 120):
                options.append((dist + 0.05 * turn, b))
        if not options:
            for b in out.values():
                if b is a:
                    continue
                pb, db = end_pose_(b, False)
                if float(da @ db) < -0.5 and np.linalg.norm(pb - pa) < 25:
                    options.append((float(np.linalg.norm(pb - pa)), b))
        # none: the edge of the mapped streets, where cars drive off (the runtime brings them back where a street
        # enters); a link to the nearest lane start at all would drive backward over a lane, head-on into its cars
        options.sort(key=lambda o: o[0])
        # away from a junction only the nearest lane on: two such links crossing (a lane change each way) would have
        # cars wait on each other with no box to take turns at
        for _, b in options[:1]:
            pb, db = end_pose_(b, False)
            pts = bezier(pa, da, pb, db, 1.0)
            cname = f"conn_{len(connectors):03d}"
            connectors[cname] = Lane(cname, xyz(pts), np.full(len(pts), OSM_LANE_W), 6.0, 0.0, [b.name], None, "inferred")
            a.next.append(cname)
    widen_connectors(out, connectors)
    ease_lanes({**out, **connectors})
    out.update(connectors)
    for jb in JUNCTIONS:
        jb["phases"] = signal_phases(jb, connectors) if jb["signal"] else []
    # links away from any box that still cross or merge (two U-turns at the mapped streets' edge onto one lane) take
    # turns the same way: each such group is a junction of its own, an all-way stop
    loose = [c for c in connectors if not any(c in jb["lanes"] for jb in JUNCTIONS)]
    group_of = {c: c for c in loose}

    def root_of(c):
        while group_of[c] != c:
            c = group_of[c]
        return c

    for i_, c in enumerate(loose):
        for d in loose[i_ + 1:]:
            a_, b_ = connectors[c].centerline[:, :2], connectors[d].centerline[:, :2]
            if np.min(np.linalg.norm(a_[:, None] - b_[None], axis=2)) < 1.85 + 0.5:
                group_of[root_of(c)] = root_of(d)
    from matplotlib.path import Path as MPath
    for r in sorted({root_of(c) for c in loose}):
        members = [c for c in loose if root_of(c) == r]
        if len(members) < 2:
            continue
        pts_ = np.vstack([connectors[c].centerline[:, :2] for c in members])
        hull = pts_[ConvexHull(pts_).vertices] if len(pts_) >= 3 else pts_
        JUNCTIONS.append({"name": f"junction_{len(JUNCTIONS):02d}", "outline": hull, "path": MPath(hull),
                          "near": MPath(hull), "signal": False, "lanes": members, "phases": [], "marked": False})
    print(f"junctions: {len(JUNCTIONS)} with the links that cross away from the boxes")
    return out


JUNCTIONS: list[dict] = []


def junction_boxes(streets_):
    """Every intersection's box: the hull of the stop lines the markings layer drew there (clustered 45 m apart), and
    at an OSM junction near the walk with none drawn (beyond the markings), a 9 m octagon round it; signalled when a
    traffic signal stands within 20 m of it."""
    from matplotlib.path import Path as MPath
    from pxr import Usd, UsdGeom

    pts = []
    if args.live:
        root_ = args.root_prim or "dimpi5_loop"
        mstage = Usd.Stage.OpenMasked(str(args.live), Usd.StagePopulationMask([f"/{root_}/markings"]))
        for prim in mstage.Traverse():
            kind = prim.GetAttribute("dimos:marking:kind")
            if prim.IsA(UsdGeom.Mesh) and kind and kind.Get() == "stop_line":
                m = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
                p = np.array(UsdGeom.Mesh(prim).GetPointsAttr().Get(), float)
                pts.append((np.c_[p, np.ones(len(p))] @ m)[:, :2])
    pts = np.vstack(pts) if pts else np.zeros((0, 2))
    groups = []
    if len(pts):
        labels = np.full(len(pts), -1)
        tree = cKDTree(pts)
        for start in range(len(pts)):
            if labels[start] >= 0:
                continue
            labels[start] = start
            todo = [start]
            while todo:
                for q in tree.query_ball_point(pts[todo.pop()], 45.0):
                    if labels[q] < 0:
                        labels[q] = start
                        todo.append(q)
        groups = [pts[labels == lab] for lab in np.unique(labels)]
    signals = np.array([o["pose"][:2] for o in index if o["decision"].get("signal")
                        or "traffic_light" in str(o["decision"].get("asset", ""))
                        or "traffic_signal" in str(o["decision"].get("asset", ""))]).reshape(-1, 2)
    boxes = []
    ring = np.radians(np.arange(0, 360, 45) + 22.5)
    nodes = np.asarray(streets_.junctions, float).reshape(-1, 2)
    for g in groups:
        if len(g) < 3:
            continue
        # the OSM junction the stop lines belong to holds the box open too: the markings may draw stop lines on only
        # some legs, and a box from those alone is a sliver the lanes of the other legs end short of
        if len(nodes):
            node = nodes[np.argmin(np.linalg.norm(nodes - g.mean(0), axis=1))]
            if np.linalg.norm(node - g.mean(0)) < 30:
                g = np.vstack([g, node + 9.0 * np.c_[np.cos(ring), np.sin(ring)]])
        c = g.mean(0)
        hull = g[ConvexHull(g).vertices]
        hull = c + (hull - c) * (1 + 0.5 / np.maximum(np.linalg.norm(hull - c, axis=1, keepdims=True), 1e-6))
        boxes.append(hull)
    walk_tree_ = cKDTree(walk[::2])
    for j in streets_.junctions:
        if walk_tree_.query(j)[0] > 60 or any(MPath(b).contains_point(j) or np.min(np.linalg.norm(b - j, axis=1)) < 15 for b in boxes):
            continue
        a_ = np.radians(np.arange(0, 360, 45) + 22.5)
        boxes.append(np.asarray(j, float) + 9.0 * np.c_[np.cos(a_), np.sin(a_)])
    out_ = []
    for k, b in enumerate(boxes):
        path = MPath(b)
        c = b.mean(0)
        reach = float(np.max(np.linalg.norm(b - c, axis=1)))
        near = c + (b - c) * (1 + 3.0 / np.maximum(np.linalg.norm(b - c, axis=1, keepdims=True), 1e-6))
        signal = bool(len(signals)) and bool(np.min(np.linalg.norm(signals - c, axis=1)) < reach + 20.0)
        out_.append({"name": f"junction_{k:02d}", "outline": b, "path": path, "near": MPath(near), "signal": signal,
                     "lanes": [], "phases": [], "marked": k < len(groups)})
    print(f"junctions: {len(out_)} ({sum(j['signal'] for j in out_)} signalled), boxes from "
          f"{sum(1 for g in groups if len(g) >= 3)} stop-line clusters and the OSM junctions beyond them")
    return out_


def cut_at_boxes(lanes_, boxes):
    """Each lane without the stretches inside a junction's box: it ends at the stop line and starts again past the
    box (pieces under 8 m go)."""
    if not boxes:
        return lanes_
    out_ = {}
    for name, lane in lanes_.items():
        xy_ = lane.centerline[:, :2]
        inside = np.zeros(len(xy_), bool)
        for b in boxes:
            inside |= b["path"].contains_points(xy_)
        runs = runs_of(~inside, 8)
        for r, (r0, r1) in enumerate(runs):
            piece = name if len(runs) == 1 else f"{name}{'abcdefghij'[r]}"
            out_[piece] = Lane(piece, lane.centerline[r0:r1], lane.width[r0:r1], lane.speed, lane.wander, [], None, lane.source)
    return out_


def signal_phases(box, connectors):
    """Two phases, the connectors entering along one axis and those across it (each with its turns), from the heading
    each connector starts on."""
    heads = {}
    for c in box["lanes"]:
        p = connectors[c].centerline[:, :2]
        d = p[min(2, len(p) - 1)] - p[0]
        heads[c] = math.atan2(d[1], d[0]) % math.pi
    if not heads:
        return []
    axis = next(iter(heads.values()))
    along = [c for c, h in heads.items() if min(abs(h - axis), math.pi - abs(h - axis)) < math.pi / 4]
    across = [c for c in heads if c not in along]
    return [ph for ph in (along, across) if ph]


# what a curve built at a radius reads back as from its 0.5 m samples (its curvature by finite differences)
ARC_READBACK = 0.95


def min_turn_radius():
    """The tightest a traffic car can turn (m): its wheelbase over the tangent of its steering lock, as the runtime's cars."""
    from dimos.packages.sim2.traffic.agents import CAR_LENGTH
    from dimos.packages.sim2.traffic.map import Flow

    flow = Flow()
    return flow.wheelbase_share * CAR_LENGTH / math.tan(math.radians(flow.max_steer))


def tightest_radius(pts):
    d1 = np.gradient(pts, axis=0)
    d2 = np.gradient(d1, axis=0)
    k = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.maximum(np.linalg.norm(d1, axis=1) ** 3, 1e-9)
    return 1.0 / max(float(np.max(k)), 1e-9)


def trim(lane, back, at_end):
    """``lane`` shortened by ``back`` m at its end (or its start), at most to half its length."""
    p = lane.centerline
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1))]
    back = min(back, s[-1] / 2)
    keep = s <= s[-1] - back if at_end else s >= back
    lane.centerline, lane.width = p[keep], lane.width[keep]


def widen_connectors(lanes_, connectors):
    """Connectors no tighter than a car can turn: where one is, the lanes it joins are cut back (the one it leaves at its
    end, the one it joins at its start, each by what its tightest connector needs), so a car can drive every link."""
    radius = min_turn_radius()

    def ends(c):
        a = next(lane for lane in lanes_.values() if c in lane.next)
        return a, lanes_[connectors[c].next[0]]

    def pose(lane, at_end, back):
        p = lane.centerline[:, :2]
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        u = s[-1] - back if at_end else back
        i = int(np.clip(np.searchsorted(s, u), 2, len(p) - 1))
        d = p[i] - p[i - 2] if at_end else p[min(i + 2, len(p) - 1)] - p[i]
        xy = np.array([np.interp(u, s, p[:, 0]), np.interp(u, s, p[:, 1])])
        return xy, d / max(np.linalg.norm(d), 1e-9)

    need_end, need_start, dropped, wide = {}, {}, [], {}
    for c in list(connectors):
        a, b = ends(c)
        for back in np.arange(0.0, 15.5, 0.5):
            pa, da = pose(a, True, back)
            pb, db = pose(b, False, back)
            if tightest_radius(bezier(pa, da, pb, db, 0.25)) >= radius:
                break
        else:
            # a U-turn across a road narrower than a car's turning circle: a wide one instead (lead out, a half circle a
            # car can drive, lead back in), bulging past the lanes by what the road lacks
            pa, da = pose(a, True, 0.0)
            pb, db = pose(b, False, 0.0)
            bulb = wide_u_turn(pa, da, pb, radius)
            if bulb is None:
                a.next.remove(c)
                del connectors[c]
                for jb in JUNCTIONS:
                    if c in jb["lanes"]:
                        jb["lanes"].remove(c)
                dropped.append(c)
            else:
                wide[c] = bulb
            continue
        need_end[a.name] = max(need_end.get(a.name, 0.0), float(back))
        need_start[b.name] = max(need_start.get(b.name, 0.0), float(back))
    for name, back in need_end.items():
        trim(lanes_[name], back, True)
    for name, back in need_start.items():
        trim(lanes_[name], back, False)
    tightest = math.inf
    for c, conn in connectors.items():
        a, b = ends(c)
        pa, da = pose(a, True, 0.0)
        pb, db = pose(b, False, 0.0)
        pts = wide[c] if c in wide else bezier(pa, da, pb, db, 1.0)
        if c in wide:
            conn.centerline, conn.width = xyz(pts), np.full(len(pts), conn.width[0])
            tightest = min(tightest, tightest_radius(pts))
            continue
        conn.centerline, conn.width = xyz(pts), np.full(len(pts), conn.width[0])
        r = tightest_radius(bezier(pa, da, pb, db, 0.25))
        tightest = min(tightest, r)
    print(f"connectors: the tightest turns on a {tightest:.1f} m radius (a car's tightest: {radius:.1f} m); "
          f"{len(wide)} U-turns widened past their road, {len(dropped)} dropped")


def wide_u_turn(pa, da, pb, radius):
    """A U-turn from ``pa`` (heading ``da``) round to ``pb`` (heading back) that a car can drive: a lead-out bending
    across to the half circle's start, the half circle (``radius``), a lead-back in; None when no lead fits."""
    side = (pb - pa) - ((pb - pa) @ da) * da
    w = float(np.linalg.norm(side))
    u = side / max(w, 1e-9)
    for lead in np.arange(radius, 6 * radius, 0.5):
        mid = (pa + pb) / 2 + da * lead
        q0, q1 = mid - radius * u, mid + radius * u
        theta = np.linspace(0, math.pi, max(8, int(math.pi * radius / 0.5)))[:, None]
        arc = mid + da * radius * np.sin(theta) - u * radius * np.cos(theta)
        out_, back = bezier(pa, da, q0, da, 0.25), bezier(q1, -da, pb, -da, 0.25)
        pts = np.vstack([out_[:-1], arc, back[1:]])
        if tightest_radius(pts) >= ARC_READBACK * radius:
            return resample(pts, 0.5)
    return None


def ease_lanes(lanes_):
    """Every lane bent no tighter than a car turns, as the runtime samples it (every 0.5 m): a kink in a street's line is
    eased by smoothing just there, its ends kept where they are so the lanes it joins still meet it."""
    radius = min_turn_radius()
    worst = math.inf
    for lane in lanes_.values():
        p = lane.centerline
        if len(p) < 5:
            continue
        xy = resample(p[:, :2], 0.5)
        for _ in range(200):
            k = 1.0 / np.maximum(np.array([tightest_radius(xy[max(i - 2, 0) : i + 3]) for i in range(len(xy))]), 1e-9)
            bad = np.where(k > 1.0 / (ARC_READBACK * radius))[0]
            bad = bad[(bad > 1) & (bad < len(xy) - 2)]
            if not len(bad):
                break
            near = np.unique(np.clip(np.r_[bad - 2, bad - 1, bad, bad + 1, bad + 2], 1, len(xy) - 2))
            xy[near] = (xy[near - 1] + 2 * xy[near] + xy[near + 1]) / 4
        if len(xy) != len(p) or not np.allclose(xy, p[:, :2]):
            lane.centerline = xyz(xy)
            lane.width = np.interp(np.linspace(0, 1, len(xy)), np.linspace(0, 1, len(p)), lane.width)
        worst = min(worst, tightest_radius(xy))
    print(f"lanes: the tightest bend on a {worst:.1f} m radius sampled every 0.5 m (a car's tightest: {radius:.1f} m)")


def bezier(p0, d0, p1, d1, step=1.0):
    L = float(np.linalg.norm(p1 - p0))
    h = max(L / 3, 1.0)
    c0, c1 = p0 + d0 * h, p1 - d1 * h
    t = np.linspace(0, 1, max(3, int(L / step) + 2))[:, None]
    return (1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * c0 + 3 * (1 - t) * t**2 * c1 + t**3 * p1


if args.osm:
    lanes = osm_lanes(args.osm)
    print(f"lanes from OpenStreetMap: {sum(1 for n in lanes if not n.startswith('conn_'))} lane stretches, "
          f"{sum(1 for n in lanes if n.startswith('conn_'))} connectors")

    def lane_beside(p, reach=12.0):
        """The lane a car parked at ``p`` pulls out into (and in from): the nearest lane with ``p`` on its right."""
        best = None
        for name, lane in lanes.items():
            if name.startswith("conn_"):
                continue
            j = int(np.argmin(np.linalg.norm(lane.centerline[:, :2] - p, axis=1)))
            d = float(np.linalg.norm(lane.centerline[j, :2] - p))
            dl = lane.centerline[min(j + 1, len(lane.centerline) - 1), :2] - lane.centerline[max(j - 1, 0), :2]
            if d < reach and np.array([dl[1], -dl[0]]) @ (p - lane.centerline[j, :2]) > 0 and (best is None or d < best[0]):
                best = (d, name)
        return best[1] if best else None

    def lanes_at(k):  # noqa: F811
        """The lane a car parked at edge point ``k`` pulls into: the nearest lane with the kerb on its right."""
        p, n_side = edge[k], ne[k]
        best = None
        for name, lane in lanes.items():
            if name.startswith("conn_"):
                continue
            j = int(np.argmin(np.linalg.norm(lane.centerline[:, :2] - p, axis=1)))
            d = float(np.linalg.norm(lane.centerline[j, :2] - p))
            dl = lane.centerline[min(j + 1, len(lane.centerline) - 1), :2] - lane.centerline[max(j - 1, 0), :2]
            right = np.array([dl[1], -dl[0]])
            if d < 9 and right @ n_side > 0 and (best is None or d < best[0]):
                best = (d, name)
        return (best[1], None) if best else None


# ---------------------------------------------------------------- parking spots
spots = []
scene_root = args.root_prim or "dimpi5_loop"
for car in cars:
    style = "parallel" if car["along"] > 0.85 else ("perpendicular" if car["along"] < 0.4 else "angled")
    if args.osm:
        lane = lane_beside(car["xy"])  # kerbside or in a row of stalls: the lane beside it, on its right
    else:
        lane = lanes_at(car["k"])[0] if 0 < car["out"] < 14 and lane_reaches(car["k"]) else None
    spots.append(ParkingSpot(f"spot_{len(spots):03d}", xyz(car["xy"])[0], car["yaw"],
                             (round(car["size"][0] + 1.2, 2), round(car["size"][1] + 0.5, 2)), style, lane,
                             f"/{scene_root}/things/{names.get(car['id'], car['id'])}"))
occupied = len(spots)
taken = np.zeros(N, bool)
s_idx = np.arange(N)
for car in cars:
    if car["kerb"]:
        gap = np.minimum(np.abs(s_idx - car["k"]), N - np.abs(s_idx - car["k"]))
        taken |= gap <= car["size"][0] / 2 + 0.6
off = np.array([park_off[j] for j in seg_of])
centre_k = edge - off[:, None] * ne
obstacles_all = np.array([[o["pose"][0], o["pose"][1], OBSTACLE_R[o["build"]]] for o in index
                          if OBSTACLE_R.get(o["build"], 0) > 0]).reshape(-1, 3)
stand = np.array([o["pose"][:2] for o in index if o["build"] not in ("car", "manhole", "ceiling", "window", "door", "garage_door")])
ok = (~taken & (paint == 0) & (corner_near > 12) & (label_at(centre_k) == ROAD)
      & (label_at(edge - 2.9 * ne) == ROAD))
# nothing standing in the bay: every obstacle (with its radius) clear of a parked car's side by 0.25 m, and anything
# else standing (a sign, a meter) 1.3 m from the bay's centre line
if len(obstacles_all):
    gap = np.linalg.norm(centre_k[:, None] - obstacles_all[None, :, :2], axis=2) - obstacles_all[None, :, 2]
    ok &= gap.min(1) > 2.4 / 2 + 0.25
ok &= cKDTree(stand).query(centre_k)[0] > 1.3
need = int(np.ceil(CAR_LEN + 0.5))
k = 0
while k < N:
    run = (np.arange(k, k + need)) % N
    if ok[run].all() and lane_reaches(run[0]) and lane_reaches(run[-1]):
        mid = run[need // 2]
        drive = -te[mid]  # parked facing the way the kerb lane drives
        spots.append(ParkingSpot(f"spot_{len(spots):03d}", xyz(centre_k[mid])[0], float(np.arctan2(drive[1], drive[0])),
                                 (CAR_LEN, 2.4), "parallel", lanes_at(mid)[0], None))
        k += need
    else:
        k += 1
# a free spot a car would park across a lane in is no spot: the cars behind would queue for its whole stay
def blocks_a_lane(spot):
    fwd = np.array([math.cos(spot.heading), math.sin(spot.heading)])
    side = np.array([-fwd[1], fwd[0]])
    for lane in lanes.values():
        rel = lane.centerline[:, :2] - spot.center[:2]
        if np.any((np.abs(rel @ fwd) < spot.size[0] / 2) & (np.abs(rel @ side) < 1.85 / 2 + spot.size[1] / 2 - 0.2)):
            return True
    return False


free_before = len(spots) - occupied
spots = spots[:occupied] + [sp for sp in spots[occupied:] if not blocks_a_lane(sp)]
spots = [ParkingSpot(f"spot_{k:03d}", sp.center, sp.heading, sp.size, sp.style, sp.lane, sp.occupant) for k, sp in enumerate(spots)]
print(f"parking: {occupied} occupied (the parked cars), {len(spots) - occupied} free kerb spots "
      f"({free_before - (len(spots) - occupied)} dropped: a car parked there would stand in a lane)")

# ---------------------------------------------------------------- crosswalks: where the walk crossed a road
# Each stretch of the walkway over road labels (the recorder crossed a street or a driveway there) is a crosswalk 3 m
# wide along it, crossing the lanes that pass through it: cars wait for anyone on it.
crosswalks = []
on_road = label_at(centre) == ROAD
on_road = ndimage.binary_closing(on_road, np.ones(3, bool)) | on_road
runs, _ = ndimage.label(on_road)
for k in range(1, runs.max() + 1):
    idx = np.nonzero(runs == k)[0]
    idx = np.arange(max(idx[0] - 2, 0), min(idx[-1] + 3, len(centre)))
    if len(idx) < 3:
        continue
    pts, t = centre[idx], tangents(centre)[idx]
    side = np.c_[-t[:, 1], t[:, 0]] * 1.5
    # its outline is the hull of the band, so a walk that doubled back over the road still gives a simple polygon
    band_pts = np.vstack([pts + side, pts - side])
    poly = band_pts[ConvexHull(band_pts).vertices]
    crossed = [name for name, lane in lanes.items()
               if np.min(np.linalg.norm(lane.centerline[:, None, :2] - pts[None], axis=2)) < 2.5]
    crosswalks.append(Crosswalk(f"crosswalk_{len(crosswalks):02d}", xyz(poly), crossed, "measured"))
print(f"crosswalks: {len(crosswalks)} where the walk crossed a road, crossing {sum(len(c.lanes) for c in crosswalks)} lanes")

# ---------------------------------------------------------------- walk areas: label polygons
def hole_free(geom):
    """geom's polygons, each split by a vertical line through one of its holes until no piece has a hole."""
    from shapely.ops import split

    todo, out = list(getattr(geom, "geoms", [geom])), []
    while todo:
        g_ = todo.pop()
        if g_.geom_type != "Polygon" or g_.is_empty:
            continue
        if not g_.interiors:
            out.append(g_)
            continue
        x_ = shapely.Polygon(g_.interiors[0]).representative_point().x
        y0_, y1_ = g_.bounds[1] - 1, g_.bounds[3] + 1
        todo += list(split(g_, shapely.LineString([(x_, y0_), (x_, y1_)])).geoms)
    return out


areas = []
COSTS = {SIDEWALK: ("sidewalk", {"pedestrian": 1.0, "vehicle": float("inf")}),
         GRASS: ("grass", {"pedestrian": 3.0, "vehicle": float("inf")}),
         ROAD: ("road", {"pedestrian": 20.0, "vehicle": 1.0})}
for value, (kind, cost) in COSTS.items():
    # road from the labels; sidewalk only the street's strips; grass and the rest are filler, which no one walks
    mask = ((LABELS == ROAD) & ~WALLS if value == ROAD else (STRIPS & ~WALLS) if value == SIDEWALK else np.zeros_like(STRIPS))
    mask = mask.astype(np.uint8)
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    # contour (col=j, row=i) in label index space -> world xy at cell centres
    world = lambda cnt: np.c_[ORIGIN[0] + (cnt[:, 0, 1] + 0.5) * CELL, ORIGIN[1] + (cnt[:, 0, 0] + 0.5) * CELL]
    for k_, cnt in enumerate(contours):
        if hierarchy[0][k_][3] != -1 or cv2.contourArea(cnt) * CELL * CELL < 4.0 or len(cnt) < 3:
            continue
        holes_ = [world(contours[h]) for h in range(len(contours)) if hierarchy[0][h][3] == k_ and len(contours[h]) >= 3]
        # an outline has no holes, so what it rings (a block's buildings, a wall) is cut out: the area is split through
        # each hole until none is left inside a piece
        for piece in hole_free(shapely.Polygon(world(cnt), holes_).buffer(0)):
            if piece.area < 4.0:
                continue
            xy = np.asarray(piece.simplify(CELL).exterior.coords)[:-1]
            areas.append(WalkArea(f"{kind}_{sum(a.area == kind for a in areas):03d}", xyz(xy), kind, cost))
print(f"walk areas: {len(areas)} polygons")

# ---------------------------------------------------------------- attractors and obstacles
walk_tree = cKDTree(centre)
attractors = []
for o in index:
    if o["build"] not in ("bench", "door"):
        continue
    p = np.array(o["pose"][:2])
    d, k = walk_tree.query(p)
    if d > 8:
        continue
    face = centre[k] - p
    attractors.append(Attractor(f"{o['build']}_{o['id']}", xyz(p)[0], float(np.arctan2(face[1], face[0])),
                                "sit" if o["build"] == "bench" else "stand",
                                (10.0, 60.0) if o["build"] == "bench" else (3.0, 12.0), 8.0))
obstacles = np.array([[o["pose"][0], o["pose"][1], OBSTACLE_R[o["build"]]] for o in index
                      if OBSTACLE_R.get(o["build"], 0) > 0])
print(f"attractors: {len(attractors)}, obstacles: {len(obstacles)}")

# ---------------------------------------------------------------- looks: what the agents look like
# The scene library's cars (not trucks or vans) and its people at their own real size (the library's models are), as look classes the engine's agent bodies inherit; referenced from the traffic layer's folder (live/layers/) as
# the scene's objects name the library, so the scene carries their files and the engine serves none.
LIBRARY = SB / "live" / "library"
from traffic_looks import library_looks  # noqa: E402

looks = library_looks(LIBRARY)
print(f"looks: {sum(lk.kind == 'vehicle' for lk in looks)} cars, {sum(lk.kind == 'pedestrian' for lk in looks)} people from {LIBRARY}")

tmap = TrafficMap(list(lanes.values()), walkways, areas, crosswalks, spots, attractors, obstacles, Flow(),
                  looks=looks,
                  junctions=[Junction(jb["name"], xyz(jb["outline"]), jb["lanes"], jb["phases"]) for jb in JUNCTIONS],
                  doc="Where this scene's cars drive and park and its people walk (traffic_layer.py, recording2sim_traffic): "
                      "lanes with their wander bands, the walk as a sidewalk walkway, label polygons, parking spots from the parked cars, "
                      "guessed corner crosswalks, benches and doors as attractors, street furniture as obstacles.")
layer = OUT / "traffic.usda"
if layer.exists():
    layer.unlink()
tmap.write_usd(layer)
meta = {"lanes": len(lanes), "uturns": uturns, "streets_without_lanes": [j for j, st in enumerate(streets) if not st["drivable"]], "corners": len(corners), "street_edge_m": N, "edge_on_curb_lines": round(float(snapped.mean()), 3), "spots_occupied": occupied,
        "spots_free": len(spots) - occupied, "walkway_m": len(centre), "areas": len(areas),
        "crosswalks": len(crosswalks), "attractors": len(attractors), "obstacles": len(obstacles),
        "curb_lines_from": str(pieces)}
(OUT / "meta.json").write_text(json.dumps(meta, indent=1))
print(f"wrote {layer}")

# ---------------------------------------------------------------- a place to watch it from
# An Xform overlooking the walkway and the street beside it, 25 m along the walk from its start: across the road and
# back along the street, 6 m up, looking at the walkway (a camera mounts on it as the Environment's `watch` mount).
from pxr import Gf, Sdf, Usd, UsdGeom  # noqa: E402

walk_s = 25
wp, wt = centre[walk_s], tangents(centre)[walk_s]
to_road = -np.array([-wt[1], wt[0]])
if label_at(wp + 9 * to_road)[0] != ROAD:
    to_road = -to_road
cam = wp + 18 * to_road - 16 * wt
look = wp - cam
cam_z = float(z_at(wp)[0]) + 6.0
yaw = float(np.degrees(np.arctan2(look[1], look[0])))
pitch = float(np.degrees(np.arctan2(6.0 - 1.0, np.linalg.norm(look))))
if args.watch:  # where the traffic passes, chosen by looking (traffic_check trails, or renders of candidate poses)
    cam, target = np.array(args.watch[:2]), np.array(args.watch[3:])
    cam_z, look = args.watch[2], target[:2] - cam
    yaw = float(np.degrees(np.arctan2(look[1], look[0])))
    pitch = float(np.degrees(np.arctan2(cam_z - target[2], np.linalg.norm(look))))
# (a spawn point of its own: a camera mounted under the traffic scope would share the traffic module's namespace,
# and a mount must be a frame of the scene, which a spawn point is even in a snapshot that only references layers)
WATCH = "traffic_watch"


def define_watch(stage, root):
    watch = UsdGeom.Xform.Define(stage, f"/{root}/spawns/{WATCH}")
    watch.GetPrim().SetMetadata("documentation", "Where to watch the traffic from: across the street from the walkway, looking at it (+x forward, a camera's mount)")
    watch.GetPrim().SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["DimosSpawnAPI"]))
    watch.AddTranslateOp().Set(Gf.Vec3d(float(cam[0]), float(cam[1]), cam_z))
    watch.AddRotateXYZOp().Set(Gf.Vec3f(0.0, pitch, yaw))
    room = UsdGeom.Cube.Define(stage, f"/{root}/spawns/{WATCH}/volume")
    room.CreatePurposeAttr("guide")
    room.CreateSizeAttr(1.0)  # a camera's housing fits in a metre cube


print(f"watch point {cam.round(1)} z {cam_z:.1f}, yaw {yaw:.0f}, pitch {pitch:.0f}")

# ---------------------------------------------------------------- the check image
from dimos.packages.sim2.traffic.plot import plot_map  # noqa: E402

plot_map(TrafficMap.from_usd(layer), OUT / "check.png", labels=(LABELS, CELL, ORIGIN))
print(f"wrote {OUT / 'check.png'}")

# ---------------------------------------------------------------- into the scene
if args.scene:
    from pxr import Gf, Sdf, Usd

    scene_dir = args.scene.parent
    (scene_dir / "traffic").mkdir(exist_ok=True)
    target = scene_dir / "traffic" / "traffic.usda"
    target.write_bytes(layer.read_bytes())
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    stage_layer = Sdf.Layer.FindOrOpen(str(args.scene))
    root = stage_layer.defaultPrim
    with Sdf.ChangeBlock():
        path = Sdf.Path(f"/{root}/traffic")
        spec = stage_layer.GetPrimAtPath(path) or Sdf.PrimSpec(stage_layer.GetPrimAtPath(f"/{root}"), "traffic", Sdf.SpecifierDef, "Scope")
        spec.referenceList.prependedItems.clear()
        spec.referenceList.prependedItems.append(Sdf.Reference("traffic/traffic.usda"))
        spec.assetInfo = {"version": f"sha256:{digest}"}
    # A spawn point the traffic's own module mounts on: the scene's origin, its volume all the traffic.
    pts = np.vstack([l.centerline for l in tmap.lanes] + [w.centerline for w in tmap.walkways])
    lo, hi = pts.min(0) - [10, 10, 3], pts.max(0) + [10, 10, 6]
    spawns = stage_layer.GetPrimAtPath(f"/{root}/spawns")
    if spawns.nameChildren.get("traffic"):
        del spawns.nameChildren["traffic"]
    stage_layer.Save()
    stage = Usd.Stage.Open(stage_layer)
    spawn = stage.DefinePrim(f"/{root}/spawns/traffic", "Xform")
    from pxr import UsdGeom  # noqa: E402

    spawn.SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["DimosSpawnAPI"]))
    UsdGeom.Xformable(spawn).AddTranslateOp().Set(Gf.Vec3d(0, 0, 0))
    volume = UsdGeom.Cube.Define(stage, f"/{root}/spawns/traffic/volume")
    volume.CreatePurposeAttr("guide")
    volume.CreateSizeAttr(1.0)
    volume.AddTranslateOp().Set(Gf.Vec3d(*((lo + hi) / 2)))
    volume.AddScaleOp().Set(Gf.Vec3f(*map(float, hi - lo)))
    stage_layer.Save()
    print(f"added /{root}/traffic (sha256 {digest[:12]}) and the spawn point /{root}/spawns/traffic to {args.scene}")

# ---------------------------------------------------------------- the live scene's owner layer (scene_ws.py put traffic)
if args.live:
    import hashlib as _hashlib

    digest = _hashlib.sha256(layer.read_bytes()).hexdigest()
    data_name = f"traffic_{digest[:12]}.usda"
    (OUT / data_name).write_bytes(layer.read_bytes())
    pts = np.vstack([l.centerline for l in tmap.lanes] + [w.centerline for w in tmap.walkways])
    lo, hi = pts.min(0) - [10, 10, 3], pts.max(0) + [10, 10, 6]
    root = "dimpi5_loop"
    owner = Sdf.Layer.CreateAnonymous(".usda")
    owner.defaultPrim = root
    stage = Usd.Stage.Open(owner)
    stage.SetMetadata("metersPerUnit", 1.0)
    stage.SetMetadata("upAxis", "Z")
    top = stage.OverridePrim(f"/{root}")
    scope = stage.DefinePrim(f"/{root}/traffic", "Scope")
    scope.GetReferences().AddReference(data_name)
    scope.SetAssetInfo({"version": f"sha256:{digest}"})
    stage.OverridePrim(f"/{root}/spawns")
    spawn = stage.DefinePrim(f"/{root}/spawns/traffic", "Xform")
    spawn.SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["DimosSpawnAPI"]))
    UsdGeom.Xformable(spawn).AddTranslateOp().Set(Gf.Vec3d(0, 0, 0))
    volume = UsdGeom.Cube.Define(stage, f"/{root}/spawns/traffic/volume")
    volume.CreatePurposeAttr("guide")
    volume.CreateSizeAttr(1.0)
    volume.AddTranslateOp().Set(Gf.Vec3d(*((lo + hi) / 2)))
    volume.AddScaleOp().Set(Gf.Vec3f(*map(float, hi - lo)))
    for path_ in (f"/{root}", f"/{root}/spawns"):
        owner.GetPrimAtPath(path_).specifier = Sdf.SpecifierOver  # overs: the scene defines them
    define_watch(stage, root)
    (OUT / "layer.usda").write_text(owner.ExportToString())
    print(f"owner layer {OUT / 'layer.usda'} referencing {data_name}: scene_ws.py <sim_live> --agent <you> put traffic {OUT / 'layer.usda'} --asset {OUT / data_name}")
