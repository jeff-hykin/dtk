"""Build and place every reviewed object (model/decisions.jsonl, written by looking at object_cards.py's sheets) as its
own model, then remove penetrations: model-model and model-facade overlaps are measured with MuJoCo's own collision
(mj_geomDistance on the convex hulls the sim uses) and resolved by sliding the less certain object out (horizontally),
or, for a facade the walk passed behind or one whose street level is open and has a car or pillar inside it, by
opening that facade's ground floor (an arcade). Writes model/objects/<id>.{usda,glb,json}, model/objects/index.json,
model/facades_open.json and model/penetration_report.json.

Placement per object: ground height from stage A's ground grid; yaw from the fitted box (or the points' main axis when
the decision says fit_yaw); a model larger than its box (a car seen from one side) grows away from the camera, keeping
the faces that were seen; trees take their canopy and poles their height from the map points above them; doors,
windows and shutters are panels on the nearest facade's street face.

usage: python build_objects.py <sim_build> [--max-depth 0.10]
"""

import argparse
import functools
import json
from pathlib import Path
import sys

import mujoco
import numpy as np
import shapely
import trimesh
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
import library as lib  # noqa: E402
import object_models as om  # noqa: E402
import facing as fc  # noqa: E402
from facade_pieces import merge_spans, pieces  # noqa: E402
from pole_top import pole_top, reach_of  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("sim_build", type=Path)
parser.add_argument("--max-depth", type=float, default=0.10, help="penetration (m) still allowed after resolving")
parser.add_argument("--target", type=float, default=0.02, help="resolve until no penetration exceeds this (m)")
parser.add_argument("--rounds", type=int, default=30)
parser.add_argument("--no-library", action="store_true", help="code-built models only (no library meshes)")
args = parser.parse_args()

sb = args.sim_build
model_dir = sb / "model"
out = model_dir / "objects"
out.mkdir(parents=True, exist_ok=True)
objects = json.loads((sb / "detect" / "objects.json").read_text())
objects = {o["id"]: o for o in (objects["objects"] if isinstance(objects, dict) else objects)}
decisions = [json.loads(line) for line in (model_dir / "decisions.jsonl").read_text().splitlines() if line.strip()]
facade_raw = {f["id"]: f for f in json.loads((sb / "detect" / "facades.json").read_text())["facades"]}
# what coverage.py found the models miss, as residual_models.py modelled it
if (model_dir / "objects_extra.json").exists():
    objects.update({o["id"]: o for o in json.loads((model_dir / "objects_extra.json").read_text())["objects"]})
    decisions += [json.loads(line) for line in (model_dir / "decisions_extra.jsonl").read_text().splitlines() if line.strip()]
# headings (and positions) decided by looking at each object in its context: curb, lane, parking lines, neighbours
if (model_dir / "placement.jsonl").exists():
    placement = {d["id"]: d for d in map(json.loads, filter(str.strip, (model_dir / "placement.jsonl").read_text().splitlines()))}
    decisions = [{**d, **{k: v for k, v in placement.get(d["id"], {}).items() if k != "id"}} for d in decisions]
# the library model picked for each object by comparing its photos with the candidates (model_choice.jsonl: id, asset)
if (model_dir / "model_choice.jsonl").exists():
    choice = {d["id"]: d["asset"] for d in map(json.loads, filter(str.strip, (model_dir / "model_choice.jsonl").read_text().splitlines()))}
    decisions = [{**d, "asset": choice[d["id"]]} if d["id"] in choice else d for d in decisions]
if (model_dir / "facades_extra.json").exists():
    facade_raw.update({f["id"]: f for f in json.loads((model_dir / "facades_extra.json").read_text())["facades"]})
facades = json.loads((model_dir / "facades" / "index.json").read_text())
g = np.load(sb / "ground.npz")
height, cell, origin = g["height"], float(g["cell"]), g["origin_xy"].astype(float)
valid_cells = np.argwhere(~np.isnan(height))
cell_tree = cKDTree(valid_cells)
cams = np.load(sb / "traj.npz")["T_map_cam"][:, :3, 3]
cam_tree = cKDTree(cams[:, :2])
points = np.load(sb / "map_points.npz")["xyz"].astype(np.float64)
points_tree = cKDTree(points[:, :2])


@functools.cache
def colored_voxels():
    """The photos' colors on the lidar map (voxels the keyframes saw): (xyz, rgb, xy tree), read when first asked."""
    cv = np.load(sb / "colored_voxels.npz")
    xyz = cv["xyz"].astype(np.float64)
    return xyz, cv["rgb"], cKDTree(xyz[:, :2])



def ground_at(xy) -> float:
    i, j = np.floor((np.asarray(xy) - origin) / cell).astype(int)
    if 0 <= i < height.shape[0] and 0 <= j < height.shape[1] and not np.isnan(height[i, j]):
        return float(height[i, j])
    _, k = cell_tree.query((i, j))
    return float(height[tuple(valid_cells[k])])


def seen_ground_at(xy):
    """The ground grid's height at xy where the lidar saw ground there, else None."""
    i, j = np.floor((np.asarray(xy) - origin) / cell).astype(int)
    if 0 <= i < height.shape[0] and 0 <= j < height.shape[1] and not np.isnan(height[i, j]):
        return float(height[i, j])
    return None


def facade_frame(f):
    front0, front1, normal = (np.array(f["box"][k]) for k in ("front0", "front1", "normal"))
    length = np.linalg.norm(front1 - front0)
    return front0, front1, (front1 - front0) / length, normal, length


def nearest_facade(xy, reach=1.5):
    """The facade whose street face is nearest xy within reach, with xy's position along it and its offset out of it."""
    best = None
    for f in facades:
        front0, _, along, normal, length = facade_frame(f)
        s = float((xy - front0) @ along)
        d = float((xy - front0) @ normal)
        if -0.5 < s < length + 0.5 and abs(d) < reach and (best is None or abs(d) < abs(best[2])):
            best = (f, s, d)
    return best


def points_above(xy, radius, z0, z1, exclude_walls=True):
    idx = points_tree.query_ball_point(xy, radius)
    p = points[idx]
    p = p[(p[:, 2] > z0) & (p[:, 2] < z1)]
    if exclude_walls and len(p):
        keep = np.ones(len(p), bool)
        for f in facades:
            front0, _, along, normal, length = facade_frame(f)
            s = (p[:, :2] - front0) @ along
            d = (p[:, :2] - front0) @ normal
            keep &= ~((s > -0.3) & (s < length + 0.3) & (d < 0.6) & (d > -3))
        p = p[keep]
    return p


def shaft_radius(xy, z):
    """A pole's shaft radius from its map points at 1-2.5 m: a circle fitted (algebraic), refitted on the points
    within 4 cm of it; None unless it is a clean circle (median residual under 2 cm, radius 2-40 cm)."""
    p = points_above(xy, 0.45, z + 1.0, z + 2.5, exclude_walls=False)[:, :2]
    if len(p) < 30:
        return None
    keep = np.ones(len(p), bool)
    for _ in range(3):
        q = p[keep]
        if len(q) < 20:
            return None
        A = np.c_[2 * q, np.ones(len(q))]
        s, *_ = np.linalg.lstsq(A, (q ** 2).sum(1), rcond=None)
        c, r = s[:2], float(np.sqrt(max(s[2] + s[:2] @ s[:2], 0)))
        res = np.abs(np.hypot(*(p - c).T) - r)
        keep = res < 0.04
    return r if np.median(res[keep]) < 0.02 and 0.02 <= r <= 0.4 and keep.mean() > 0.5 else None


def trunk_at(xy, z, reach):
    """A tree's trunk in the map points: the compact (under 0.8 m across) cluster of 20+ points at 0.4-1.6 m above the
    ground within reach of xy nearest to it, or None (a crown with nothing seen under it, a staked sapling)."""
    p = points_above(xy, reach, z + 0.4, z + 1.6)[:, :2]
    p = p[:: max(1, len(p) // 2000)]
    if len(p) < 20:
        return None
    # 0.25 m: points of one trunk are within a lidar ring's spacing of each other at street range
    label = fcluster(linkage(p, "single"), 0.25, "distance")
    trunks = [p[label == k] for k in set(label)]
    trunks = [q.mean(0) for q in trunks if len(q) >= 20 and np.ptp(q, axis=0).max() < 0.8]
    return min(trunks, key=lambda c: float(np.hypot(*(c - xy)))) if trunks else None


def well_color(xy, z):
    """A sapling's tree well as the photos colored it (colored_voxels.npz): the median color of the ground voxels
    0.3-0.7 m from its trunk (inside a 1.2-1.4 m well, outside the trunk and its stakes), when that ring is warmer than
    the pavement 1.2-1.8 m out (more red over blue: wood chips or soil, not concrete) by more than the pavement's own
    spread of it (1.4826 MAD); else None: the sapling stands in the pavement (obj0169: its ring as grey as the walk)."""
    voxels, voxel_rgb, voxel_tree = colored_voxels()

    def ring(r0, r1):
        i = np.array(voxel_tree.query_ball_point(xy, r1), int)
        q = voxels[i]
        keep = (np.hypot(q[:, 0] - xy[0], q[:, 1] - xy[1]) >= r0) & (np.abs(q[:, 2] - z) < 0.1)
        return voxel_rgb[i[keep]].astype(float)
    inner, walk = ring(0.3, 0.7), ring(1.2, 1.8)
    if len(inner) < 20 or len(walk) < 20:
        return None
    warmth = lambda c: c[:, 0] - c[:, 2]
    spread = 1.4826 * float(np.median(np.abs(warmth(walk) - np.median(warmth(walk)))))
    if np.median(warmth(inner)) - np.median(warmth(walk)) <= spread:
        return None
    return [int(v) for v in np.median(inner, axis=0)]


def trunk_diameter(xy, z):
    """A trunk's diameter at breast height (0.8-1.6 m up, around the standard 1.3 m) from its points within 0.6 m of xy
    (the trunk_at center): a circle fitted to the largest cluster (algebraic, refitted on the points near it, as
    shaft_radius), when it is a clean circle (median residual under 3 cm, the lidar's noise on a wall here, and most
    points on it); else twice the 90th-percentile distance from the cluster's center, which reads 25-40% wide (the
    sensor sees half a trunk: obj0177 0.31 m against its circle's 0.22, vf23's thin trunk drawn thick). None under 20."""
    p = points_above(xy, 0.6, z + 0.8, z + 1.6)[:, :2]
    if len(p) < 20:
        return None
    p = p[:: max(1, len(p) // 2000)]
    label = fcluster(linkage(p, "single"), 0.1, "distance")
    q = p[label == np.bincount(label).argmax()]
    if len(q) < 20:
        return None
    keep = np.ones(len(q), bool)
    for _ in range(4):
        A = np.c_[2 * q[keep], np.ones(keep.sum())]
        sol, *_ = np.linalg.lstsq(A, (q[keep] ** 2).sum(1), rcond=None)
        c, r = sol[:2], float(np.sqrt(max(sol[2] + sol[:2] @ sol[:2], 0)))
        res = np.abs(np.hypot(*(q - c).T) - r)
        keep = res < max(0.03, 2 * float(np.median(res)))
        if keep.sum() < 20:
            break
    if keep.sum() >= 20 and float(np.median(res[keep])) < 0.03 and keep.mean() > 0.5:
        return 2 * r
    return float(2 * np.percentile(np.hypot(*(q - q.mean(0)).T), 90))


def main_axis(o) -> float:
    pf = sb / "detect" / o["points_file"]
    xy = np.load(pf)["xyz"][:, :2]
    xy = xy - xy.mean(0)
    _, _, vt = np.linalg.svd(xy, full_matrices=False)
    return float(np.arctan2(vt[0, 1], vt[0, 0]))


# two-wheelers: a box's yaw has no front (vf03's scooter, the bike at the rack and the motorcycle all faced backwards);
# the front is the end that stands taller (a scooter's stem over its deck, handlebars over the rear wheel), unless a
# heading read from the photo is decided (placement.jsonl yaw_deg)
TWO_WHEELERS = {"scooter", "bicycle", "motorcycle"}
# each one's length, width and height where the decision gives none (a typical adult bike, motorcycle and kick scooter)
TWO_WHEELER_SIZE = {"bicycle": (1.7, 0.5, 1.0), "motorcycle": (2.0, 0.7, 1.07), "scooter": (1.2, 0.5, 1.12)}
# kinds only ever drawn by a library model: their box above is the size it is fitted to, never drawn
LIBRARY_ONLY = TWO_WHEELERS | {"bench", "sign_pole", "bike_rack", "traffic_cone"}


def front_by_height(o, yaw) -> tuple[float, dict]:
    """The heading of a two-wheeler whose points stand clearly taller at one end of its box (that end the front), else
    its box's yaw; and what was measured."""
    b = o["box"]
    p = np.load(sb / "detect" / o["points_file"])["xyz"]
    along = (p[:, :2] - np.array(b["center"][:2])) @ np.array([np.cos(yaw), np.sin(yaw)])
    third = b["size"][0] / 6
    ends = [p[along > third, 2], p[along < -third, 2]]
    if min(len(e) for e in ends) < 10:
        return yaw, {"front": "box yaw (too few points at an end)"}
    plus, minus = (float(np.percentile(e, 95)) for e in ends)
    info = {"top_plus_m": round(plus, 2), "top_minus_m": round(minus, 2)}
    # 5 cm: the points' height noise at an end (95th percentile of a few dozen points)
    if abs(plus - minus) < 0.05:
        return yaw, {**info, "front": "box yaw (ends level)"}
    return (yaw if plus > minus else yaw + np.pi), {**info, "front": "taller end"}


def row_heading(dec, c, yaw) -> float:
    """A car whose box is shorter than the car (only its front or rear seen) has no heading in its box (the box's long
    side can be the car's width): it takes the heading of the nearest car within 10 m whose heading is known (decided,
    or its box as long as the car), the direction nearer its own box's."""
    best, best_d = None, 10.0
    for other in decisions:
        o = objects.get(other["id"])
        if other is dec or other["build"] != "car" or o is None:
            continue
        size = o["box"]["size"]
        if "yaw_deg" in other:
            heading = np.radians(other["yaw_deg"])
        elif size[0] >= 0.8 * other.get("length", size[0]):
            heading = o["box"]["yaw"]
        else:
            continue
        d = float(np.hypot(*(np.array(other.get("xy", o["box"]["center"][:2])) - c[:2])))
        if d < best_d:
            best, best_d = heading, d
    if best is None:
        return yaw
    return min((best, best + np.pi), key=lambda h: abs(np.angle(np.exp(1j * (h - yaw)))))


def grow(center, yaw, box_size, new_size, observed):
    """Centers for a model bigger than its box, preferred first: keep the seen faces and grow toward the unseen side
    (away from the camera); then the other ways it could grow, for when the preferred one runs into something."""
    c = np.array(center[:2], float)
    choices = [[0.0], [0.0]]
    axes = {"length": np.array([np.cos(yaw), np.sin(yaw)]), "width": np.array([-np.sin(yaw), np.cos(yaw)])}
    _, k = cam_tree.query(c)
    toward_cam = cams[k, :2] - c
    for i, name in enumerate(("length", "width")):
        delta = new_size[i] - box_size[i]
        if delta <= 0:
            continue
        a = axes[name]
        plus, minus = f"+{name}" in observed, f"-{name}" in observed
        if plus and not minus:
            first = -1.0
        elif minus and not plus:
            first = 1.0
        else:
            first = -float(np.sign(toward_cam @ a or 1.0))
        choices[i] = [first * delta / 2, -first * delta / 2, 0.0]
    out = []
    for dl in choices[0]:
        for dw in choices[1]:
            out.append(c + axes["length"] * dl + axes["width"] * dw)
    return out


def stairs_from_treads(p, center, gz, dec):
    """A flight from its treads, as the points show them: points on near-horizontal surfaces (local normal within 25
    degrees of up) between the ground and the top fall into height levels, one per tread. Each tread's points are a
    strip along its edge; the climb runs perpendicular to the edges, toward the higher treads (the line through the
    treads' centers, as height rises). A wall or dock face beside the flight is vertical, so it can't pull the climb
    toward itself (the plane fit did: vf20's steel stairs climbed into the dock instead of along it). None when
    fewer than 3 treads show."""
    if len(p) < 50:
        return None
    tree = cKDTree(p)
    up = np.zeros(len(p))
    for i, nb in enumerate(tree.query_ball_point(p, 0.1)):
        if len(nb) >= 6:
            x = p[nb] - p[nb].mean(0)
            up[i] = abs(np.linalg.eigh(x.T @ x)[1][2, 0])
    h = p[:, 2] - gz
    flat = (up > 0.9) & (h > 0.08) & (h < 1.6)
    if flat.sum() < 50:
        return None
    # heights come in the map's 4 cm voxel steps: histogram at that step, each level its count over +-4 cm
    hist, edges = np.histogram(h[flat], bins=np.arange(0.06, 1.66, 0.04))
    smooth = np.convolve(hist, np.ones(3), "same")
    levels = []
    for i in np.argsort(-smooth):
        z = (edges[i] + edges[i + 1]) / 2
        if smooth[i] < 30:
            break
        if all(abs(z - other) >= 0.09 for other in levels):
            levels.append(z)
    levels.sort()
    treads = []
    for z in levels:
        xy = p[flat & (np.abs(h - z) < 0.04), :2]
        if len(xy) < 15:
            continue
        w, v = np.linalg.eigh(np.cov((xy - xy.mean(0)).T))
        treads.append((z, xy.mean(0), v[:, 1], xy))
    # the treads of one flight: centers in a row, each the next one up and over (a level far off the line, the dock
    # top beside it, the floor, a ledge, is not one of them); a level any count can show, so a big dock top can't
    # drown the treads (a share of all flat points did: 3 of vf20's 6 treads)
    # every pair of levels proposes a line (center against height); the line most levels sit on (within 0.25 m) is
    # the flight: dropping the worst level one at a time let the dock's levels steer the line away from the treads
    if len(treads) < 3:
        return None
    Z = np.array([t[0] for t in treads])
    C = np.array([t[1] for t in treads])
    best = None
    for i in range(len(treads)):
        for j in range(i + 1, len(treads)):
            slope_xy = (C[j] - C[i]) / (Z[j] - Z[i])
            # a real flight climbs 0.18-0.40 m of run per 0.10-0.21 m of rise
            if not 0.8 <= np.linalg.norm(slope_xy) <= 4.0:
                continue
            off = np.linalg.norm(C - (C[i] + np.outer(Z - Z[i], slope_xy)), axis=1)
            inliers = off < 0.25
            score = (inliers.sum(), -off[inliers].sum())
            if best is None or score > best[0]:
                best = (score, inliers)
    if best is None or best[0][0] < 3:
        return None
    treads = [t for t, keep in zip(treads, best[1]) if keep]
    Z = np.array([t[0] for t in treads])
    C = np.array([t[1] for t in treads])
    coef, *_ = np.linalg.lstsq(np.c_[Z, np.ones(len(Z))], C, rcond=None)
    Z = np.array([t[0] for t in treads])
    run_per_rise = float(np.linalg.norm(coef[0]))
    d = coef[0] / max(run_per_rise, 1e-6)
    across = np.array([-d[1], d[0]])
    riser = float(np.median(np.diff(Z)))
    if not 0.09 <= riser <= 0.22:
        return None
    # the top tread is one riser below what the flight climbs onto (a dock or a landing): that level, where the points
    # show one, is the rise (vf20's 6 treads to 0.88 m reach the dock at 1.0 m)
    above = [z for z in levels if abs(z - (Z.max() + riser)) < 0.06]
    rise = float(dec.get("height", above[0] if above else Z.max()))
    steps = int(dec.get("steps") or max(1, round(rise / riser)))
    tread = riser * run_per_rise
    tread = tread if 0.18 <= tread <= 0.40 else 0.28
    pts = np.vstack([t[3] for t in treads])
    t_ = pts @ across
    t0, t1 = np.percentile(t_, [3, 97])
    # the flight's foot: the lowest tread's back edge, steps it below; the top of the flight is where it meets what it
    # climbs onto (the dock top is the layout's: top_edge and top_z say where it must be)
    low = treads[int(np.argmin(Z))]
    first = int(round(low[0] / riser))
    s_low = float(np.percentile(low[3] @ d, 50))
    s_foot = s_low - (first - 0.5) * tread
    landing = 0.0
    run = steps * tread
    s_mid = s_foot + run / 2
    mid = d * s_mid + across * (t0 + t1) / 2
    return {"center": mid.tolist(), "yaw": float(np.arctan2(d[1], d[0])), "run": run, "width": float(max(t1 - t0, 0.6)), "rise": rise,
            "steps": steps, "riser": rise / steps, "tread": tread, "landing": landing, "slope_deg": float(np.degrees(np.arctan(1 / max(run_per_rise, 1e-6)))),
            "treads_seen": len(treads), "top_edge": [(mid + d * run / 2 + across * k * (t1 - t0) / 2).tolist() for k in (-1, 1)], "top_z": gz + rise, "measured": "treads"}


def measure_stairs(center, size, box_yaw, gz, dec):
    """A flight of stairs from the map points in its box: per 0.1 m cell the lowest surface with substance (>= 3
    points within 6 cm: a tread, not the rail above it); a plane fitted to the cells between the ground and the top
    (trimmed) gives the climb direction and slope; the biggest connected patch of cells on it is the flight (its
    width); the rise is the level just past its top end (the landing); the riser count is the one whose levels the
    cells line up with best (risers 10-21 cm); the tread is riser / slope, the standard 28 cm when that is outside
    22-40 cm. The decision's `steps` and `height` win when given."""
    from scipy import ndimage as ndi
    u = np.array([np.cos(box_yaw), np.sin(box_yaw)])
    v = np.array([-u[1], u[0]])
    p = points[points_tree.query_ball_point(center, np.hypot(*size[:2]) / 2 + 0.5)]
    rel = p[:, :2] - center
    a_, w_, h_ = rel @ u, rel @ v, p[:, 2] - gz
    keep = (np.abs(a_) < size[0] / 2 + 0.3) & (np.abs(w_) < size[1] / 2 + 0.3) & (h_ > 0.06) & (h_ < 2.5)
    rel, h_ = rel[keep], h_[keep]
    key = np.floor(rel[:, 0] / 0.1).astype(np.int64) * 100000 + np.floor(rel[:, 1] / 0.1).astype(np.int64)
    order = np.lexsort((h_, key))
    key, h_, rel = key[order], h_[order], rel[order]
    starts = np.r_[0, np.flatnonzero(np.diff(key)) + 1, len(key)]
    cells = []
    for s0, s1 in zip(starts[:-1], starts[1:]):
        hs = h_[s0:s1]
        ok = np.flatnonzero(hs[2:] - hs[:-2] < 0.06) if len(hs) > 2 else []
        if len(ok):
            cells.append((*rel[s0:s1].mean(0), float(np.median(hs[ok[0]:ok[0] + 3]))))
    fallback = {"center": center.tolist(), "yaw": box_yaw, "run": size[0], "width": size[1], "rise": float(dec.get("height", min(size[2], 1.2))), "landing": 0.0}
    fallback["steps"] = int(dec.get("steps") or max(1, round(fallback["rise"] / 0.17)))
    from_treads = stairs_from_treads(p[keep], center, gz, dec)
    if from_treads:
        return from_treads
    if len(cells) < 30:
        return {**fallback, "measured": False}
    cells = np.array(cells)
    xy, h = cells[:, :2], cells[:, 2]
    top = float(np.percentile(h, 90))
    sloped = (h > 0.1 * top) & (h < 0.9 * top)
    fit = sloped.copy()
    if fit.sum() < 10:
        return {**fallback, "measured": False}
    for _ in range(5):
        coef, *_ = np.linalg.lstsq(np.c_[xy[fit], np.ones(fit.sum())], h[fit], rcond=None)
        res = np.abs(np.c_[xy, np.ones(len(xy))] @ coef - h)
        fit = sloped & (res < max(0.08, np.percentile(res[fit], 70)))
    grad = coef[:2]
    slope = float(np.linalg.norm(grad))
    d = grad / max(slope, 1e-6)
    s, t = xy @ d, xy @ np.array([-d[1], d[0]])
    gi, gj = np.floor(s / 0.1).astype(int), np.floor(t / 0.1).astype(int)
    grid = np.zeros((gi.max() - gi.min() + 1, gj.max() - gj.min() + 1), bool)
    grid[gi[fit] - gi.min(), gj[fit] - gj.min()] = True
    lab, _ = ndi.label(ndi.binary_closing(grid, np.ones((3, 3))), np.ones((3, 3)))
    patch = fit & (lab[gi - gi.min(), gj - gj.min()] == np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    if patch.sum() < 15:
        patch = fit
    t0, t1 = np.percentile(t[patch], [5, 95])
    s_top = float(np.percentile(s[patch], 97))
    past = (s > s_top - 0.1) & (s < s_top + 1.5) & (t > t0) & (t < t1) & (h > 0.6 * top)
    rise = float(dec.get("height", np.median(h[past]) if past.sum() > 5 else top))
    steps = dec.get("steps")
    if steps:
        # a decided step count bounds the rise, risers 10-21 cm (cells past two low steps can be the wall behind them)
        rise = float(np.clip(rise, 0.10 * steps, 0.21 * steps))
    else:
        score = {n: float(np.mean(np.cos(2 * np.pi * h[patch] / (rise / n)))) for n in range(1, 13) if 0.10 <= rise / n <= 0.21}
        steps = max(score, key=score.get) if score else max(1, round(rise / 0.17))
    tread = (rise / steps) / max(slope, 1e-6)
    tread = tread if 0.22 <= tread <= 0.40 else 0.28
    landing = float(np.clip(np.percentile(s[past], 90) - s_top, 0.0, 1.5)) if past.sum() > 5 else 0.0
    run = steps * tread + landing
    # the flight's top edge stays where the points put it; the model runs from steps treads below it to the landing
    s_mid = s_top - steps * tread + run / 2
    mid = d * s_mid + np.array([-d[1], d[0]]) * (t0 + t1) / 2
    return {"center": (center + mid).tolist(), "yaw": float(np.arctan2(d[1], d[0])), "run": run, "width": float(max(t1 - t0, 0.6)), "rise": rise,
            "steps": int(steps), "riser": rise / steps, "tread": tread, "landing": landing, "slope_deg": float(np.degrees(np.arctan(slope))), "measured": True}


def build(dec, o, scale=1.0):
    """(parts in the object frame, x, y, z, yaw, info) for one decision; scale shrinks its footprint (see relieve)."""
    b = o["box"]
    c, size, yaw = np.array(b["center"], float), np.array(b["size"], float), float(b["yaw"])
    if scale != 1.0:
        size = size * np.array([scale, scale, 1.0])
        dec = {**dec, **{k: dec[k] * scale for k in ("length", "width") if k in dec}}
    if dec.get("fit_yaw"):
        yaw = main_axis(o)
    info = {}
    if dec["build"] in TWO_WHEELERS and "yaw_deg" not in dec:
        yaw, info["heading"] = front_by_height(o, yaw)
    if "yaw_deg" in dec:
        yaw = float(np.radians(dec["yaw_deg"]))
    if "xy" in dec:
        c = np.array([*dec["xy"], c[2]], float)
    kind = dec["build"]
    rgb = tuple(dec.get("rgb", (128, 128, 128)))
    L = dec.get("length", size[0])
    W = dec.get("width", size[1])
    xy = c[:2]
    z = ground_at(xy)
    top = c[2] + size[2] / 2 - z
    H = dec.get("height", top)
    if kind == "car":
        H = dec.get("height", min(top, 2.0))
        if "yaw_deg" not in dec and size[0] < 0.6 * L:
            turned = row_heading(dec, c, yaw)
            if abs(np.sin(turned - yaw)) > 0.7:
                size = size[[1, 0, 2]]  # the box seen across: its sides swap
            yaw = turned
            info["heading_from_row"] = True
        # a placement xy is the final center, fitted in context; growing from the detected box would move it
        info["candidates"] = [c[:2]] if "xy" in dec else grow(c, yaw, size, (L, W), o.get("faces_observed", []))
        xy = info["candidates"][0]
        z = ground_at(xy)
        if dec.get("kind") == "smart":
            parts = om.smart_car(L, W, H, rgb, tuple(dec.get("trim_rgb", (25, 25, 28))))
        else:
            parts = om.car(L, W, H, rgb, dec.get("kind", "sedan"))
    elif kind == "bench":
        parts = [om.box(L, W, H, at=(0, 0, H / 2))]  # the measured box its library bench is stretched to
    elif kind == "planter":
        # its plants library shrubs (a planter the library has no model for: a row of pots, an odd size), never a lump
        parts = om.planter_variant(L, W, H, rgb, dec.get("variant", "box"), tuple(dec.get("plant_rgb", (48, 70, 40))), dec.get("plant_height", 0.5), dec.get("pot_rgbs"),
                                   seed=int(o["id"][3:]), plants=om.lumps if args.no_library else lib.shrub_parts)
    elif kind == "column":
        # a column's place and footprint come from its points above head height: what stands at its foot (vf18's
        # bins, a standpipe, a bollard) fell inside its box, and a column built on that box sat on the bins and pushed
        # them out of the scene
        R = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
        p = points_above(xy, np.hypot(size[0], size[1]) / 2 + 0.3, z + 1.5, z + 2.6, exclude_walls=False)
        if len(p) > 30:
            local = (p[:, :2] - xy) @ R.T
            p = p[(np.abs(local[:, 0]) < size[0] / 2 + 0.3) & (np.abs(local[:, 1]) < size[1] / 2 + 0.3)]
        if len(p) > 30:
            local = (p[:, :2] - xy) @ R.T
            lo, hi = np.percentile(local, 3, axis=0), np.percentile(local, 97, axis=0)
            xy = xy + ((lo + hi) / 2) @ R
            L, W = max(hi[0] - lo[0], 0.2), max(hi[1] - lo[1], 0.2)
            info["footprint_from_points_above_m"] = 1.5
        parts = om.column(dec.get("height", 3.0), min(L, 1.2), min(W, 1.2), rgb, dec.get("variant", "square"))
    elif kind == "pole":
        # the shaft as wide as its points say (a circle fitted at 1-2.5 m, above a base sleeve), the decided radius
        # where they don't show a clean circle (vf04's 20 cm pole had been decided 40)
        shaft = shaft_radius(xy, z)
        r = shaft if shaft is not None else dec.get("radius", 0.12)
        if shaft is not None:
            info["shaft_radius_from_points"] = round(shaft, 3)
            dec = {**dec, "radius": shaft}
        # the top as the lidar saw it, head and all (obj0023's head stood 2.5 m above its shaft's top, 0.6 m out on its
        # arm): the library fits its model's height to it, at one uniform scale; a top the lidar never saw (obj0133:
        # 127 points, none above 2.9 m) keeps the decided (photographed) height
        measured = pole_top(points, points_tree, xy, z, reach_of(dec))
        h = max(dec.get("height", 4.0), measured)
        info["measured_top"] = round(measured, 3)
        parts = om.traffic_signal(h, rgb) if dec.get("signal") else om.pole(h, r, rgb, arm=dec.get("arm", 0.0))
    elif kind == "sign_pole":
        h, plate = dec.get("height", 2.8), dec.get("plate", (0.6, 0.6))
        parts = [om.box(plate[0], plate[0], h, at=(0, 0, h / 2))]  # the decided size its library sign is fitted to
    elif kind == "bollard":
        parts = om.bollard(dec.get("height", 1.0), dec.get("radius", 0.1), rgb)
    elif kind == "hydrant":
        parts = om.hydrant(dec.get("height", 0.85), rgb, tuple(dec.get("cap_rgb", rgb)))
    elif kind == "tree":
        variant = dec.get("variant", "")
        # a tree stands on its trunk: a big crown's box is centered on the crown, which leans off it (obj0174 1.4 m)
        trunk = None if "xy" in dec else trunk_at(xy, z, float(np.clip(np.hypot(*size[:2]) / 2, 0.5, 2.5)))
        if trunk is not None:
            info["trunk_from_points_m"] = round(float(np.hypot(*(trunk - xy))), 2)
            xy = trunk
            z = ground_at(xy)
        # a young tree's box holds its stakes and watering bag; its trunk is a sapling's
        trunk_r = 0.05 if variant == "young" else float(np.clip(min(size[0], size[1]) / 2, 0.06, 0.3))
        dec = {**dec, "trunk_r": trunk_r}  # the code-built tree's trunk (a library tree keeps its own proportions)
        if variant == "young":
            # a planted sapling as the library draws one: its stakes where the photo shows them, in a mulched well
            # where the photos show one, the mulch their color (a decision's "variants" and mulch_rgb win)
            well = well_color(xy, z)
            if well is not None and "mulch_rgb" not in dec:
                dec = {**dec, "mulch_rgb": well}
                info["mulch_rgb_from_photos"] = well
            dec = {**dec, "variants": {"stakes": "wood" if dec.get("stake") else "none", "tree_well": "mulch" if well is not None else "none", **(dec.get("variants") or {})}}
        if trunk is not None and variant != "young":
            # the library picks the variant whose trunk is as thick as this one's (a young tree's cluster is its
            # stakes and bag, not its trunk)
            td = trunk_diameter(xy, z)
            if td is not None:
                info["trunk_d_m"] = round(td, 3)
                dec = {**dec, "trunk_d": td}
        defaults = {"small": (3.0, 1.0, 1.0), "young": (3.5, 0.8, 1.8), "bare": (5.0, 1.8, 2.0), "": (7.0, 2.2, 2.5)}[variant]
        p = points_above(xy, 3.5 if variant in ("", "bare") else 1.5, z + (0.8 if variant == "small" else 1.6), z + 20)
        if len(p) > 60:
            dist = np.linalg.norm(p[:, :2] - xy, axis=1)
            tree_h = float(np.percentile(p[:, 2], 98) - z)
            bottom = float(np.percentile(p[:, 2], 5) - z)
            radius = float(np.clip(np.percentile(dist, 90), 0.6, 4.0))
            info["canopy_from_points"] = int(len(p))
        else:
            tree_h, radius, bottom = defaults
        tree_h = max(tree_h, bottom + 0.8)
        parts = om.tree_variant(tree_h, radius, bottom, trunk_r, tuple(dec.get("leaf_rgb", (45, 72, 40))), tuple(dec.get("bark_rgb", (90, 72, 55))), variant, seed=int(o["id"][3:]), stake=dec.get("stake", False), bag_rgb=dec.get("bag_rgb"))
    elif kind == "bike_rack":
        rack_h = dec.get("height", 0.85)
        parts = [om.box(max(min(L, 3.0), 0.8), W, rack_h, at=(0, 0, rack_h / 2))]  # the size its library rack is fitted to
    elif kind in TWO_WHEELERS:
        # the decided size (a two-wheeler's lidar box is too thin to measure it by) its library model is fitted to
        tl, tw, th = (dec.get(k, d) for k, d in zip(("length", "width", "height"), TWO_WHEELER_SIZE[kind]))
        parts = [om.box(tl, tw, th, at=(0, 0, th / 2))]
    elif kind == "traffic_cone":
        # a row of cones: one library cone each, evenly along the measured row
        n = dec.get("count", 1)
        cone_h = dec.get("height", H)
        parts = []
        for i in range(n):
            found = lib.library_parts({**dec, "count": 1}, W, W, cone_h, rgb, seed=int(o["id"][3:]) + i)
            if not found:
                raise SystemExit(f"{o['id']}: no library traffic_cone model in the asset cache (cones are never code-built)")
            parts += om.place(found[0], (i - (n - 1) / 2) * L / n, 0, 0, 0)
            info["library"] = found[1]
    elif kind == "wheelie_bin":
        # a row of bins: each its own color (`rgbs`: a gray one beside a blue one), each a library bin where there is one
        n = dec.get("count", 1)
        rgbs = [tuple(c) for c in dec.get("rgbs", [rgb] * n)]
        bin_h = float(np.clip(dec.get("height", top), 0.9, 1.25))
        parts = []
        for i in range(n):
            found = None if args.no_library else lib.library_parts({**dec, "count": 1}, 0.72, 0.6, bin_h, rgbs[i], seed=int(o["id"][3:]) + i)
            if found:
                bin_parts = found[0]
                info["library"] = found[1]
            else:
                bin_parts = om.wheelie_bin(0.72, 0.6, bin_h, rgbs[i])
                if dec.get("lid_rgb"):
                    bin_parts[1] = (bin_parts[1][0], tuple(dec["lid_rgb"]), True)
            parts += om.place(bin_parts, (i - (n - 1) / 2) * 0.66, 0, 0, 0)
    elif kind == "trash_can":
        if dec.get("variant") == "square":
            # a square receptacle (vf26's black bins with a white liner on top)
            side = float(np.clip(min(L, W), 0.45, 0.8))
            parts = om.generic_block(side, side, min(max(H, 0.7), 1.2), rgb)
        else:
            parts = om.trash_can(min(max(H, 0.6), 1.2), float(np.clip(min(L, W) / 2, 0.22, 0.4)), rgb)
    elif kind == "ceiling":
        # the underside of an open ground floor: a slab where the map has it, up off the ground
        z0 = c[2] - size[2] / 2 - z
        parts = [om.box(L, W, size[2], at=(0, 0, z0 + size[2] / 2), rgb=rgb)]
    elif kind == "generic_block":
        parts = om.generic_block(L, W, H, rgb)
    elif kind == "low_wall":
        parts = om.low_wall(L, W, H, rgb)
    elif kind == "manhole":
        d = float(np.clip(min(size[0], size[1]), 0.6, 0.9))
        parts = om.manhole(d, rgb, dec.get("variant", "round"), tuple(dec["rim_rgb"]) if dec.get("rim_rgb") else None)
    elif kind == "stairs":
        # the real flight measured from the map points: which way it climbs, its rise, riser count, tread and width
        # (the box held the railings, the landing and the dock beside it: a 2.4 m block climbing into the wall)
        # measured from the ground at the flight's own foot (the detection's ground_z, from the points under it): the
        # ground grid at the box's center can be the dock top beside it, which put every tread level one riser off
        z = float(o["ground_z"]) if o.get("ground_z") is not None else z
        # a decided foot height (from the points before the flight: the lot it stands on) wins
        z = float(dec.get("foot_z", z))
        m = measure_stairs(c[:2], size, float(b["yaw"]), z, dec)
        info["stairs"] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()}
        # a flight beside a wall (within 6 degrees of its face and 0.4 m of it) runs along it and stays out of its slab:
        # turned to the face and moved off it to 2 cm (obj0141 climbed 2.6 degrees into its dock face, 17 cm in)
        d_ = np.array([np.cos(m["yaw"]), np.sin(m["yaw"])])
        near_f = nearest_facade(np.array(m["center"]), reach=1.5)
        if near_f:
            f_, _, _ = near_f
            front0_, _, along_, normal_, _ = facade_frame(f_)
            face0 = front0_ + normal_ * f_.get("offset", 0.0)
            if abs(d_ @ normal_) < np.sin(np.radians(6)):
                d2 = along_ if d_ @ along_ > 0 else -along_
                a2 = np.array([-d2[1], d2[0]])
                c_ = np.array(m["center"])
                cornersxy = [c_ + d2 * sr * m["run"] / 2 + a2 * sw * m["width"] / 2 for sr in (-1, 1) for sw in (-1, 1)]
                gap = min((q - face0) @ normal_ for q in cornersxy)
                if -0.4 < gap < 0.02:
                    m["center"] = (c_ + normal_ * (0.02 - gap)).tolist()
                    m["yaw"] = float(np.arctan2(d2[1], d2[0]))
                    m["along_wall"] = {"facade": f_["id"], "moved_m": round(0.02 - gap, 3)}
                    if "top_edge" in m:
                        mid_ = np.array(m["center"]) + d2 * m["run"] / 2
                        m["top_edge"] = [(mid_ + a2 * k * m["width"] / 2).tolist() for k in (-1, 1)]
                    info["stairs"] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()}
        xy, yaw = np.array(m["center"]), m["yaw"]
        # steel stairs are open treads at medium and high; low stays the simple solid flight
        open_tread = dec.get("material") == "steel" and lib.LOD != "low"
        parts = om.stairs(m["run"], m["width"], m["rise"], rgb, tuple(dec.get("rail_rgb", (60, 60, 62))), m["steps"], m["landing"], open_tread)
    elif kind in ("door", "window", "garage_door"):
        near = nearest_facade(xy)
        length = float(dec.get("length", max(size[0], size[1])))  # a door decided wider than its box (the lidar's panel)
        z0 = 0.0
        if kind == "window":
            z0 = max(0.0, c[2] - size[2] / 2 - z)
            H = size[2]
        else:
            H = dec.get("height", top)
        if near:
            f, s, _ = near
            front0, _, along, normal, _ = facade_frame(f)
            xy = front0 + along * s
            yaw = float(np.arctan2(along[1], along[0]))
            # panel y runs out of the wall: turn so local +y is the facade normal
            if np.cross(np.r_[along, 0], np.r_[normal, 0])[2] < 0:
                yaw += np.pi
            z = ground_at(xy + normal * 0.5)
            if kind != "window":
                # the sill is the doorstep: the highest seen ground from 0.5 m out to 0.5 m in (a step up at the
                # threshold, or the floor inside seen through the door), up to 0.4 m over the street in front
                step_up = [seen_ground_at(xy + normal * t) for t in (0.25, 0.05, -0.2, -0.45)]
                step_up = [h for h in step_up if h is not None and h - z <= 0.4]
                z = max([z] + step_up)
            if "sill_z" in dec:  # decided from its photos: the door stands at the top of its steps
                H, z = H - (float(dec["sill_z"]) - z), float(dec["sill_z"])
            info["facade"] = f["id"]
            if kind == "garage_door":
                # the opening starts where the points behind the face do: a loading dock's roll-up stands on the
                # dock's ledge (vf20's obj0280 on f010's truck ledge ~1.1 m up), so its sill is the ledge, not the
                # street in front; the face below it stays wall (the ledge's face)
                near_pts = points[points_tree.query_ball_point(xy, length / 2 + 0.6)]
                rel_ = near_pts[:, :2] - (front0 + normal * f.get("offset", 0.0))
                s_, d_ = rel_ @ along, rel_ @ normal
                behind = (np.abs(s_ - s) < length / 2 - 0.15) & (d_ > -0.8) & (d_ < -0.1) & (near_pts[:, 2] > z) & (near_pts[:, 2] < z + 2.0)
                if behind.sum() >= 30:
                    sill = float(np.percentile(near_pts[behind, 2], 5))
                    if sill - z > 0.4:
                        info["sill_over_street_m"] = round(sill - z, 3)
                        H = H - (sill - z)
                        z = sill
        # a sill decided from the photos (relations.py apply: the roll-up's sill on the dock's ledge) wins; its top stays
        if "sill_z" in dec and kind != "window":
            H, z = H - (float(dec["sill_z"]) - z), float(dec["sill_z"])
            info["sill_decided"] = dec["sill_z"]
        parts = om.wall_panel(length, H, rgb, tuple(dec.get("frame_rgb", (40, 40, 40))), kind, z0, dec.get("variant", ""))
    else:
        raise ValueError(f"no builder for {kind}")
    # LEVERAGE EXISTING ASSET LIBRARIES: where the library has this kind, its mesh replaces the code-built one, fitted
    # to the code-built model's footprint and height (which carry the measured and decided size) and painted the
    # photographed color; the code-built model stays where the library has nothing, or for a row of several (cones)
    if dec.get("count", 1) == 1 and not args.no_library and kind != "traffic_cone":
        lo = np.min([m.bounds[0] for m, _, c in parts if c != "hull_only"], axis=0)
        hi = np.max([m.bounds[1] for m, _, c in parts if c != "hull_only"], axis=0)
        paint = tuple(dec.get("leaf_rgb", (45, 72, 40))) if kind == "tree" else rgb
        found = lib.library_parts(dec, *(hi - lo), paint, seed=int(o["id"][3:]))
        if found:
            lib_parts, provenance = found
            shift = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
            if lib.kind_for(dec, float(hi[0] - lo[0])) in lib.STANDS_ON_BASE | lib.POSTS:
                # the library model stands on its base (a trunk, a shaft): on the code-built one's base, where the
                # points put it, not on its box's middle (a street light's arm)
                shift[:2] = lib.base_center(np.vstack([m.vertices for m, _, c in parts if c != "hull_only"]))
            for m, _, _ in lib_parts:
                m.apply_translation(shift)
            if kind == "tree" and (dec.get("stake") or dec.get("bag_rgb")):
                # a young tree's stakes and watering bag stay with the library tree (what the photo shows at its foot):
                # the code-built ones, less the stakes a model draws itself (its "stakes" variant, set below)
                drawn = any(getattr(m, "variants", {}).get("stakes", "none") != "none" for m, _, _ in lib_parts)
                bag = parts[-1:] if dec.get("bag_rgb") else []
                stakes = parts[len(parts) - len(bag) - 2:len(parts) - len(bag)] if dec.get("stake") and not drawn else []
                lib_parts = lib_parts + stakes + bag
            parts = lib_parts
            info["library"] = provenance
    if kind in LIBRARY_ONLY and not info.get("library"):
        raise SystemExit(f"{o['id']}: no library model fits this {kind} ({dec.get('variant', '')}): these kinds are never code-built")
    return parts, float(xy[0]), float(xy[1]), z, yaw, info


# ---------------------------------------------------------------- build all
# vehicles that came or went during the walk (transient.py) are not part of the static scene
transient = json.loads((model_dir / "transient.json").read_text()) if (model_dir / "transient.json").exists() else {}
# and the lidar's own answer, per pass (vehicle_passes.py): a car whose spot a later pass saw empty left; the scene is
# the last pass, so it is left out as well
vehicle_passes = json.loads((model_dir / "vehicle_passes.json").read_text()) if (model_dir / "vehicle_passes.json").exists() else {}
transient = {**{oid: {"left": v["passes"]} for oid, v in vehicle_passes.items() if v["state"] == "left"}, **transient}
# the modular layout (layout.py) lays manhole covers flush in its ground slabs: built here too they were doubled
layout_lays_manholes = (model_dir / "layout" / "pieces.json").exists()
street_facing = fc.Facing(sb)
placed = {}
for dec in decisions:
    if dec["build"] == "skip" or dec["id"] in transient or (dec["build"] == "manhole" and layout_lays_manholes):
        continue
    o = objects[dec["id"]]
    parts, x, y, z, yaw, info = build(dec, o)
    # a thing with a facing (a street light's or mast's arm, a signal's or a sign's face) turns to its street
    # (facing.py: the arm over the road, perpendicular to the curb; a face toward the near lane's oncoming traffic),
    # about its pose, where its points put the pole; a decided yaw_deg or "facing" (read from the photo) wins
    kind_, asset_ = fc.object_kind({"build": dec["build"], "decision": dec, "info": info})
    mf = fc.model_facing(kind_, asset_)
    if mf is not None and "yaw_deg" not in dec and not dec.get("facing"):
        tgt, why_ = street_facing.target(mf[1], (x, y))
        if tgt is not None:
            turn = fc.turn_deg(np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]) @ mf[0], tgt, kind_)
            yaw += float(np.radians(turn))
            info["facing"] = {"turned_deg": round(turn, 1), "why": why_}
    placed[dec["id"]] = {"o": o, "parts": parts, "x": x, "y": y, "z": z, "yaw": yaw, "info": info, "dec": dec, "certainty": o.get("n_points", 0) * o.get("n_frames", 1)}
print(f"built {len(placed)} objects, {sum(1 for e in placed.values() if e['info'].get('library'))} from the asset library")

# the same thing detected twice (two hydrants side by side where there is one): the same kind of object with its
# center within the narrow side of its footprint of another's is a duplicate, and the better-supported one stays
duplicates = {}
ROWS = ("wheelie_bin", "trash_can", "traffic_cone", "bollard", "bike_rack")
ids = sorted(placed, key=lambda k: -placed[k]["certainty"])
for i, a in enumerate(ids):
    if a in duplicates:
        continue
    ea = placed[a]
    for b in ids[i + 1 :]:
        eb = placed[b]
        if b in duplicates or eb["dec"]["build"] != ea["dec"]["build"] or ea["dec"]["build"] in ("door", "window", "garage_door", "ceiling"):
            continue
        # within the narrow side of their footprints: two hydrants 0.38 m apart merge, two cars parked side by side don't
        width = lambda k: min(placed[k]["dec"].get("width", objects[k]["box"]["size"][1]), *objects[k]["box"]["size"][:2])
        reach = max(0.3, width(a), width(b))
        if ea["dec"]["build"] in ROWS:
            # things that stand shoulder to shoulder (bins, cones, bollards): two of them a bin's width apart are two
            # bins; only boxes on the same spot (centers within half the narrow side) are one thing seen twice
            reach = min(width(a), width(b)) / 2
        # and that look alike: a gray bin beside a green one, or a white SUV beside a dark car, are two things
        alike = np.linalg.norm(np.array(ea["dec"].get("rgb", [128] * 3)) - np.array(eb["dec"].get("rgb", [128] * 3))) < 45
        if alike and np.hypot(ea["x"] - eb["x"], ea["y"] - eb["y"]) < reach:
            duplicates[b] = a
for b in duplicates:
    del placed[b]
if duplicates:
    print(f"{len(duplicates)} duplicates dropped: {duplicates}")


# a "facade" the walk went around (cameras on both sides) lying along a vehicle is that vehicle's flat side (a box
# truck's), not a building: it goes, the vehicle stays
def vehicle_side(f) -> str | None:
    if facade_raw[f["facade"]].get("cameras_behind_frac", 0) < 0.3:
        return None
    front0, _, along, normal, length = facade_frame(f)
    for oid, e in placed.items():
        if e["dec"]["build"] != "car":
            continue
        b = objects[oid]["box"]
        rel = np.array(b["center"][:2]) - front0
        if abs(rel @ normal) < 1.5 and -1 < rel @ along < length + 1 and max(b["size"][:2]) > 0.6 * length:
            return oid
    return None


skipped = {f["id"]: vehicle_side(f) for f in facades}
skipped = {k: v for k, v in skipped.items() if v}
# kept across runs: once facade_model.py drops a facade it is not in the index to be found again
skip_path = model_dir / "facades_skip.json"
if skip_path.exists():
    skipped = {**json.loads(skip_path.read_text()), **skipped}
facades = [f for f in facades if f["id"] not in skipped]
skip_path.write_text(json.dumps(skipped, indent=1))
if skipped:
    print(f"facades that are a vehicle's side, dropped: {skipped}")


# ---------------------------------------------------------------- penetration check with MuJoCo's collision
is_object = lambda key: key.startswith("obj")


def facade_hulls(f, spans):
    """The facade's wall pieces as hulls: full height, except over each open stretch (s0, s1, open_height)."""
    front0, _, along, normal, length = facade_frame(f)
    hulls = []
    for s0, s1, h in pieces(length, spans or []):
        a, b = front0 + along * s0, front0 + along * s1
        back_a, back_b = a - normal * f["box"]["thickness"], b - normal * f["box"]["thickness"]
        hulls.append(np.array([(*p, zz) for zz in (f["bottom"] + h, f["top"]) for p in (a, b, back_b, back_a)]))
    return hulls


def world_hulls(entry):
    """The colliding parts' convex hulls placed in the world (only hull vertices are moved: copying a library mesh's
    visual parts, textures and all, every round is what made the penetration rounds slow)."""
    T = trimesh.transformations.rotation_matrix(entry["yaw"], (0, 0, 1))
    T[:3, 3] = (entry["x"], entry["y"], entry["z"])
    return [trimesh.transform_points(np.asarray(m.convex_hull.vertices), T) for m, _, collides in entry["parts"] if collides]


def measure(placed, open_facades):
    """Every overlap between two objects, or an object and a facade, as (depth, a, b) with depth > 0 meaning overlap."""
    spec = mujoco.MjSpec()
    owners = []
    for oid, entry in placed.items():
        # a door, window or roll-up stands in its opening in the wall on purpose (its panel collides, for the robot)
        if entry["dec"]["build"] in ("door", "window", "garage_door"):
            continue
        for hv in world_hulls(entry):
            owners.append((oid, hv))
    for f in facades:
        for hv in facade_hulls(f, open_facades.get(f["id"])):
            owners.append((f["id"], hv))
    for k, (_, hv) in enumerate(owners):
        center = hv.mean(0)
        spec.add_mesh(name=f"m{k}", uservert=(hv - center).ravel().tolist())
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"m{k}", pos=center.tolist(), contype=0, conaffinity=0)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    lo = np.array([hv.min(0) for _, hv in owners])
    hi = np.array([hv.max(0) for _, hv in owners])
    tree = cKDTree((lo + hi) / 2)
    radius = np.linalg.norm(hi - lo, axis=1) / 2
    worst = {}
    fromto = np.zeros(6)
    for i in range(len(owners)):
        for j in tree.query_ball_point((lo[i] + hi[i]) / 2, radius[i] + radius.max()):
            if j <= i or owners[i][0] == owners[j][0]:
                continue
            if np.any(lo[i] > hi[j]) or np.any(lo[j] > hi[i]):
                continue
            a, b = owners[i][0], owners[j][0]
            if not (is_object(a) or is_object(b)):
                continue  # facade against facade: walls meet at corners, not counted
            dist = mujoco.mj_geomDistance(model, data, i, j, 0.5, fromto)
            if dist < 0:
                key = (a, b) if a < b else (b, a)
                worst[key] = max(worst.get(key, 0.0), -dist)
    return sorted(((d, a, b) for (a, b), d in worst.items()), reverse=True)


# facade id -> how high (m above its bottom) its street level is open; the walk passing behind a wall opens it
def walked_behind(f):
    """Open stretches where the walk itself went behind the facade's street face (under an arcade or a building)."""
    front0, _, along, normal, length = facade_frame(f)
    s_ = (cams[:, :2] - front0) @ along
    d_ = (cams[:, :2] - front0) @ normal
    under = np.sort(s_[(d_ < -0.2) & (d_ > -15) & (s_ > 0) & (s_ < length)])
    spans = []
    for v in under:
        if spans and v - spans[-1][1] < 2.0:
            spans[-1][1] = v
        else:
            spans.append([v, v])
    return [(a - 1.0, b + 1.0, 3.1) for a, b in spans]


open_facades = {f["id"]: walked_behind(f) for f in facades if facade_raw[f["facade"]].get("cameras_behind_frac", 0) > 0.05}
open_facades = {k: v for k, v in open_facades.items() if v}

# The dock generator already removed these wall stretches from the composed scene.
# Use the same openings when placing objects: otherwise imaginary facade slabs
# push pots and other dock furniture off their measured platform positions.
dock_path = model_dir / "dock" / "docks.json"
if dock_path.exists():
    for fid, spans in json.loads(dock_path.read_text()).get("open", {}).items():
        open_facades[fid] = merge_spans(open_facades.get(fid, []) + spans)


def measured_inside(oid, f) -> float:
    """Fraction of the object's own map points that lie behind the facade's street face, within its span."""
    xyz = np.load(sb / "detect" / objects[oid]["points_file"])["xyz"]
    front0, _, along, normal, length = facade_frame(f)
    s_ = (xyz[:, :2] - front0) @ along
    d_ = (xyz[:, :2] - front0) @ normal
    within = (s_ > 0) & (s_ < length)
    return float(((d_ < -0.05) & within).sum() / max(1, within.sum()))
history, dropped = [], {}
STAY = ("wheelie_bin", "trash_can", "hydrant", "bench", "planter", "bollard", "pole", "sign_pole", "bike_rack", "traffic_cone")
MAX_NUDGE = 1.0


import photo_support  # noqa: E402

PHOTOS = photo_support.PhotoSupport(sb)
KEY_TS = [float(k["ts"]) for k in json.loads((sb / "keyframes.json").read_text())["keyframes"]]


def scene_pass(frames: list) -> list:
    """The detections of the walk's last pass among frames (a pass ends where no frame comes for 60 s, as transient.py
    groups them): the scene is the later pass, so a vehicle seen on two passes is judged where it stood on the later."""
    fs = sorted(frames, key=lambda f: KEY_TS[int(f["index"])])
    start = 0
    for i in range(1, len(fs)):
        if KEY_TS[int(fs[i]["index"])] - KEY_TS[int(fs[i - 1]["index"])] >= 60.0:
            start = i
    return fs[start:]


def photo_support_of(oid, frames) -> float:
    """How well object oid's placed box (its decided size, at its placed pose) lands on these detections' bboxes."""
    e = placed[oid]
    d, b = e["dec"], objects[oid]["box"]
    size = [d.get("length", b["size"][0]), d.get("width", b["size"][1]), d.get("height", b["size"][2])]
    return PHOTOS.support(frames, [e["x"], e["y"], e["z"] + size[2] / 2], size, e["yaw"])


def relieve(oid, push, why, other=None):
    """Get object oid out of an overlap: its next way of growing if it has one, else a nudge (at most MAX_NUDGE m in
    all), else it is dropped (listed in the report). Two vehicles that can't be pulled apart are one vehicle seen twice:
    the one whose placed box lands better on both detections' photos of the scene's pass stays, the other is dropped."""
    e = placed[oid]
    cands = e["info"].get("candidates", [])
    if e.get("cand", 0) + 1 < len(cands):
        e["cand"] = e.get("cand", 0) + 1
        e["x"], e["y"] = map(float, cands[e["cand"]])
        e["z"] = ground_at(cands[e["cand"]])
        return
    step = np.linalg.norm(push)
    if e.get("moved", 0.0) + step > MAX_NUDGE and e["dec"]["build"] != "car" and e.get("shrunk", 0) < 2:
        # a real thing pressed against another (a bench against its planter): smaller footprint, same spot
        e["shrunk"] = e.get("shrunk", 0) + 1
        e["parts"] = build(e["dec"], e["o"], 0.85 ** e["shrunk"])[0]
        return
    if e.get("moved", 0.0) + step > MAX_NUDGE:
        if e["dec"]["build"] in STAY:
            # real street furniture the photos show is never erased: it stays where it was measured, and the overlap
            # is listed (the other side of it is the wrong one more often: a column built on the bins at its foot)
            e["stuck"] = why
            return
        if other in placed and e["dec"]["build"] == "car" and placed[other]["dec"]["build"] == "car":
            # two cars on one spot: the one the lidar found there on the last pass (vehicle_passes.py) when only one
            # of them moved; two parked cars (both there throughout) are one car seen twice, and the photos decide
            moved = {k: vehicle_passes.get(k, {}).get("state") in ("arrived", "left") for k in (oid, other)}
            if moved[oid] != moved[other]:
                keep = oid if vehicle_passes.get(oid, {}).get("state") in ("arrived", "parked") else other
                gone = other if keep == oid else oid
                dropped[gone] = f"the same spot as {keep}, which the lidar found there on the last pass (vehicle_passes.py)"
                del placed[gone]
                return
            frames = scene_pass(photo_support.frames_of(objects[oid]) + photo_support.frames_of(objects[other]))
            mine, theirs = photo_support_of(oid, frames), photo_support_of(other, frames)
            why = f"the same vehicle as {other if mine <= theirs else oid} (photo support {mine:.2f} vs {theirs:.2f} over {len(frames)} frames)"
            if mine > theirs:
                dropped[other] = why
                del placed[other]
                return
        dropped[oid] = why
        del placed[oid]
        return
    e["x"] += push[0]
    e["y"] += push[1]
    e["moved"] = e.get("moved", 0.0) + step

# fixed things a vehicle never pushes: their poses come from a narrow shaft the lidar sees well, a vehicle's from a body
# often seen from one side (obj0271, a box truck grown over the column at its dock)
FIXED = ("column", "pole", "sign_pole", "bollard", "hydrant", "tree")
VOXEL = float(np.load(sb / "map_points.npz")["voxel_size"])


def refit_vehicle(oid, fixed) -> bool:
    """A vehicle in a fixed thing: the vehicle is re-fit, never the fixed thing. Its pose nearest the placed one (the
    farthest any corner of its footprint moves, at most MAX_NUDGE, in turns and shifts along its own axes a voxel
    apart) that clears the fixed thing's footprint and still covers as many of its own points (those not in the fixed
    thing) as the placed pose does. False when there is none."""
    e = placed[oid]
    keep_out = shapely.MultiPoint(np.vstack(world_hulls(placed[fixed]))[:, :2]).convex_hull
    own = np.load(sb / "detect" / objects[oid]["points_file"])["xyz"][:, :2]
    own = own[~shapely.contains_xy(keep_out, own[:, 0], own[:, 1])]
    local = np.vstack([np.asarray(m.convex_hull.vertices)[:, :2] for m, _, collides in e["parts"] if collides])
    local = np.asarray(shapely.MultiPoint(local).convex_hull.exterior.coords)[:-1]
    reach = np.linalg.norm(local, axis=1).max()
    shifts = np.arange(-MAX_NUDGE, MAX_NUDGE + VOXEL / 2, VOXEL)
    turns = np.arange(-MAX_NUDGE / reach, MAX_NUDGE / reach + VOXEL / reach / 2, VOXEL / reach)
    da, dw, dt = (g.ravel() for g in np.meshgrid(shifts, shifts, turns, indexing="ij"))
    c, s = np.cos(e["yaw"] + dt), np.sin(e["yaw"] + dt)
    ax, ay = np.cos(e["yaw"]), np.sin(e["yaw"])
    cx, cy = e["x"] + da * ax - dw * ay, e["y"] + da * ay + dw * ax
    corners = np.stack([cx[:, None] + c[:, None] * local[:, 0] - s[:, None] * local[:, 1],
                        cy[:, None] + s[:, None] * local[:, 0] + c[:, None] * local[:, 1]], -1)
    placed_corners = np.stack([e["x"] + ax * local[:, 0] - ay * local[:, 1], e["y"] + ay * local[:, 0] + ax * local[:, 1]], -1)
    change = np.linalg.norm(corners - placed_corners, axis=2).max(1)
    covered = lambda poly: int(shapely.contains_xy(poly, own[:, 0], own[:, 1]).sum())
    need = covered(shapely.Polygon(placed_corners))
    for k in np.argsort(change):
        if change[k] > MAX_NUDGE:
            return False
        poly = shapely.Polygon(corners[k])
        if not poly.intersects(keep_out) and covered(poly) >= need:
            e["refit"] = {"clear_of": fixed, "from": [round(e["x"], 2), round(e["y"], 2), round(float(np.degrees(e["yaw"])), 1)],
                          "corner_moved_m": round(float(change[k]), 2)}
            e["x"], e["y"], e["yaw"] = float(cx[k]), float(cy[k]), float(e["yaw"] + dt[k])
            e["z"] = ground_at((e["x"], e["y"]))
            e["refit"]["to"] = [round(e["x"], 2), round(e["y"], 2), round(float(np.degrees(e["yaw"])), 1)]
            return True
    return False


for rnd in range(args.rounds):
    overlaps = measure(placed, open_facades)
    big = [(d, a, b) for d, a, b in overlaps if d > args.target]
    history.append({"round": rnd, "overlaps": len(overlaps), "over_target": len(big), "deepest": overlaps[0][0] if overlaps else 0.0})
    print(f"round {rnd}: {len(overlaps)} overlaps, {len(big)} over {args.target} m, deepest {history[-1]['deepest']:.2f} m")
    if not big:
        break
    for d, a, b in big:
        if (is_object(a) and a not in placed) or (is_object(b) and b not in placed):
            continue
        a_obj, b_obj = is_object(a), is_object(b)
        if a_obj and b_obj:
            builds = {a: placed[a]["dec"]["build"], b: placed[b]["dec"]["build"]}
            vehicle = next((k for k in (a, b) if builds[k] == "car" and builds[b if k == a else a] in FIXED), None)
            if vehicle:
                fixed = b if vehicle == a else a
                if not refit_vehicle(vehicle, fixed):
                    # no pose of its own points clears it: the vehicle gives way as any mover does (never the fixed thing)
                    v = np.array([placed[vehicle]["x"] - placed[fixed]["x"], placed[vehicle]["y"] - placed[fixed]["y"]])
                    relieve(vehicle, v / (np.linalg.norm(v) or 1.0) * (d + 0.03), f"overlaps {fixed} by {d:.2f} m", fixed)
                continue
            # two objects: the less certain one moves away from the other, horizontally
            mover, other = (a, b) if placed[a]["certainty"] < placed[b]["certainty"] else (b, a)
            if placed[mover].get("stuck") and not placed[other].get("stuck"):
                mover, other = other, mover  # the one that can't move further stays; the other gives way
            v = np.array([placed[mover]["x"] - placed[other]["x"], placed[mover]["y"] - placed[other]["y"]])
            v = v / (np.linalg.norm(v) or 1.0)
            relieve(mover, v * (d + 0.03), f"overlaps {other} by {d:.2f} m", other)
        else:
            oid, fid = (a, b) if a_obj else (b, a)
            f = next(x for x in facades if x["id"] == fid)
            entry = placed[oid]
            raw = facade_raw[f["facade"]]
            # things that stand under buildings (a parked car, a pillar, steps up to a dock): where the lidar measured
            # one inside the slab, the wall is what's wrong there, that stretch of street level is open. A pole or a
            # tree against a wall is moved out instead (opening a 6 m slot for one once took a storefront away).
            under = entry["dec"]["build"] in ("car", "column", "stairs")
            # where it stands is known: its own points inside the slab, or (a car) a position decided by looking at its
            # photos in context (placement.jsonl xy): its model crossing the wall means the street level is open there.
            # A car's lidar points often see only its rear (vf17's obj0218, nosed into a stall under the building)
            placed_by_eye = entry["dec"]["build"] == "car" and "xy" in entry["dec"]
            if under and (raw.get("ground_floor_open") or placed_by_eye or measured_inside(oid, f) > 0.3):
                hull_points = np.vstack(world_hulls(entry))
                top = hull_points[:, 2].max()
                need = top - f["bottom"] + 0.3
                if need < f["top"] - f["bottom"] - 1.0:
                    # open just the stretch of wall the object stands in (now, or already by an object earlier this
                    # round, since this overlap was measured before that)
                    front0, _, along, _, _ = facade_frame(f)
                    s_ = (hull_points[:, :2] - front0) @ along
                    open_facades[fid] = merge_spans(open_facades.get(fid, []) + [(s_.min() - 0.3, s_.max() + 0.3, max(3.1, need))])
                    continue
            relieve(oid, np.array(f["box"]["normal"]) * (d + 0.03), f"inside facade {fid} by {d:.2f} m")

final = measure(placed, open_facades)
over = [(d, a, b) for d, a, b in final if d > args.max_depth]
report = {
    "max_allowed_m": args.max_depth,
    "checked_with": "mujoco.mj_geomDistance on the same convex collision hulls the scene USD gives the sim",
    "overlaps_total": len(final),
    "deeper_than_max": len(over),
    "deepest_m": final[0][0] if final else 0.0,
    "worst": [{"depth_m": round(d, 3), "a": a, "b": b} for d, a, b in final[:20]],
    "rounds": history,
    "moved_objects": {k: round(v["moved"], 2) for k, v in placed.items() if v.get("moved")},
    "regrown_objects": {k: v["cand"] for k, v in placed.items() if v.get("cand")},
    "refit_vehicles": {k: v["refit"] for k, v in placed.items() if v.get("refit")},
    "shrunk_objects": {k: round(0.85 ** v["shrunk"], 2) for k, v in placed.items() if v.get("shrunk")},
    "dropped_objects": dropped,
    "kept_overlapping": {k: v["stuck"] for k, v in placed.items() if v.get("stuck")},
    "transient_vehicles": sorted(transient),
    "duplicates_dropped": duplicates,
    "facades_that_were_a_vehicle": skipped,
    "opened_facades": {k: [[round(x, 2) for x in span] for span in v] for k, v in sorted(open_facades.items())},
}
(model_dir / "penetration_report.json").write_text(json.dumps(report, indent=1))
(model_dir / "facades_open.json").write_text(json.dumps({k: [[round(x, 2) for x in span] for span in v] for k, v in sorted(open_facades.items())}, indent=1))
print(f"final: {len(final)} overlaps, {len(over)} deeper than {args.max_depth} m, deepest {report['deepest_m']:.3f} m; {len(open_facades)} facades opened, {len(report['regrown_objects'])} regrown, {len(dropped)} dropped")

# ---------------------------------------------------------------- settle on the drawn ground
# every standing thing's z from the walkable surface the scene draws (the laid kit, its leftovers, the dock: their
# upward faces, ground_surface.py), not from ground.npz's 0.25 m grid: a car stood on the grid's height and the laid
# slab or leftover under it was up to 0.3 m higher, poking up through its wheels and bumper. The base's own points
# (its lowest 15 cm: wheels, a bin's bottom, a pole's foot) are each put on the highest face under them within 1 m,
# and the thing rises to the highest of them, so no ground face rises into it
from ground_surface import GroundSurface, road_accept, sidewalk_accept, vehicle_contact  # noqa: E402

ground_layers = [model_dir / "layout" / "layout.usda", model_dir / "dock" / "dock.usda"]
# the street layer, when one is live, is the visible ground (the layout's own is off under it)
SURFACE = GroundSurface.from_layers(ground_layers) if any(p.exists() for p in ground_layers) else None
UNSETTLED = ("window", "door", "garage_door", "ceiling", "manhole", "stairs")
VEHICLES = ("car",)
ROAD, SIDE = road_accept(model_dir / "layout" / "pieces.json"), sidewalk_accept(model_dir / "layout" / "pieces.json")
settled = {}


def world_points(e):
    verts = np.concatenate([np.asarray(m.vertices) for m, _, c in e["parts"] if c != "hull_only"])
    if e.get("tilt") is not None:
        verts = verts @ tilt_matrix(*e["tilt"]).T
    c_, s_ = np.cos(e["yaw"]), np.sin(e["yaw"])
    R = np.array([[c_, -s_, 0], [s_, c_, 0], [0, 0, 1.0]])
    return verts @ R.T + (e["x"], e["y"], e["z"])


def tilt_matrix(pitch, roll):
    """Local rotation: nose up by pitch (about local y), left side up by roll (about local x)."""
    cp, sp, cr, sr = np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
    Ry = np.array([[cp, 0, -sp], [0, 1, 0], [sp, 0, cp]])
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return Rx @ Ry


if SURFACE is not None and len(SURFACE):
    # vehicles: on the road alone, never a curb or the sidewalk: a parked car whose footprint reaches over the
    # sidewalk moves out into the road (the lidar puts it there), then sits on its four wheels: each tyre over the
    # road under it, pitch and roll from the four, the tyres 1 cm into the surface (vf01/vf13's white Tesla took the
    # sidewalk's height and floated over the road)
    for oid, e in placed.items():
        if e["dec"]["build"] not in VEHICLES:
            continue
        ground = ROAD
        for _ in range(3):
            vc = vehicle_contact(SURFACE, world_points(e), ground, SIDE)
            if vc["overlap_m"] <= 0.02:
                break
            if vc["overlap_m"] > vc["half"][1]:
                # mostly over what the layout calls sidewalk: a lot, a driveway, an apron the car really stands on (the
                # lidar has it there), not a car straddling a curb: it stays, on whatever ground is under its wheels
                ground = lambda path: True
                e["info"]["on_non_road_ground"] = True
                vc = vehicle_contact(SURFACE, world_points(e), ground, SIDE)
                break
            e["x"], e["y"] = e["x"] + vc["push"][0], e["y"] + vc["push"][1]
            e["info"]["moved_off_sidewalk_m"] = round(e["info"].get("moved_off_sidewalk_m", 0) + float(np.hypot(*vc["push"])), 2)
        if "plane" in vc:
            # the plane's axes are the footprint's (along, across); the car's own local x is its length
            along = np.array(vc["axes"][0])
            fwd = np.array([np.cos(e["yaw"]), np.sin(e["yaw"])])
            sign = 1.0 if along @ fwd >= 0 else -1.0
            pitch = float(np.clip(np.arctan(sign * vc["plane"][1]), -0.1, 0.1))
            left = np.array([-fwd[1], fwd[0]])
            roll = float(np.clip(np.arctan((1.0 if np.array(vc["axes"][1]) @ left >= 0 else -1.0) * vc["plane"][2]), -0.1, 0.1))
            e["tilt"] = (pitch, roll)
            vc = vehicle_contact(SURFACE, world_points(e), ground, SIDE)
            gaps = [w["gap"] for w in vc["wheels"] if w["gap"] is not None]
            if gaps:
                dz = -float(np.median(gaps)) - 0.01
                e["z"] += dz
                settled[oid] = round(dz, 3)
                e["info"]["ground_settled_m"] = settled[oid]
                e["info"]["tilt_deg"] = [round(float(np.degrees(t)), 2) for t in e["tilt"]]
    for oid, e in placed.items():
        if e["dec"]["build"] in UNSETTLED or e["dec"]["build"] in VEHICLES:
            continue
        verts = np.concatenate([np.asarray(m.vertices) for m, _, c in e["parts"] if c != "hull_only"])
        base = verts[:, 2].min()
        if base > 0.1:
            continue  # hung off a wall or raised by design (z0)
        foot = verts[verts[:, 2] < base + 0.15][:, :2]
        foot = foot[:: max(1, len(foot) // 200)]
        c_, s_ = np.cos(e["yaw"]), np.sin(e["yaw"])
        xy_w = foot @ np.array([[c_, s_], [-s_, c_]]) + (e["x"], e["y"])
        tops = SURFACE.top(xy_w, below=e["z"] + base + 1.0)
        if np.isnan(tops).all():
            continue
        z_new = float(np.nanmax(tops)) - base
        settled[oid] = round(z_new - e["z"], 3)
        e["info"]["ground_settled_m"] = settled[oid]
        e["z"] = z_new
    moved_ = [v for v in settled.values() if abs(v) > 0.02]
    print(f"settled {len(settled)} objects on the drawn ground ({len(moved_)} moved over 2 cm, "
          f"most {max(moved_, key=abs) if moved_ else 0:+.2f} m)")

# a pole the overlap pass moved off where it was measured (a nudge, a settle onto the drawn ground) is measured again
# where it stands and rebuilt to that top (obj9205 nudged 0.54 m stood 0.6 m under its lidar top: pole_top_check.py)
for oid, e in placed.items():
    lib_ = (e["info"].get("library") or {}).get("library")
    if e["dec"]["build"] != "pole" or (lib_ and json.loads((lib.ASSETS / lib_ / "meta.json").read_text()).get("mounted")):
        continue  # a signal head hung on another pole: its pole's top is not its own
    top = pole_top(points, points_tree, (e["x"], e["y"]), e["z"], reach_of(e["dec"]))
    model_top = max(float(np.asarray(m.vertices)[:, 2].max()) for m, _, c in e["parts"] if c != "hull_only")
    if top > model_top + 0.05:
        e["parts"] = build({**e["dec"], "height": top}, e["o"])[0]
        e["info"]["measured_top"] = round(top, 3)
        e["info"]["remeasured_where_placed"] = True

# ---------------------------------------------------------------- write
index = []
for oid, e in placed.items():
    dec = e["dec"]
    parts_ = e["parts"]
    if e.get("tilt") is not None:
        Tt = np.eye(4)
        Tt[:3, :3] = tilt_matrix(*e["tilt"])
        parts_ = [(m.copy().apply_transform(Tt), rgb_, c_) for m, rgb_, c_ in parts_]
    world = om.place(parts_, e["x"], e["y"], e["z"], e["yaw"])
    doc = f"{oid}: {dec['build']}{' ' + dec.get('kind', dec.get('variant', '')) if dec.get('kind') or dec.get('variant') else ''} - {dec.get('note', '')}".replace('"', "'")
    meta = om.write_object(world, oid, out, doc, {"build": dec["build"], "pose": [e["x"], e["y"], e["z"], e["yaw"]], "decision": dec, "info": {k: v for k, v in e["info"].items() if k != "candidates"}, "moved_m": e.get("moved", 0.0), "growth_choice": e.get("cand", 0)})
    index.append(meta)
(out / "index.json").write_text(json.dumps(index, indent=1))
# files of objects this build did not place (dropped, merged as a duplicate, skipped since) go: left behind, an old
# pillar was assembled into the scene over the bins it had been merged away from
written = {m["id"] for m in index}
for f in out.glob("obj*.*"):
    if f.stem not in written and f.suffix in (".usda", ".glb", ".json"):
        f.unlink()
print(f"wrote {len(index)} objects to {out}")
