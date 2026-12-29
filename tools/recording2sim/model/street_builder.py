"""The ground of a live recording2sim scene at every detail level, built the way road builder games build streets: a
street network (nodes at intersections and ends, segments along each street), a cross-section profile per segment side
taken from our data, the profile extruded along the segment as long strips (road from the axis out to the gutter,
gutter, curb, sidewalk from the curb's back to the wall) with st running along them, and generated junctions (the
intersection's road patch, corner fillets carrying the gutter, curb and sidewalk round the corner at the measured
radius, curb ramps where the curb data says ramp). Everything between two curbs is one asphalt ribbon. What is not
street is filler ground (its own class, under ground/street/<level>/visual/filler_*: plazas, lots, aprons, garages
and parking levels, the block's interior, the far side past the street; only the curb-to-frontage strips are
sidewalk), one pad per material (lot_pads: the photo decisions,
then the layout's leftovers as it classed them by height, its curb scraps and brightness-guessed concrete joined to
the side whose height they have), none under another, and no hole through the ground (fill_holes; under buildings too).
Nothing lies under the ground: the layout's own ground (its kit slabs, its leftovers, the asphalt bed under them)
is turned off at every level. One owner layer (scene_ws.py `street`):

    PY street_builder.py SIM_LIVE OUT.usda [--layout DIR] [--report DIR] [--levels low medium high]
    (scene_ws.py reruns it after every layout or traffic publish; publish by hand: scene_ws.py SIM_LIVE put street OUT.usda)

Inputs (all read from the live scene, nothing hand-placed):
  - the traffic layer's vehicle lanes (live/layers/traffic.usda): which streets there are, each street's axis (the
    middle of its lane bundle), lanes per side and their widths, parking spots (the parking band);
  - the layout's measured curbs (model/layout/curbs_measured.json: the curb's street face every ~1 m with its class,
    rolled / vertical / high / flush / ramp, and height): the curb offset from the axis per side, fitted as a
    piecewise-linear function of the distance along the street with knots only where the data bends (0.1 m), and the
    curb class and height as runs along it;
  - the layout's wall lines (walls.json): the sidewalk runs from the back of the curb to the wall (else to where the
    layout's sidewalk ends), as piecewise-constant runs that step where the building line steps;
  - the lidar's ground points (ground.npz's ground flags over map_points.npz): every height (see Heights);
  - the layout's ground regions (pieces.json: its leftovers and kit pieces per look) and model/ground_materials.json:
    what the lots are made of; the OpenStreetMap buildings (GEO = SIM_LIVE/../geo): where floor is indoors;
  - the placed trees (model/objects/index.json): a tree well on the sidewalk under each.
OpenStreetMap's streets are not read: the traffic layer already carries them as a guide where our data is silent.

Heights: the lidar's ground points (LidarField: a 0.1 m raster blurred 15 cm over flat ground, so a curb's face is
never smeared into the road or the sidewalk; the curb is its own geometry at its measured height), the layout's drawn
surface only where the lidar saw no flat ground.

Detail levels: the layer is a `lod` variant set on /dimpi5_loop/ground/street with one scope per level, the others
deactivated: `low` flat colours, rows within 1.5 cm every few metres, transverse joint lines every 1.5 m as one thin
mesh; `medium` and `high` the kit's surface-set textures (the slab texture carries the joints), rows and cross-points
1 m / 0.5 m apart at most, kept where interpolation would miss the lidar by its measured noise (p90 / twice the
median), so the bumps are the lidar's. The road sits under the lidar by the level's tolerance (none at high), so the
paint, laid on the high surface, shows at every level.

Colliders: each strip between two rows, each junction triangle and each filler triangle is a convex prism (its top face and
the same face 0.3 m down), so physics walks the drawn surface and meets the curbs at their measured heights.

Out: OUT.usda, and with --report DIR: DIR/network.json (nodes, segments, per-side profile runs, corners with their
radius and its source, triangle and collider counts) and DIR/network.png (top-down plan).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ground_surface import GroundSurface  # noqa: E402
from lidar_field import LidarField  # noqa: E402

ROOT = "dimpi5_loop"
GUTTER_W = 0.30  # concrete gutter pan in front of the curb (SF standard plan); not measured
CURB_TOP_W = 0.15  # the curb's top, street face to the back (the layout kit's kit_curb)
ROLLED_RUN = 0.10  # a rolled curb's face slopes over 10 cm (the layout kit's kit_curb_rolled)
RAMP_RUN = 1.2  # a curb ramp reaches 1.2 m into the sidewalk (ADA: 1:12 for a 10 cm curb)
JOINT_EVERY, JOINT_W = 1.5, 0.03  # the sidewalk's scored joints (the layout kit's 1.5 m slab)
WELL = 1.0  # a tree well, square
ROW_MAX, TOL_Z, TOL_XY = 6.0, 0.015, 0.05  # rows every few metres: kept where interpolation would miss by more
CORNER_ZONE = 15.0  # curb points this close (along the street) to an intersection belong to its corner
ARC_STEP_DEG = 15.0
COLLIDER_DEPTH = 0.3
ROAD_DROP = 0.015  # the road sits this far under the layout's road face, so the markings (9 mm over that face) stay on top
ROAD_KEYS = ("axis", "lane_edge", "gut_out", "foot", "open")
R_DEFAULT = 4.5  # a downtown SF corner's curb radius when the lidar saw none of its arc (typical 3-6 m)
R_RANGE = (1.0, 12.0)
CLASS_ORDER = ["flush", "ramp", "rolled", "vertical", "high"]
WALL_DEPTH = 0.3  # a wall bay's thickness (layout_kit): the floor reaches under it, not past it into the building
SEAM_TUCK = 0.1  # a pad reaches this far under the street's edge, so their seam never opens (a sliver lit through)
SEAM_DROP = 0.03  # ... sunk this far under the street there (more than the street's rise over SEAM_TUCK)


class Level:
    """One detail level of the street ground; every level's heights are the lidar's (LidarField, the layout's drawn
    surface where it saw no flat ground). low: flat colours, rows every few metres within 1.5 cm, scored-joint
    meshes. medium/high: the kit's textures (joints in the slab texture), rows and cross-points `step` apart at most,
    kept where interpolation would miss the lidar by more than `tol_z` (medium: the lidar's p90 cell noise, high:
    twice its median noise, both measured)."""

    def __init__(self, name):
        self.name = name
        self.lidar = True
        self.textured = name != "low"
        self.joints = name == "low"
        self.step = {"low": None, "medium": 1.0, "high": 0.5}[name]  # high: the blur's footprint (3 sigma)
        self.row_max = ROW_MAX if name == "low" else self.step * 2
        self.tol_z = TOL_Z  # set from the lidar's noise for medium/high (set_noise)
        self.road_drop = ROAD_DROP
        self.lot_cell = 2.0 if name == "low" else 2.0 * self.step  # low: a 6 m cell interpolated one height across doorsills and stair feet

    def set_noise(self, noise, tol_high):
        """Row tolerances from the lidar's measured noise; the road's drop under the lidar: none at high (the paint
        and the objects lie on the high surface), elsewhere this level's tolerance plus high's, so the high
        surface's paint (9 mm over it) still shows over a coarser road that may sit its tolerance over the lidar."""
        if self.name == "high":
            self.tol_z, self.road_drop = 2 * noise[0], 0.0
        elif self.name == "medium":
            self.tol_z = noise[1]
            self.road_drop = self.tol_z + tol_high
        else:
            self.road_drop = self.tol_z + tol_high


# ---------------------------------------------------------------------------------------------------- small geometry
def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def left(v):
    v = np.asarray(v, float)
    return np.stack([-v[..., 1], v[..., 0]], -1)


def line_x(p, u, q, v):
    """Intersection of p + a u and q + b v: (point, a, b), or None when parallel."""
    den = u[0] * v[1] - u[1] * v[0]
    if abs(den) < 1e-9:
        return None
    w = q - p
    a = (w[0] * v[1] - w[1] * v[0]) / den
    b = (w[0] * u[1] - w[1] * u[0]) / den
    return p + a * u, a, b


class Polyline:
    """A 2D polyline with arclength: point, tangent and nearest-point projection."""

    def __init__(self, xy):
        self.xy = np.asarray(xy, float)
        seg = np.diff(self.xy, axis=0)
        self.seg_len = np.linalg.norm(seg, axis=1)
        self.s = np.r_[0, np.cumsum(self.seg_len)]
        self.length = float(self.s[-1])

    def at(self, s):
        s = np.clip(np.asarray(s, float), 0, self.length)
        return np.c_[np.interp(s, self.s, self.xy[:, 0]), np.interp(s, self.s, self.xy[:, 1])]

    def tangent(self, s, span=2.0):
        s = np.asarray(s, float)
        return unit(self.at(s + span) - self.at(s - span))

    def project(self, pts):
        """Per point: (s, signed offset to the left, distance)."""
        pts = np.atleast_2d(pts)
        a, d = self.xy[:-1], np.diff(self.xy, axis=0)
        l2 = np.maximum((d * d).sum(1), 1e-12)
        t = np.clip(((pts[:, None, :] - a[None]) * d[None]).sum(2) / l2[None], 0, 1)
        q = a[None] + t[..., None] * d[None]
        dist = np.linalg.norm(pts[:, None, :] - q, axis=2)
        k = dist.argmin(1)
        i = np.arange(len(pts))
        s = self.s[k] + t[i, k] * self.seg_len[k]
        nrm = left(unit(d[k]))
        off = ((pts - q[i, k]) * nrm).sum(1)
        return s, off, dist[i, k]


def douglas_peucker(x, y, tol):
    """Indices of the points kept by Douglas-Peucker on y(x)."""
    keep = {0, len(x) - 1}
    stack = [(0, len(x) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        xi, yi = x[a + 1: b], y[a + 1: b]
        line = y[a] + (y[b] - y[a]) * (xi - x[a]) / max(x[b] - x[a], 1e-9)
        k = int(np.argmax(np.abs(yi - line)))
        if abs(yi[k] - line[k]) > tol:
            keep.add(a + 1 + k)
            stack += [(a, a + 1 + k), (a + 1 + k, b)]
    return sorted(keep)


def running_median(x, y, win):
    out = np.empty(len(y))
    for i in range(len(y)):
        out[i] = np.median(y[np.abs(x - x[i]) <= win / 2])
    return out


# ---------------------------------------------------------------------------------------------------- inputs
def live_ref(live: Path, layer: str) -> Path | None:
    p = live / "layers" / f"{layer}.usda"
    m = re.search(r"@\.\./([^@]+)@", p.read_text()) if p.exists() else None
    return (live / m.group(1)) if m else None


def srgb_to_linear(rgb):
    c = np.asarray(rgb, float) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def read_traffic(live: Path):
    """Vehicle lanes (not the junction connectors) grouped by street name, and the parking spots."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(live / "layers" / "traffic.usda"))
    streets, spots = {}, []
    for prim in stage.TraverseAll():
        cl = prim.GetAttribute("dimos:traffic:centerline")
        if cl and cl.Get() and prim.GetAttribute("dimos:traffic:agents").Get() == "vehicle" and not prim.GetName().startswith("conn"):
            m = re.match(r"osm_(.+?)_w\d+_", prim.GetName())
            name = m.group(1) if m else prim.GetName()
            c = np.array(cl.Get(), float)
            wa = prim.GetAttribute("dimos:traffic:width")
            w = float(np.median(wa.Get())) if wa and wa.Get() else 3.3
            if len(c) >= 2:
                streets.setdefault(name, []).append({"name": prim.GetName(), "xyz": c, "width": w})
        sz = prim.GetAttribute("dimos:traffic:size")
        if sz and sz.Get() is not None and "/parking/" in str(prim.GetPath()):
            M = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), float)
            spots.append({"xy": M[3, :2], "size": tuple(sz.Get()), "style": prim.GetAttribute("dimos:traffic:style").Get()})
    return streets, spots


def street_axis(lanes, bin_m=4.0):
    """The middle of a street's lane bundle as a polyline, and each lane's offset from it (+ = left of the axis).
    Bins where only one direction's lanes run are centred by that lane's own offset, so the axis does not jump a
    half lane where the other direction ends."""
    pts = np.concatenate([l["xyz"][:, :2] for l in lanes])
    c0 = pts.mean(0)
    u = unit(np.linalg.svd(pts - c0, full_matrices=False)[2][0])
    v = left(u)
    dens = []
    for l in lanes:
        xy = l["xyz"][:, :2]
        seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        s = np.r_[0, np.cumsum(seg)]
        ss = np.arange(0, s[-1] + 1e-9, 0.5)
        d = np.c_[np.interp(ss, s, xy[:, 0]), np.interp(ss, s, xy[:, 1])] - c0
        dens.append(np.c_[d @ u, d @ v])
    lo = min(d[:, 0].min() for d in dens)
    hi = max(d[:, 0].max() for d in dens)
    edges = np.arange(lo, hi + bin_m, bin_m)
    nb = len(edges) - 1
    per = np.full((len(lanes), nb), np.nan)
    for k, d in enumerate(dens):
        b = np.clip(((d[:, 0] - lo) // bin_m).astype(int), 0, nb - 1)
        for j in np.unique(b):
            per[k, j] = np.median(d[b == j, 1])
    both = (np.isfinite(per).sum(0) >= 2)
    mid = np.where(both, (np.nanmax(per, 0) + np.nanmin(per, 0)) / 2, np.nan) if both.any() else np.nanmean(per, 0)
    lane_off = np.array([np.nanmedian(per[k] - mid) if np.isfinite(per[k] - mid).any() else 0.0 for k in range(len(lanes))])
    centre = np.nanmedian(per - lane_off[:, None], 0)
    ok = np.isfinite(centre)
    xs = ((edges[:-1] + edges[1:]) / 2)[ok]
    ys = centre[ok]
    if len(ys) >= 3:
        ys = np.convolve(np.r_[ys[0], ys, ys[-1]], np.ones(3) / 3, "valid")
    xs[0], xs[-1] = lo, hi
    keep = douglas_peucker(xs, ys, 0.2)
    axis = c0 + np.outer(xs[keep], u) + np.outer(ys[keep], v)
    return Polyline(axis), lane_off


# ---------------------------------------------------------------------------------------------------- the network
def build_network(streets, coverage):
    """Streets (axis, lanes), nodes (pairwise axis crossings) and segments (axis pieces between nodes and ends),
    the axes clipped to the layout's ground."""
    from shapely.geometry import LineString

    S = {}
    for name, lanes in streets.items():
        axis, lane_off = street_axis(lanes)
        # the lanes stop short of a junction (its connectors carry the traffic across): run the axis on to the
        # layout ground's edge, so the cross street's axis is met
        xy = axis.xy
        xy = np.r_[[xy[0] - 30 * unit(xy[1] - xy[0])], xy, [xy[-1] + 30 * unit(xy[-1] - xy[-2])]]
        axis = Polyline(xy)
        clipped = LineString(axis.xy).intersection(coverage.buffer(2.0))
        if clipped.is_empty:
            continue
        geoms = [clipped] if clipped.geom_type == "LineString" else list(clipped.geoms)
        g = max(geoms, key=lambda g: g.length)
        if g.length < 10:
            continue
        a = Polyline(np.array(g.coords))
        s0, _, _ = axis.project(a.xy[[0]])
        if s0[0] > axis.length / 2:  # keep the lanes' direction
            a = Polyline(a.xy[::-1])
        z = np.median(np.concatenate([l["xyz"][:, 2] for l in lanes]))
        S[name] = {"name": name, "axis": a, "lanes": [{"name": l["name"], "offset": float(o), "width": l["width"]} for l, o in zip(lanes, lane_off)], "z": float(z)}
    nodes = []
    names = sorted(S)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            x = LineString(S[a]["axis"].xy).intersection(LineString(S[b]["axis"].xy))
            for p in ([x] if x.geom_type == "Point" else list(getattr(x, "geoms", []))):
                if p.geom_type != "Point":
                    continue
                xy = np.array(p.coords[0])
                nodes.append({"id": f"n{len(nodes)}", "xy": xy, "streets": {a: float(S[a]["axis"].project(xy)[0][0]), b: float(S[b]["axis"].project(xy)[0][0])}})
    segs = []
    for name, st in S.items():
        cuts = sorted((n["streets"][name], n["id"]) for n in nodes if name in n["streets"])
        bounds = [(0.0, None)] + cuts + [(st["axis"].length, None)]
        for (sa, na), (sb, nb) in zip(bounds[:-1], bounds[1:]):
            if sb - sa < 3.0:
                continue
            segs.append({"id": f"{name}_{len(segs)}", "street": name, "s0": sa, "s1": sb, "n0": na, "n1": nb})
    return S, nodes, segs


# ---------------------------------------------------------------------------------------------------- per-side profile
def fit_offset(s, d):
    """Curb offset d(s): outliers off a 6 m running median by 0.5 m dropped, a 3 m running median, then
    Douglas-Peucker at 0.1 m: knots only where the curb really bends away from the axis."""
    o = np.argsort(s)
    s, d = s[o], d[o]
    band = 0.5
    rm = running_median(s, d, 6.0)
    ok = np.abs(d - rm) < band
    s, d = s[ok], d[ok]
    if len(s) < 4:
        return None
    # a recess (a lot's inner curb) steps back past the band from its neighbour: held at the line until it returns; a drift is kept
    raw, line, recess = d.copy(), d[0], False
    for i in range(1, len(d)):
        recess = raw[i] - line > band and (recess or raw[i] - raw[i - 1] > band)
        if recess:
            d[i] = line
        else:
            line = raw[i]
    sm = running_median(s, d, 3.0)
    keep = douglas_peucker(s, sm, 0.1)
    return np.c_[s[keep], sm[keep]]


def parked_car_footprints(live: Path, objects):
    """Each recorded car's body outline in plan (its mesh points from the live object's USD, every few)."""
    from pxr import Usd, UsdGeom

    out = []
    for o in objects:
        if o.get("build") != "car":
            continue
        f = live / "objects" / f"{o['id']}.usda"
        if not f.exists():
            continue
        st = Usd.Stage.Open(str(f))
        xf = UsdGeom.XformCache()
        pts = []
        for p in st.Traverse():
            v = UsdGeom.Mesh(p).GetPointsAttr().Get() if p.IsA(UsdGeom.Mesh) else None
            if v:
                m = np.array(xf.GetLocalToWorldTransform(p))
                pts.append((np.c_[np.array(v), np.ones(len(v))] @ m)[:, :2])
        if pts:
            P = np.concatenate(pts)
            out.append(P[:: max(1, len(P) // 400)])
    return out


def eval_knots(knots, s):
    """Piecewise-linear through the knots; past the ends the end piece's slope when it is 8 m or longer, else flat."""
    s = np.asarray(s, float)
    out = np.interp(s, knots[:, 0], knots[:, 1])
    for end, (a, b) in (("lo", (0, 1)), ("hi", (-2, -1))):
        if len(knots) < 2:
            continue
        ka, kb = knots[a], knots[b]
        slope = (kb[1] - ka[1]) / max(kb[0] - ka[0], 1e-9) if abs(kb[0] - ka[0]) >= 8 else 0.0
        if end == "lo":
            m = s < knots[0, 0]
            out[m] = knots[0, 1] + slope * (s[m] - knots[0, 0])
        else:
            m = s > knots[-1, 0]
            out[m] = knots[-1, 1] + slope * (s[m] - knots[-1, 0])
    return out


def runs_of(s, labels, values, min_len=2.0, keep=("ramp",)):
    """Runs of equal label along s; a run shorter than min_len (not a kept label) takes its neighbours' label when
    both sides agree, else the longer neighbour's; each run's value is the median of its values."""
    runs = []
    for i in range(len(s)):
        if runs and runs[-1]["label"] == labels[i]:
            runs[-1]["idx"].append(i)
        else:
            runs.append({"label": labels[i], "idx": [i]})
    changed = True
    while changed and len(runs) > 1:
        changed = False
        for k, r in enumerate(runs):
            length = s[r["idx"][-1]] - s[r["idx"][0]] + 1.0
            if length >= min_len or r["label"] in keep:
                continue
            nb = [runs[j] for j in (k - 1, k + 1) if 0 <= j < len(runs)]
            to = max(nb, key=lambda q: len(q["idx"]))
            if len(nb) == 2 and nb[0]["label"] == nb[1]["label"]:
                to = nb[0]
            r["label"] = to["label"]
            changed = True
        merged = []
        for r in runs:
            if merged and merged[-1]["label"] == r["label"]:
                merged[-1]["idx"] += r["idx"]
            else:
                merged.append(r)
        runs = merged
    out = []
    for r in runs:
        v = values[r["idx"]]
        v = v[np.isfinite(v)]
        out.append({"label": r["label"], "s0": float(s[r["idx"][0]]), "s1": float(s[r["idx"][-1]]),
                    "value": float(np.median(v)) if len(v) else float("nan")})
    return out


def cap_runs(runs, s, cap, tol=0.3):
    """Width runs cut down to cap(s) wherever the cap is narrower by more than step_runs' tolerance, merged back into
    runs of one value."""
    val = np.array([next((r["value"] for r in runs if r["s0"] - 1e-6 <= x <= r["s1"] + 1e-6), runs[-1]["value"]) for x in s])
    v = np.where(cap < val - tol, cap, val)
    out = []
    for x, y in zip(s, v):
        if out and abs(out[-1]["value"] - y) < 1e-6:
            out[-1]["s1"] = float(x)
        else:
            out.append({"s0": float(x), "s1": float(x), "value": float(y)})
    return out


def step_runs(s, w, tol=0.3, sustain=3, min_len=3.0):
    """Piecewise-constant runs of w(s): a new run starts where the value moves off the current run's median by tol for
    `sustain` stations in a row (a single odd station is noise), runs shorter than min_len join their neighbour."""
    runs, cur = [], [0]
    i = 1
    while i < len(s):
        med = np.median(w[cur])
        if abs(w[i] - med) <= tol:
            cur.append(i)
            i += 1
            continue
        j = i
        while j < len(s) and j - i < sustain and abs(w[j] - med) > tol:
            j += 1
        if j - i >= sustain or j == len(s):
            runs.append(cur)
            cur = [i]
            i += 1
        else:
            i += 1  # noise: skip it
    runs.append(cur)
    out = [{"s0": float(s[r[0]]), "s1": float(s[r[-1]]), "value": float(np.median(w[r]))} for r in runs]
    k = 0
    while len(out) > 1 and k < len(out):
        if out[k]["s1"] - out[k]["s0"] < min_len:
            j = k - 1 if k > 0 else k + 1
            lo, hi = min(k, j), max(k, j)
            keepv = out[j]["value"]
            out[lo:hi + 1] = [{"s0": out[lo]["s0"], "s1": out[hi]["s1"], "value": keepv}]
            k = 0
            continue
        k += 1
    return out


def ray_width(origin, inward, walls, side_region, cap=12.0):
    """How far the sidewalk reaches from the back of the curb: to the first wall line crossed within `cap`, else to
    where the layout's sidewalk region ends."""
    best = None
    for w in walls:
        f0, f1 = np.array(w["f0"]), np.array(w["f1"])
        r = line_x(origin, inward, f0, f1 - f0)
        if r is None:
            continue
        _, a, b = r
        if 0.2 < a < cap and -0.02 <= b <= 1.02 and (best is None or a < best):
            best = a
    if best is not None:
        return best, "wall"
    from shapely.geometry import Point

    a, inside_once = 0.25, False
    while a < cap:
        inside = side_region.contains(Point(*(origin + a * inward)))
        if inside:
            inside_once = True
        elif inside_once or a > 1.0:
            return max(a - 0.25, 0.5), "sidewalk_edge"
        a += 0.25
    return cap, "cap"


# ---------------------------------------------------------------------------------------------------- main build
class Builder:
    def __init__(self, root: Path, layout: Path | None = None):
        from shapely.geometry import Polygon
        from shapely.ops import unary_union

        self.root, self.live = root, root / "live"
        live = self.live
        lay = (layout / "layout.usda") if layout else live_ref(live, "layout")
        self.layout_dir = lay.parent if lay else root / "model" / "layout"
        lay = lay or self.layout_dir / "layout.usda"
        pieces = json.loads((self.layout_dir / "pieces.json").read_text())
        self.pieces = pieces
        self.walls = json.loads((self.layout_dir / "walls.json").read_text())["walls"]
        self.curbs = json.loads((self.layout_dir / "curbs_measured.json").read_text())["stretches"]
        sys.path.insert(0, str(HERE))
        import layout_kit

        # the layout's ground, per look, as 2D regions: its leftovers and its kit pieces' footprints
        kind_look = {"sidewalk_slab": "slab", "road_slab": "asphalt", "road_slab_concrete": "concrete", "curb": "curb", "curb_rolled": "curb"}
        polys = {}
        for sl in pieces["slabs"]:
            # the bed under the laid pieces ("under") is not ground of its own: it was what showed through their gaps
            if len(sl["outline"]) >= 3 and sl.get("top") != "under":
                polys.setdefault(sl["look"], []).append(Polygon(sl["outline"]).buffer(0))
        tints, kit_sides = {}, []
        for p in pieces["pieces"]:
            look = kind_look.get(p["kind"])
            if p["part"] != "ground" or look is None:
                continue
            lo, hi = (np.array(v) for v in layout_kit.PIECES[p["kind"]]["collider"])
            rot, sc, a = np.array(p["rot"]), np.array(p["scale"]), np.array(p["anchor"])
            corners = [a + rot @ (sc * np.array([x, y, 0])) for x in (lo[0], hi[0]) for y in (lo[1], hi[1])]
            c2 = np.array(corners)[[0, 1, 3, 2], :2]
            polys.setdefault(look, []).append(Polygon(c2).buffer(0))
            tints.setdefault(look, []).append(p["tint"])
            kit_sides.append(float(min(np.abs((hi - lo)[:2] * sc[:2]))))
        self.regions = {k: unary_union(v).buffer(0.02).buffer(-0.02) for k, v in polys.items()}
        # the layout's kit piece (its narrower side): a strip of the layout's ground thinner than one is the stair-step
        # its square pieces leave along a street they do not run square to
        self.kit_cell = float(np.median(kit_sides)) if kit_sides else 0.0
        self.coverage = unary_union(list(self.regions.values()))
        self.side_region = unary_union([self.regions[k] for k in ("slab", "curb", "concrete") if k in self.regions])
        # flat colours: the layout's own tints (kit pieces' median, else its leftover meshes')
        fill_tint = self.fill_tints()
        self.tint = {}
        for look in ("asphalt", "slab", "curb", "concrete"):
            if look in tints:
                self.tint[look] = srgb_to_linear(np.median(np.array(tints[look]), 0))
            elif look in fill_tint:
                self.tint[look] = fill_tint[look]
        self.tint.setdefault("concrete", self.tint.get("curb"))
        self.tint["gutter"] = self.tint["curb"] * 1.05
        self.tint["joint"] = self.tint["slab"] * 0.62
        self.tint["well"] = srgb_to_linear((72, 60, 47))
        cov = [p["tint"] for p in pieces["pieces"] if p["kind"] == "cover"]
        self.tint["cover"] = srgb_to_linear(np.median(np.array(cov), 0)) if cov else self.tint["asphalt"] * 0.7
        print(f"layout ground: {self.coverage.area:.0f} m2 in {', '.join(f'{k} {v.area:.0f}' for k, v in self.regions.items())}")
        self.surface = GroundSurface.from_layers([lay])
        print(f"ground surface: {len(self.surface)} upward faces from {lay}")
        self.streets_raw, self.spots = read_traffic(live)
        idx = root / "model" / "objects" / "index.json"
        self.trees = [np.array(o["pose"][:2]) for o in (json.loads(idx.read_text()) if idx.exists() else []) if o.get("build") == "tree"]
        self.cars = parked_car_footprints(live, json.loads(idx.read_text()) if idx.exists() else [])
        self.S, self.nodes, self.segs = build_network(self.streets_raw, self.coverage)
        print(f"network: {len(self.S)} streets, {len(self.nodes)} nodes, {len(self.segs)} segments")
        self.level, self.field = Level("low"), LidarField(root)
        # inside the OpenStreetMap buildings (their outlines snapped to the lidar's facades, gps_fit.json) and past
        # a wall's thickness, there is floor only where the lidar measured it (a garage or parking under a building)
        self.indoor = Polygon()
        geo = root.parent / "geo"
        if (geo / "osm_buildings.json").exists():
            sys.path.insert(0, str(Path(sys.modules[GroundSurface.__module__].__file__).resolve().parents[1] / "sky"))
            from far_buildings import footprints_in_map

            fps = [Polygon(xy).buffer(0).buffer(-WALL_DEPTH) for _, xy in footprints_in_map(geo) if len(xy) >= 3]
            self.indoor = unary_union([f for f in fps if not f.is_empty])
        gm = root / "model" / "ground_materials.json"
        self.materials = json.loads(gm.read_text())["regions"] if gm.exists() else []
        # per-location fixes measured by hand (model/street_overrides.json): "curbs", each a street's measured curb line
        ov = root / "model" / "street_overrides.json"
        self.overrides = json.loads(ov.read_text()) if ov.exists() else {}
        self.out = {"meshes": {}, "colliders": []}
        self.report = {"streets": {}, "nodes": [], "segments": [], "corners": []}

    def indoors(self, piece):
        """A lot cell inside a building where the lidar saw no floor (under half its sample points)."""
        if self.indoor.is_empty or not self.indoor.intersects(piece) or self.indoor.intersection(piece).area < 0.5 * piece.area:
            return False
        x0, y0, x1, y1 = piece.bounds
        gx, gy = np.meshgrid(np.linspace(x0, x1, 5), np.linspace(y0, y1, 5))
        return float(np.isfinite(self.field.top(np.c_[gx.ravel(), gy.ravel()])).mean()) < 0.5

    def fill_tints(self):
        text = (self.layout_dir / "layout.usda").read_text()
        out = {}
        for m in re.finditer(r'def Mesh "(\w+)"[^}]*?color3f primvars:tint = \(([^)]*)\)', text, re.S):
            out[m.group(1)] = np.array([float(x) for x in m.group(2).split(",")])
        return out

    # ------------------------------------------------------------------ heights
    def z_layout(self, xy, along=None):
        """The layout's drawn surface's height at each point: the median of three samples 0.5 m apart along the
        street (a slab joint or a paint block is not the surface); nan where nothing is drawn."""
        xy = np.atleast_2d(xy)
        if along is None:
            return self.surface.top(xy)
        along = np.atleast_2d(along)
        zs = np.stack([self.surface.top(xy + k * 0.5 * along) for k in (-1, 0, 1)], 1)
        with np.errstate(all="ignore"):
            return np.nanmedian(zs, 1)

    def z_at(self, xy, along=None):
        """The ground's height at each point at this level: low, the layout's drawn surface; medium/high, the lidar
        (LidarField), the layout's surface where the lidar saw no flat ground."""
        at = np.atleast_2d(xy)
        xy = self.off_platforms(at)
        if not self.level.lidar:
            return self.z_layout(xy, along)
        # the lidar's floor (lowest ground point per cell, 3x3 median), as the layout's own slabs were laid: its blurred
        # mean averaged in dock tops and walls' feet and lifted the ground 0.1-0.8 m by them (stairs' feet, doorsills)
        z = self.field.lowest(xy)
        bad = ~np.isfinite(z)
        if bad.any():
            z[bad] = self.z_layout(np.atleast_2d(xy)[bad], None if along is None else np.atleast_2d(along)[bad] if len(np.atleast_2d(along)) > 1 else along)
        return self.dock_foot(at, z, along)

    def dock_foot(self, xy, z, along=None):
        """Within two kit pieces of a dock platform the street keeps the layout's laid ground, the slabs the dock and
        its stairs were fitted against: the lidar's floor there sat 0.15-0.2 m under them and sank the dock's foot."""
        plats = self.platforms()
        if not plats:
            return z
        from shapely import contains_xy
        from shapely.ops import unary_union

        band = unary_union(plats).buffer(2 * max(self.kit_cell, 0.5), join_style=2)
        m = contains_xy(band, xy[:, 0], xy[:, 1])
        if not m.any():
            return z
        # sampled just off the platform itself (the layout's ground is cut out under it)
        zl = self.z_layout(self.off_platforms(xy[m], reach=0.0), None if along is None else np.atleast_2d(along)[m] if len(np.atleast_2d(along)) > 1 else along)
        z = np.array(z, float)
        z[np.flatnonzero(m)[np.isfinite(zl)]] = zl[np.isfinite(zl)]
        return z

    # ------------------------------------------------------------------ sides
    def assign_curbs(self):
        """Each measured curb point to the street whose axis is nearest, with its s, signed offset and side."""
        pts = np.array([c["at"] for c in self.curbs])
        best = np.full(len(pts), np.inf)
        self.curb_street = np.array([None] * len(pts), object)
        self.curb_s, self.curb_d = np.zeros(len(pts)), np.zeros(len(pts))
        for name, st in self.S.items():
            s, off, dist = st["axis"].project(pts)
            inside = (s > 0.5) & (s < st["axis"].length - 0.5)
            dist = np.where(inside, dist, dist + 5)
            m = dist < best
            best[m] = dist[m]
            self.curb_street[m] = name
            self.curb_s[m], self.curb_d[m] = s[m], off[m]
        self.curb_pts = pts
        self.curb_cls = np.array([c["class"] for c in self.curbs])
        self.curb_h = np.array([c["height"] for c in self.curbs], float)

    def side_profile(self, seg, sign):
        """Per segment side: curb offset knots (or None: an open side, no curb seen), class runs, width runs."""
        st = self.S[seg["street"]]
        node_s = [n["streets"][seg["street"]] for n in self.nodes if seg["street"] in n["streets"]]
        m = (self.curb_street == seg["street"]) & (np.sign(self.curb_d) == sign) & (self.curb_s >= seg["s0"] - 2) & (self.curb_s <= seg["s1"] + 2)
        m &= np.abs(self.curb_d) < 15
        far = m & np.array([all(abs(s - ns) > CORNER_ZONE for ns in node_s) for s in self.curb_s])
        if far.sum() < 10 or (np.ptp(self.curb_s[far]) if far.any() else 0) < 0.3 * (seg["s1"] - seg["s0"]):
            return None
        knots = fit_offset(self.curb_s[far], np.abs(self.curb_d[far]))
        for line in self.curb_lines(seg["street"], sign):
            # a measured curb line (street_overrides.json) is the curb along its span
            sl, dl = line["s"], line["d"]
            if knots is not None and sl[-1] > seg["s0"] and sl[0] < seg["s1"]:
                knots = np.r_[knots[(knots[:, 0] < sl[0]) | (knots[:, 0] > sl[-1])], np.c_[sl, dl]]
                knots = knots[np.argsort(knots[:, 0])]
        pushed = 0
        return {"knots": knots, "n_points": int(far.sum()), "span": [float(self.curb_s[far].min()), float(self.curb_s[far].max())], "cars_cleared": pushed}

    def curb_lines(self, street, sign=None):
        """The street's override curb lines (street_overrides.json "curbs") on side sign: their end stations s, offsets d
        (unsigned), side and direction."""
        out = []
        for c in self.overrides.get("curbs", []):
            if c["street"] != street:
                continue
            axis, ends = self.S[street]["axis"], np.array(c["line"], float)
            u = unit(ends[1] - ends[0])
            # knots at the line's ends and abreast of each axis vertex between them (the axis bends, the curb does not)
            t = np.r_[0.0, np.clip((axis.xy - ends[0]) @ u, 0, (ends[1] - ends[0]) @ u), (ends[1] - ends[0]) @ u]
            s, off, _ = axis.project(ends[0] + np.unique(t)[:, None] * u)
            o = np.argsort(s)
            side = int(np.sign(np.mean(off)))
            if sign is None or side == sign:
                out.append({"s": s[o], "d": np.abs(off[o]), "sign": side, "u": u})
        return out

    def walk_width(self, origin, inward):
        """ray_width, stopped at a dock platform's foot (the walk never climbs onto a dock)."""
        from shapely.geometry import LineString, Point

        w = ray_width(origin, inward, self.walls, self.side_region)[0]
        ray = LineString([origin, origin + w * inward])
        for poly in self.platforms():
            if ray.intersects(poly):
                w = min(w, max(Point(*origin).distance(ray.intersection(poly)), 0.5))
        return w

    def off_platforms(self, xy, reach=None):
        """Points on or within `reach` (default a kit piece) of a dock platform moved to just outside it: the street's
        ground takes the ground's height beside a dock, never the platform's top (a walk rose onto the dock)."""
        plats = self.platforms()
        if not plats:
            return xy
        from shapely.geometry import Point
        from shapely.ops import nearest_points, unary_union

        zone = unary_union(plats).buffer(max(self.kit_cell, 0.5) if reach is None else reach, join_style=2)
        out = np.array(xy, float)
        for i, q in enumerate(out):
            pt = Point(*q)
            if zone.contains(pt):
                edge = nearest_points(zone.exterior if zone.geom_type == "Polygon" else zone.boundary, pt)[0]
                d = np.array(edge.coords[0]) - q
                out[i] = np.array(edge.coords[0]) + 0.05 * d / max(np.linalg.norm(d), 1e-9)
        return out

    def platforms(self):
        """The dock layer's raised platforms (live dock.v*/docks.json): the street's ground runs to their foot, never
        onto them (the dock layer draws their tops)."""
        if not hasattr(self, "_platforms"):
            from shapely.geometry import Polygon

            docks = sorted(self.live.glob("dock.v*/docks.json"), key=lambda f: int(f.parent.name.split(".v")[1]))
            plats = json.loads(docks[-1].read_text()).get("platforms", []) if docks else []
            self._platforms = [Polygon(p["corners"]).buffer(0) for p in plats if len(p.get("corners", [])) >= 3]
        return self._platforms

    def car_extents(self, street):
        """Each recorded car on this street's sides as (s0, s1, inner and outer |offset|, side): its body's span."""
        axis = self.S[street]["axis"]
        out = []
        for P in self.cars:
            s_, off, dist = axis.project(P)
            if np.median(dist) > 20:
                continue
            side = np.sign(np.median(off))
            out.append((float(s_.min()), float(s_.max()), float(np.abs(off).min()), float(np.abs(off).max()), side))
        return out

    def parking_gap(self):
        """How far a parked car's side stands off the curb, from the cars beside a measured curb (median, metres)."""
        if not hasattr(self, "_parking_gap"):
            gaps = []
            for name in self.S:
                m = self.curb_street == name
                for s0, s1, _, outer, side in self.car_extents(name):
                    near = m & (np.sign(self.curb_d) == side) & (self.curb_s >= s0) & (self.curb_s <= s1)
                    g = np.abs(self.curb_d[near]) - outer
                    gaps += [float(x) for x in g if 0 <= x < 1.0]  # a car beside the curb, not one in a travel lane
            self._parking_gap = float(np.median(gaps)) if gaps else 0.0
            print(f"parked cars stand {self._parking_gap:.2f} m off the curb (median of {len(gaps)} measured)")
        return self._parking_gap

    def clear_parked_cars(self, seg, sign, knots):
        """The curb never runs under a recorded car: where one stands past the fitted curb line, the line steps out to
        the car's outer side plus the parking gap over the car's length (the curb points there were sparse)."""
        gap = self.parking_gap()
        ss = np.arange(seg["s0"], seg["s1"] + 0.25, 0.25)
        d = eval_knots(knots, ss)
        need = d.copy()
        pushed = 0
        for s0, s1, inner, outer, side in self.car_extents(seg["street"]):
            if side != sign or s1 < seg["s0"] or s0 > seg["s1"]:
                continue
            on = (ss >= s0) & (ss <= s1)
            # a car standing in the street (its inner side inside the curb) whose outer side crosses the curb line
            if on.any() and inner < d[on].min() and outer + gap > d[on].min():
                need[on] = np.maximum(need[on], outer + gap)
                pushed += 1
        if not pushed:
            return knots, 0
        keep = douglas_peucker(ss, need, 0.1)
        return np.c_[ss[keep], need[keep]], pushed

    def curb_runs(self, street, sign, s_grid, curb_xy, inward, along):
        """Curb class and height at each station: the measured stretches within 1 m, else the step the drawn surface
        shows across the curb line (under 4 cm: flush), as runs."""
        idx = np.nonzero(self.curb_street == street)[0] if street else np.arange(len(self.curbs))
        P = self.curb_pts[idx]
        labels, heights = [], []
        for k, c in enumerate(curb_xy):
            d = np.linalg.norm(P - c, axis=1)
            near = d < 1.0
            if near.any():
                cls = self.curb_cls[idx][near]
                vals, cnt = np.unique(cls, return_counts=True)
                labels.append(str(vals[cnt.argmax()]))
                heights.append(float(np.median(self.curb_h[idx][near])))
            else:
                zr = self.z_at(c - 0.3 * inward[k])[0]
                zs = self.z_at(c + 0.5 * inward[k])[0]
                h = zs - zr if np.isfinite(zr) and np.isfinite(zs) else np.nan
                labels.append("unmeasured" if not np.isfinite(h) else ("flush" if h < 0.04 else ("rolled" if h < 0.10 else ("vertical" if h < 0.22 else "high"))))
                heights.append(h)
        labels = np.array(labels, object)
        heights = np.array(heights)
        # unmeasured stations take their nearest measured neighbour's class
        known = np.nonzero(labels != "unmeasured")[0]
        for k in np.nonzero(labels == "unmeasured")[0]:
            if len(known):
                j = known[np.abs(known - k).argmin()]
                labels[k], heights[k] = labels[j], heights[j]
            else:
                labels[k], heights[k] = "vertical", 0.15
        return runs_of(s_grid, labels, heights)


def fit_corner_radius(P, C, ua, ub, theta):
    """The fillet radius from the measured curb points on this corner alone: for each candidate radius, the median
    distance of the points near the corner to the curb it draws (line, arc, line); it counts only when 3 or more
    points lie on the arc's middle 60% and that median is under 0.2 m. (R or None, why, fit details or None)."""
    bis, k = unit(ua + ub), 1 / np.sin(theta / 2)
    near = P[np.linalg.norm(P - C, axis=1) < 2 * R_RANGE[1]]
    if len(near) < 3:
        return None, f"{len(near)} curb points within {2 * R_RANGE[1]:.0f} m", None
    best = None
    for R in np.arange(R_RANGE[0], R_RANGE[1] + 1e-9, 0.25):
        tt = R / np.tan(theta / 2)
        O = C + k * R * bis
        q = near - C
        la, lb = q @ ua, q @ ub
        use = np.linalg.norm(q, axis=1) < tt + 3.0
        if use.sum() < 3:
            continue
        TA, TB = C + tt * ua, C + tt * ub
        a0, a1 = np.arctan2(*(TA - O)[::-1]), np.arctan2(*(TB - O)[::-1])
        sweep = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi
        ang = np.arctan2(near[:, 1] - O[1], near[:, 0] - O[0])
        frac = ((ang - a0 + np.pi) % (2 * np.pi) - np.pi) / sweep
        on_arc = (frac >= 0) & (frac <= 1)
        r_arc = np.abs(np.linalg.norm(near - O, axis=1) - R)
        r_a = np.where(la >= tt, np.abs(ua[0] * q[:, 1] - ua[1] * q[:, 0]), np.inf)
        r_b = np.where(lb >= tt, np.abs(ub[0] * q[:, 1] - ub[1] * q[:, 0]), np.inf)
        res = np.where(on_arc, r_arc, np.minimum(r_a, r_b))
        mid = int((on_arc & (frac > 0.2) & (frac < 0.8) & (r_arc < 0.3)).sum())
        med = float(np.median(res[use]))
        if mid >= 3 and med < 0.2 and (best is None or med < best[1]):
            best = (float(R), med, mid, int(use.sum()))
    if best is None:
        return None, "no curb points on the arc's middle (the lidar saw no corner curb)", None
    R, med, mid, n = best
    return R, f"fitted to this corner's curb points ({mid} on the arc, {n} in all, median off {med:.2f} m)", {"median_off_m": round(med, 3), "on_arc": mid, "points": n}


def fit_corner_radius_lidar(F, C, ua, ub, theta, h_expect):
    """The fillet radius from the lidar's own step at the corner, where no curb points were measured on it: for each
    candidate radius, the arc's middle 60% sampled every 0.25 m, at each sample the height 0.3 m inside (sidewalk)
    minus 0.3 m outside (road); the radius whose arc lies on the step (the largest mean step) counts when 5 or more
    samples were seen and the mean step is over half the curb's height there. (R or None, why, details)."""
    bis, k = unit(ua + ub), 1 / np.sin(theta / 2)
    best = None
    for R in np.arange(R_RANGE[0], R_RANGE[1] + 1e-9, 0.25):
        tt = R / np.tan(theta / 2)
        O = C + k * R * bis
        TA, TB = C + tt * ua, C + tt * ub
        a0, a1 = np.arctan2(*(TA - O)[::-1]), np.arctan2(*(TB - O)[::-1])
        sw = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi
        n = max(4, int(abs(sw) * R * 0.6 / 0.25))
        ang = a0 + sw * np.linspace(0.2, 0.8, n)
        r = np.c_[np.cos(ang), np.sin(ang)]
        p = O[None] + R * r
        step = F.raw(p - 0.3 * r) - F.raw(p + 0.3 * r)  # sidewalk side (toward O) minus road side
        ok = np.isfinite(step)
        if ok.sum() < 5:
            continue
        m = float(np.median(step[ok]))
        if m > 0.5 * h_expect and (best is None or m > best[1]):
            best = (float(R), m, int(ok.sum()))
    if best is None:
        return None, "no step on any candidate arc in the lidar", None
    R, m, n = best
    return R, f"fitted to the lidar's step round the corner ({n} samples, median step {m * 100:.1f} cm)", {"median_step_m": round(m, 3), "samples": n}


# NACTO Urban Street Design Guide (2013), "Corner Radii": 10-15 ft is the guide's recommended effective radius on
# urban streets; 15 ft (4.57 m), its upper end, stands in only where a corner shows neither curb points nor a step
R_STANDARD = 4.57
R_STANDARD_SRC = "NACTO Urban Street Design Guide, Corner Radii (10-15 ft urban; 15 ft used)"


def curb_shape(label, h):
    """(face run, height) of a curb class: rolled curbs slope over 10 cm, flush and ramps are at road level."""
    if label in ("flush", "ramp") or not np.isfinite(h) or h < 0.04:
        return 0.0, max(0.0, h if np.isfinite(h) and label == "flush" else 0.0)
    return (ROLLED_RUN if label == "rolled" else 0.0), float(h)


# ---------------------------------------------------------------------------------------------------- mesh sink
class Sink:
    """Quads and triangles per (group, look), each face with its own vertices (flat-shaded low poly), st in metres;
    and convex collider prisms."""

    def __init__(self):
        self.meshes = {}
        self.colliders = []
        self.tops = []  # every walkable top triangle, for the surface the joints and wells sit on

    def face(self, group, look, pts, st=None, top=True, collide=False):
        pts = np.asarray(pts, float)
        if len(pts) < 3:
            return
        a2 = 0.5 * np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1])
        if top and a2 < 0:
            pts = pts[::-1]
            st = None if st is None else np.asarray(st)[::-1]
        if top and abs(a2) < 1e-6:
            return
        m = self.meshes.setdefault((group, look), {"pts": [], "counts": [], "st": []})
        m["pts"].extend(pts.tolist())
        m["counts"].append(len(pts))
        m["st"].extend((np.asarray(st) if st is not None else pts[:, :2]).tolist())
        if top:
            for k in range(1, len(pts) - 1):
                self.tops.append([pts[0], pts[k], pts[k + 1]])
        if collide:
            self.colliders.append((group, pts))

    def prism(self, group, pts):
        self.colliders.append((group, np.asarray(pts, float)))

    def triangles(self):
        return sum(c - 2 for m in self.meshes.values() for c in m["counts"])


# ---------------------------------------------------------------------------------------------------- the build
def build(B: Builder, pool, sink: Sink):
    """The street network as one welded mesh (road_kit), built incrementally like a road builder: from the first
    junction, each of its streets is extruded out along its axis; when a street reaches the next junction, that
    junction is made from its arms' cross-sections and the street's last row joins its mouth (the same vertices);
    then on from there. A street with no junction at an end stops at its own last row. Then, off the network: the
    lots (one pad per material), tree wells and covers (sink). pool.log is the step log."""
    from world_builder import rk
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    lv = B.level
    B.assign_curbs()
    rep = B.report
    for seg in B.segs:
        seg["sides"] = {s_: B.side_profile(seg, s_) for s_ in (1, -1)}
    h_all = float(np.median(B.curb_h[B.curb_cls != "flush"])) if (B.curb_cls != "flush").any() else 0.15
    for name, st in B.S.items():
        ds = [k[1] for seg in B.segs if seg["street"] == name for p in seg["sides"].values() if p for k in p["knots"]]
        lane_edge = max(abs(l["offset"]) + l["width"] / 2 for l in st["lanes"])
        st["d_open"] = float(np.median(ds)) if ds else lane_edge + 2.4 + GUTTER_W
        rep["streets"][name] = {"axis": st["axis"].xy.round(2).tolist(), "length_m": round(st["axis"].length, 1), "lanes": st["lanes"],
                                "open_side_offset_m": round(st["d_open"], 2),
                                "open_side_from": "the street's measured curb offset, mirrored" if ds else "lanes + a 2.4 m parking band + gutter"}
    # a side the lidar saw no curb on (the robot walked the other side) still gets a curb and walk where the layout
    # has ground beyond the road along most of it (a city street has both): the street's measured curb offset, mirrored
    from shapely.geometry import Point as _Pt

    for seg in B.segs:
        st = B.S[seg["street"]]
        for sign in (1, -1):
            if seg["sides"][sign]:
                continue
            ss = np.arange(seg["s0"], seg["s1"] + 1.0, 1.0)
            p = st["axis"].at(ss)
            n = left(st["axis"].tangent(ss))
            beyond = p + sign * (st["d_open"] + CURB_TOP_W + 1.0) * n
            ground = float(np.mean([B.coverage.contains(_Pt(*q)) for q in beyond]))
            # not where the mirrored curb would cut across another street's road (a street bending alongside this one)
            curb_at = p + sign * st["d_open"] * n
            in_other = np.zeros(len(ss), bool)
            for other, ost in B.S.items():
                if other != seg["street"]:
                    in_other |= ost["axis"].project(curb_at)[2] < ost["d_open"]
            if ground >= 0.5 and in_other.mean() < 0.1:
                seg["sides"][sign] = {"knots": np.array([[seg["s0"], st["d_open"]], [seg["s1"], st["d_open"]]]), "n_points": 0,
                                      "span": [float(seg["s0"]), float(seg["s1"])], "cars_cleared": 0,
                                      "from": f"mirrored: no curb measured, layout ground beyond on {ground:.0%}"}

    def z_fill(xy):
        # where this level has no height: the lidar's, else its nearest flat ground (one constant for the whole map dug
        # pits and raised humps wherever the street climbs away from it)
        xy = np.atleast_2d(xy)
        z = B.z_at(xy)
        bad = ~np.isfinite(z)
        if bad.any():
            z[bad] = B.field.top(xy[bad])
            bad = ~np.isfinite(z)
            if bad.any():
                z[bad] = B.field.nearest(xy[bad])
        return z

    # ---- each segment side's runs along the street: curb offset, class and height, sidewalk width
    for seg in B.segs:
        axis = B.S[seg["street"]]["axis"]
        seg["runs"] = {}
        for sign in (1, -1):
            if not seg["sides"][sign]:
                continue
            ss = np.arange(seg["s0"], seg["s1"] + 0.5, 0.5)
            p = axis.at(ss)
            n = left(axis.tangent(ss))
            d = eval_knots(seg["sides"][sign]["knots"], ss)
            inward = sign * n
            cxy = p + (sign * d)[:, None] * n
            cls = B.curb_runs(seg["street"], sign, ss, cxy, inward, None)
            back = cxy + CURB_TOP_W * inward
            ws = np.array([ray_width(back[k], inward[k], B.walls, B.side_region)[0] for k in range(len(ss))])
            cap = np.array([B.walk_width(back[k], inward[k]) for k in range(len(ss))])
            # the walls' runs are smoothed; a dock platform cuts them exactly, however short it is
            seg["runs"][sign] = {"cls": cls, "w": cap_runs(step_runs(ss, ws), ss, cap)}

    def run_at(runs, s):
        for r in runs:
            if s <= r["s1"] + 0.25:
                return r
        return runs[-1]

    def side_at(seg, sign, s):
        """(curb offset, (class, height), ramp, sidewalk width) of a segment side at street station s; None: open."""
        prof = seg["sides"][sign]
        if not prof:
            return None
        d = float(eval_knots(prof["knots"], np.array([s]))[0])
        r = run_at(seg["runs"][sign]["cls"], s)
        w = max(run_at(seg["runs"][sign]["w"], s)["value"], 0.3)
        lab, h = r["label"], r["value"]
        # the measured class to the two curb kinds: vertical and high a gutter curb; rolled a lip curb; a ramp a
        # gutter curb lowered to flush (the ramp's 1:10 flares are the class runs' own 0.25 m blends); flush a
        # gutter curb of its (near zero) measured height
        if lab == "ramp":
            return d, ("gutter", h_all), 1.0, w
        if lab == "flush" or not np.isfinite(h):
            return d, ("gutter", max(0.0, h if np.isfinite(h) else 0.0)), 0.0, w
        return d, ("lip" if lab == "rolled" else "gutter", float(h)), 0.0, w

    def counts_of(seg):
        """The segment's fixed point counts: its widest road half and sidewalk on each side (an open side: none),
        so every row of it, and the mouths it joins, have the same points."""
        st = rk.STEP[lv.name]
        road, side = [], []
        for sign in (-1, 1):
            ss = np.linspace(seg["s0"], seg["s1"], 20)
            vals = [side_at(seg, sign, s) for s in ss]
            half = max((v[0] for v in vals if v), default=B.S[seg["street"]]["d_open"])
            wmax = max((v[3] for v in vals if v), default=0.0)
            curbed = seg["sides"][sign] is not None
            road.append(1 if st is None else max(1, int(np.ceil((half - (GUTTER_W if curbed else 0.0)) / st))))
            side.append(0)
        return {"road": road, "side": side}

    def profile_at(seg, s, flip=False, shift=0.0):
        """The segment's profile at station s (flip: seen from the other end, its sides swapped), its offsets from a
        line shift m to the left of the axis (an arm run along a measured curb line)."""
        sides = {}
        for k, sign in ((0, -1), (1, 1)):
            sides[k] = side_at(seg, sign, s)
        if flip:
            sides = {0: sides[1], 1: sides[0]}
        d_open = B.S[seg["street"]]["d_open"]
        half = tuple(v[0] if v else d_open for v in (sides[0], sides[1]))
        half = (half[0] + shift, half[1] - shift)
        curb = [v[1] if v else None for v in (sides[0], sides[1])]
        ramp = tuple(v[2] if v else 0.0 for v in (sides[0], sides[1]))
        return rk.Profile.simple(half, curb, True, ramp)

    def z_row(xy, sec):
        """Heights of one cross-section row from the lidar: road points the ground under them (less the level's
        drop); the gutter and the curb's foot the road at the gutter's outer edge; the curb's top that plus its
        measured height; the sidewalk the ground under it, never under the curb's back by more than 3 cm except
        on a ramp."""
        names = [q[0] for q in sec]
        rel = np.array([q[2] for q in sec])
        z = z_fill(xy)
        out = z.copy()
        for side in ("R_", "L_"):
            idx = [i for i, n_ in enumerate(names) if n_.startswith(side)]
            if not idx:
                continue
            nm = {names[i][2:]: i for i in idx}
            if "gut_out" not in nm:
                for i in idx:
                    out[i] = z[i] - lv.road_drop
                continue
            zg = z[nm["gut_out"]]
            for i in idx:
                nme = names[i][2:]
                if nme.startswith("road") or nme == "open":
                    out[i] = z[i] - lv.road_drop
                elif nme in ("gut_out", "pan", "foot"):
                    out[i] = zg - lv.road_drop + rel[i]
                else:  # the curb's face, top and back
                    out[i] = zg + rel[i]
        ia = names.index("axis")
        out[ia] = z[ia] - lv.road_drop
        return out

    def R_fit(C, ua, ub, theta):
        R, src, fit = fit_corner_radius(B.curb_pts, C, ua, ub, theta)
        if R is None:
            near = np.linalg.norm(B.curb_pts - C, axis=1) < 15
            hx = float(np.median(B.curb_h[near])) if near.any() else h_all
            R, src2, fit = fit_corner_radius_lidar(B.field, C, ua, ub, theta, max(hx, 0.04))
            src = src2 if R is not None else f"FALLBACK: {R_STANDARD_SRC} ({src}; {src2})"
        rep["corners"].append({"curb_corner": np.round(C, 2).tolist(), "radius_m": round(float(R or R_STANDARD), 2),
                               "radius_from": src, "radius_fitted": R is not None, "fit": fit})
        return R if R is not None else R_STANDARD

    def arm_shift(a, s):
        """How far left (looking out along a fixed arm) its line runs of the street's axis at station s; 0 else."""
        if not a["fixed"]:
            return 0.0
        return float(left(a["arm"].u) @ (a["arm"].o - B.S[a["seg"]["street"]]["axis"].at(np.array([s]))[0]))

    # ---- the junctions' arms: each segment end at a node, its profile there seen from the junction
    node_by = {n["id"]: n for n in B.nodes}
    seg_counts = {seg["id"]: counts_of(seg) for seg in B.segs}
    arms_at = {}
    for seg in B.segs:
        axis = B.S[seg["street"]]["axis"]
        for end, nid in (("s0", seg["n0"]), ("s1", seg["n1"])):
            if nid is None:
                continue
            s_node = node_by[nid]["streets"][seg["street"]]
            out_dir = 1 if end == "s0" else -1
            s_prof = float(np.clip(s_node + out_dir * 12.0, seg["s0"], seg["s1"]))
            c = seg_counts[seg["id"]]
            cnt = c if out_dir > 0 else {"road": c["road"][::-1], "side": c["side"][::-1]}
            u = axis.tangent(np.array([s_node + out_dir * 3.0]))[0] * out_dir
            o = axis.at(np.array([s_node]))[0]
            # a measured curb line (street_overrides.json) reaching this junction sets the arm's direction
            fixed = next((ln["u"] * np.sign(ln["u"] @ u) for ln in B.curb_lines(seg["street"]) if np.min(np.abs(ln["s"] - s_node)) <= CORNER_ZONE and ln["s"][-1] > seg["s0"] and ln["s"][0] < seg["s1"]), None)
            if fixed is not None:
                u = fixed
            a_ = {"seg": seg, "end": end, "s_node": s_node, "dir": out_dir, "fixed": fixed is not None}
            arm = rk.Arm(u, None, R_fit, name=f"{seg['id']}:{end}", origin=o, counts=cnt)
            a_["arm"] = arm
            arm.profile = profile_at(seg, s_prof, flip=(out_dir < 0), shift=arm_shift(a_, s_prof))
            arms_at.setdefault(nid, []).append(a_)
    made, junctions = {}, {}

    def make_junction(nid):
        arms = arms_at.get(nid, [])
        if len(arms) < 2:
            return None
        # an arm is straight from the node, its street may curve: twice, the junction is made in a scratch pool and
        # each arm turned to point at its street's axis where its mouth fell, with the street's profile there, so the
        # street meets its mouth where its own axis is (no bend toward a straight arm) and as wide as it is there
        kept_corners = rep["corners"]
        for _ in range(2):
            rep["corners"] = []
            trial = rk.junction(rk.Pool(), node_by[nid]["xy"], [a["arm"] for a in arms], lv.name, z_fill, name=f"junction_{nid}", z_row=z_row)
            for a, m in zip(arms, trial["mouths"]):
                seg = a["seg"]
                s_m = float(np.clip(a["s_node"] + a["dir"] * m["s"], seg["s0"], seg["s1"]))
                p_m = B.S[seg["street"]]["axis"].at(np.array([s_m]))[0]
                if np.linalg.norm(p_m - a["arm"].o) > 1e-3 and not a["fixed"]:
                    a["arm"].u = unit(p_m - a["arm"].o)
                a["s_prof"] = s_m
                a["arm"].profile = profile_at(seg, s_m, flip=(a["dir"] < 0), shift=arm_shift(a, s_m))
        rep["corners"] = kept_corners
        j = rk.junction(pool, node_by[nid]["xy"], [a["arm"] for a in arms], lv.name, z_fill, name=f"junction_{nid}", z_row=z_row)
        made[nid] = {a["arm"].name: m for a, m in zip(arms, j["mouths"])}
        junctions[nid] = (j, arms)
        rep["nodes"].append({"id": nid, "xy": node_by[nid]["xy"].round(2).tolist(), "streets": node_by[nid]["streets"], "arms": len(arms),
                             "mouths_m": {a["arm"].name: round(m["s"], 2) for a, m in zip(arms, j["mouths"])}})
        return j

    def extrude(seg):
        """The segment swept from its first junction's mouth to its last's (or its own ends): rows where the
        straight run between kept rows would miss the lidar by the level's tolerance."""
        axis = B.S[seg["street"]]["axis"]
        a0, a1 = seg["s0"], seg["s1"]
        first = last = None
        if seg["n0"] in made:
            m = made[seg["n0"]][f"{seg['id']}:s0"]
            a0 = node_by[seg["n0"]]["streets"][seg["street"]] + m["s"]
            first = m["ids"]
        if seg["n1"] in made:
            m = made[seg["n1"]][f"{seg['id']}:s1"]
            a1 = node_by[seg["n1"]]["streets"][seg["street"]] - m["s"]
            last = m["ids"][::-1]
        if a1 - a0 < 0.3:
            pool.step("skip", piece=seg["id"], why=f"{a1 - a0:.2f} m between its mouths")
            return None
        ss = np.r_[np.arange(a0, a1, 0.25), a1]
        cnt = seg_counts[seg["id"]]
        # near a joined end the street is its junction arm's: the arm's straight line (origin + s u) and the arm's
        # profile, so its end row is the mouth row the junction made; back into its own axis and measured profile
        # over JOIN_SLOPE x the larger of the two differences (the kit's seam-closing 1 in 20), at most a third of it
        P_axis = axis.at(ss)
        P = P_axis.copy()
        ends = []
        for nid, end, a_end in ((seg["n0"], "s0", a0), (seg["n1"], "s1", a1)):
            arm = next((x for x in arms_at.get(nid, []) if x["seg"]["id"] == seg["id"] and x["end"] == end), None) if nid in made else None
            if arm is None:
                continue
            A = arm["arm"]
            line = A.o[None] + ((ss - arm["s_node"]) * arm["dir"])[:, None] * A.u[None]
            own = profile_at(seg, a_end).section(lv.name, cnt)
            # a fixed arm's profile measured from its line, seen along the street (its offsets left of the street's)
            armsec = profile_at(seg, arm["s_prof"], shift=arm["dir"] * arm_shift(arm, arm["s_prof"])).section(lv.name, cnt)
            dev = float(np.linalg.norm(line[0 if end == "s0" else -1] - P_axis[0 if end == "s0" else -1]))
            dh = max(abs(x[1] - y[1]) for x, y in zip(own, armsec)) if [q[0] for q in own] == [q[0] for q in armsec] else 0.0
            # the arm's rows are square to its line, the street's to its axis: their edges differ by half x the turn
            tan = axis.tangent(np.array([a_end]))[0]
            turn = float(np.arccos(np.clip(tan @ (A.u * arm["dir"]), -1, 1)))
            dturn = max(abs(q[1]) for q in armsec) * np.sin(turn)
            L = max(rk.JOIN_SLOPE * max(dev, dh, dturn), 1e-3)
            other_free = (seg["n1"] if end == "s0" else seg["n0"]) not in made
            if other_free and L >= a1 - a0:
                L = np.inf  # a stub with a free end (the map's edge) too short to bend back: its arm's, all of it
            else:
                L = min(L, (a1 - a0) / 3)
            x = np.clip(1 - (np.abs(ss - a_end)) / L, 0, 1)
            w = x * x * (3 - 2 * x)
            # the mouth's offset from the axis, faded out along the street (the street keeps its own curve: the arm's
            # straight line followed into a bending street bowed the curb out by the bend's sagitta)
            k_end = 0 if end == "s0" else -1
            if arm["fixed"]:
                # rows move square onto a fixed arm's line and their profile is measured from there: the curb stays on its knots
                P = P + w[:, None] * ((A.o + ((P_axis - A.o) @ A.u)[:, None] * A.u) - P_axis)
                ends.append((a_end, L, arm))
                continue
            P = P + w[:, None] * (line[k_end] - P_axis[k_end])[None]
            ends.append((a_end, L, armsec))
        path = rk.Path2(P)

        def sec_at(s):
            weight = lambda a_end, L: (lambda x: x * x * (3 - 2 * x))(float(np.clip(1 - abs(a0 + s - a_end) / L, 0, 1)))
            shift = sum(weight(a_end, L) * a["dir"] * arm_shift(a, a0 + s) for a_end, L, a in ends if isinstance(a, dict))
            sec = profile_at(seg, a0 + s, shift=shift).section(lv.name, cnt)
            for a_end, L, armsec in ends:
                w = weight(a_end, L)
                if w <= 0 or isinstance(armsec, dict):
                    continue
                if [q[0] for q in sec] != [q[0] for q in armsec]:
                    sec = armsec if w >= 0.5 else sec
                    continue
                sec = [(q[0], q[1] + w * (r[1] - q[1]), q[2] + w * (r[2] - q[2]), q[3] if w < 0.5 else r[3]) for q, r in zip(sec, armsec)]
            return sec
        # candidate rows (every metre, the level's step, and either side of a run's change), kept by tolerance
        step = min(1.0, lv.step or 1.0)
        cand = list(np.arange(0, path.length, step)) + [path.length]
        for sign in (1, -1):
            for key in ("cls", "w"):
                for r in seg.get("runs", {}).get(sign, {}).get(key, [])[1:]:
                    cand += [r["s0"] - a0 - 0.25, r["s0"] - a0 + 0.25]
        cand = np.array(sorted({round(float(c), 4) for c in cand if 0 <= c <= path.length}))
        X = []
        for s in cand:
            sec = sec_at(s)
            p = path.at(s)[0]
            n = left(path.tangent(s)[0])
            xy = p[None] + np.array([q[1] for q in sec])[:, None] * n[None]
            X.append(np.c_[xy, z_row(xy, sec)])
        X = np.array(X)
        must = {0, len(cand) - 1}
        kept, i = [0], 0
        while i < len(cand) - 1:
            j, best = i + 1, i + 1
            while j < len(cand) and cand[j] - cand[i] <= lv.row_max + 1e-6:
                t = (cand[i + 1: j] - cand[i]) / max(cand[j] - cand[i], 1e-9)
                if len(t):
                    err = np.abs(X[i][None] + t[:, None, None] * (X[j] - X[i])[None] - X[i + 1: j])
                    if err[..., :2].max() > TOL_XY or err[..., 2].max() > lv.tol_z:
                        break
                best = j
                if j in must:
                    break
                j += 1
            kept.append(best)
            i = best
        # the street's own rows (from its own axis and profile), its ends snapped onto the junctions' mouths (blended
        # back into its body over 20x the move: the seam-closing join), then into the pool sharing the mouths' vertices
        r = rk.extrude(path, sec_at, lv.name, z_fill, name=seg["id"], z_row=z_row, stations=cand[sorted(set(kept))], s0=a0)
        moved = [0.0, 0.0]
        if first is not None:
            moved[0] = rk.snap(r, "start", made[seg["n0"]][f"{seg['id']}:s0"]["xyz"])
        if last is not None:
            moved[1] = rk.snap(r, "end", made[seg["n1"]][f"{seg['id']}:s1"]["xyz"][::-1])
        rk.emit(pool, r, first=first, last=last)
        rep["segments"].append({"id": seg["id"], "street": seg["street"], "s": [round(a0, 2), round(a1, 2)], "nodes": [seg["n0"], seg["n1"]],
                                "rows": len(r["rows"]), "candidates": len(cand), "counts": cnt, "joins": [first is not None, last is not None],
                                "end_moved_m": [round(m_, 3) for m_ in moved]})
        return {"seg": seg, "path": path, "rows": r["rows"], "s": r["s"], "names": r["names"], "a0": a0}

    # ---- the incremental build: breadth first from the first junction
    order, done_seg = [], set()
    start = [n["id"] for n in B.nodes if len(arms_at.get(n["id"], [])) >= 2]
    queue = start[:1]
    seen = set(queue)
    built = {}
    while True:
        if not queue:
            rest = [n for n in start if n not in seen]
            if not rest:
                break
            queue = [rest[0]]
            seen.add(rest[0])
        nid = queue.pop(0)
        if nid not in made:
            make_junction(nid)
        for a in arms_at.get(nid, []):
            seg = a["seg"]
            if seg["id"] in done_seg:
                continue
            other = seg["n1"] if a["end"] == "s0" else seg["n0"]
            if other is not None and other not in made and len(arms_at.get(other, [])) >= 2:
                make_junction(other)  # the street reached the next junction: made from its arms, then joined
                if other not in seen:
                    seen.add(other)
                    queue.append(other)
            done_seg.add(seg["id"])
            built[seg["id"]] = extrude(seg)
    for seg in B.segs:  # streets with no junction at either end
        if seg["id"] not in done_seg:
            done_seg.add(seg["id"])
            built[seg["id"]] = extrude(seg)

    # ---- the sidewalk network: its own strips along every curb's back, block by block (a junction's corner, the
    # street's side out of it, the next junction's corner, ...), its width the measured one (curb's back to the wall)
    walks = build_walks(B, pool, sink, lv, built, junctions, z_fill)
    rep["sidewalks"] = {"runs": len(walks), "length_m": round(sum(float(w["s"][-1]) for w in walks), 1)}

    # ---- off the network: joint lines (low), tree wells, covers, lots
    V = np.array(pool.V)
    tops = np.array([[V[a], V[b], V[c]] for a, b, c, lk in pool.F if lk in ("asphalt", "gutter", "curb", "slab", "ramp", "joint")])
    up = np.cross(tops[:, 1] - tops[:, 0], tops[:, 2] - tops[:, 0])[:, 2] > 0 if len(tops) else np.zeros(0, bool)
    surf = GroundSurface(tops[up]) if len(tops) else None
    joints = 0
    for w in walks if lv.joints else []:
        col = w["edge_col"]
        far = len(w["names"]) - 1 if col == 0 else 0
        for s_ in np.arange(JOINT_EVERY, w["s"][-1], JOINT_EVERY):
            o0, o1 = w["offs"][0][col], w["offs"][0][far]
            pts = [rk._at(w, s_, o) for o in (o0, (o0 + o1) / 2, o1)]
            joints += joint_line(sink, f"{w['name']}/joints", pts, surf)
    rep["joint_lines"] = joints
    side_poly = unary_union([Polygon([V[a][:2], V[b][:2], V[c][:2]]).buffer(0) for a, b, c, lk in pool.F if lk == "slab"])
    foot_lines = []
    for b in built.values():
        if not b:
            continue
        for sgn in ("R_", "L_"):
            if f"{sgn}foot" in b["names"]:
                i = b["names"].index(f"{sgn}foot")
                foot_lines.append(np.array([V[r[i]][:2] for r in b["rows"]]))
    wells = 0
    from shapely.geometry import Point

    for t in B.trees:
        if not side_poly.contains(Point(*t).buffer(WELL / 2)) or not foot_lines:
            continue
        best = None
        for xy in foot_lines:
            d = np.linalg.norm(xy - t, axis=1)
            i = int(d.argmin())
            if len(xy) > 1 and (best is None or d[i] < best[0]):
                j = min(i + 1, len(xy) - 1)
                best = (d[i], unit(xy[j] - xy[j - 1]))
        if best is None:
            continue
        u = best[1]
        v = left(u)
        c4 = np.array([t + (a_ * u + b_ * v) * WELL / 2 for a_, b_ in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        z = surf.top(c4) if surf is not None else np.full(4, np.nan)
        if np.isfinite(z).all():
            sink.face("tree_wells", "well", np.c_[c4, z + 0.006], top=True)
            wells += 1
    rep["tree_wells"] = wells
    covers = 0
    for pc in B.pieces["pieces"]:
        if pc["kind"] != "cover" or surf is None:
            continue
        c0, r = np.array(pc["anchor"][:2]), 0.5 * float(pc["scale"][0])
        ang = np.linspace(0, 2 * np.pi, 9)[:-1]
        ring = c0 + r * np.c_[np.cos(ang), np.sin(ang)]
        z = surf.top(ring)
        if np.isfinite(z).all():
            sink.face("covers", "cover", np.c_[ring, z + 0.006], top=True)
            covers += 1
    rep["covers"] = covers
    # ---- what is not street: one pad per material, none under another or under the street
    street_exact = unary_union([Polygon([V[a][:2], V[b][:2], V[c][:2]]).buffer(0) for a, b, c, lk in pool.F]).buffer(0)
    foot = street_exact.buffer(0.01)
    import shapely
    street_xyz = V
    from scipy.spatial import cKDTree

    snap = cKDTree(street_xyz[:, :2]) if len(street_xyz) else None
    refs = {lk: V[sorted({i for a, b, c, l_ in pool.F if l_ == lk for i in (a, b, c)})] for lk in ("asphalt", "slab")}
    walk_tree = cKDTree(refs["slab"][:, :2]) if len(refs["slab"]) else None

    def walk_flush(z, xy, look):
        """Walk-look ground within two kit pieces of the walk carries the walk's own height on to the wall (the lidar's
        floor by a wall's foot rose and drew a ledge along the facade)."""
        if look != "slab" or walk_tree is None:
            return z
        d, j = walk_tree.query(np.atleast_2d(xy)[:, :2])
        z = np.array(z, float)
        # a difference over a measured curb's height is a real step (a doorstep, a raised apron): kept
        step = float(np.median([c["height"] for c in B.curbs if c["class"] != "flush"] or [0.15]))
        near = (d < 2 * max(B.kit_cell, 0.5)) & (np.abs(z - refs["slab"][j, 2]) < step)
        z[near] = refs["slab"][j[near], 2]
        return z

    pads, pad_rep = lot_pads(B, refs, foot)
    pads, pad_rep["asphalt_to_concrete"] = driven_asphalt_only(B, pads)
    pads, pad_rep["holes_filled_m2"] = fill_holes(B, pads, foot)
    pads, pad_rep["asphalt_at_walk_height_m2"] = walk_level_lots(B, pads, refs)
    walk_foot = unary_union([Polygon([V[a][:2], V[b][:2], V[c][:2]]).buffer(0) for a, b, c, lk in pool.F if lk in ("slab", "ramp")])
    road_foot = unary_union([Polygon([V[a][:2], V[b][:2], V[c][:2]]).buffer(0) for a, b, c, lk in pool.F if lk in ("asphalt", "gutter")])
    pads, pad_rep["one_look_per_area"] = one_look_per_area(B, pads, walk_foot, road_foot)
    lot_rep = {"pads": pad_rep}
    for look, region in pads.items():
        region = region.buffer(-0.025).buffer(0.025).simplify(0.05)
        if B.kit_cell > 0:
            # the stair-step the layout's square pieces leave beside the street is filled out to the street's edge
            # (within one piece of it, where the pad reaches the street), so the pad meets the street along its line
            band = foot.buffer(B.kit_cell, join_style=2).difference(foot)
            region = region.union(band.intersection(region.buffer(B.kit_cell, join_style=2))).difference(foot).buffer(0)
            for other in (o for o in pads if o != look):
                region = region.difference(pads[other])
        for plat in B.platforms():
            region = region.difference(plat)
            region = region.simplify(0.05)
        if region.is_empty:
            continue
        # cut against the street with a margin (and simplified), the pad stopped short of it: a sliver along every
        # seam (5484 on aic_loop1's high level) lit through. It reaches under the street's edge instead, sunk below it
        # (the gap between them closed, then SEAM_TUCK under the street), none of it into another pad
        grown = region.buffer(2 * SEAM_TUCK, join_style=2).intersection(street_exact.buffer(SEAM_TUCK, join_style=2))
        for other in (o for o in pads if o != look):
            grown = grown.difference(pads[other])
        region = region.union(grown).buffer(0)
        n_tris = 0
        for piece in grid_split(region, lv.lot_cell):
            # the ground is continuous, under buildings too (an under-building lot's floor the lidar saw in patches
            # left holes to fall through); a floor no one sees inside a closed building costs nothing
            tris = cdt_polygon(piece)
            if not len(tris):
                continue
            Vt = tris.reshape(-1, 2)
            z = B.z_at(Vt) - (lv.road_drop if look == "asphalt" else 0.0)
            z = walk_flush(z, Vt, look)
            if snap is not None:
                # within a kit piece of the street the pad takes the street's height, so the seam has no step
                d, j = snap.query(Vt)
                close = d < max(0.02, B.kit_cell)
                z[close] = street_xyz[j[close], 2]
                under = shapely.contains_xy(street_exact, Vt[:, 0], Vt[:, 1]) & (shapely.distance(street_exact.boundary, shapely.points(Vt)) > 1e-3)
                z[under] = street_xyz[j[under], 2] - SEAM_DROP
            if not np.isfinite(z).any():
                continue
            z = fill_nan_nearest(Vt, z)
            T = np.c_[Vt, z].reshape(-1, 3, 3)
            for t in T:
                sink.face(f"filler/{look}", "lot_" + look, t)
            n_tris += len(T)
            # its colliders are its drawn triangles: one prism over a piece's ring put a warped piece's middle up to
            # 0.36 m over or under the drawn ground (aic_loop1's M20 sank at (51.2, -27.0))
            for t in T:
                sink.prism(f"filler/{look}", t)
        lot_rep[look] = {"area_m2": round(region.area, 1), "triangles": n_tris}
    rep["lots"] = lot_rep
    return built


def build_walks(B, pool, sink, lv, built, junctions, z_fill):
    """The sidewalk network along the road network's curb backs (sidewalk_kit.along_network): each block's run is
    the chain of curb-back columns around it, a junction's corner (from arm a's mouth to arm b's), arm b's street
    side out to its far junction, that junction's corner, and on, until it closes or meets a street with no curb or
    a dead end; streets' curbed sides no chain reached are runs of their own. The walk lies on the run's right
    (the block's side), its width at each curb-back vertex the measured one: from the curb's back to the first
    wall line within 12 m (else to where the layout's sidewalk ends: ray_width); its heights the lidar's, climbing
    from the curb's back over 1.2 m (a curb ramp's dip)."""
    from world_builder import rk
    from world_builder import sk

    V = lambda ids: np.array([pool.V[i] for i in ids])
    seg_by = {seg["id"]: seg for seg in B.segs}

    def corner_col(c):
        rows = c["rows"]
        ia, ib = c["names"].index("back"), c["names_b"].index("back")
        return [r[ia] for r in rows[:-1]] + [rows[-1][ib]]

    def side_col(seg_id, side_name, forward):
        b = built.get(seg_id)
        if not b or side_name not in b["names"]:
            return None
        i = b["names"].index(side_name)
        col = [r[i] for r in b["rows"]]
        return col if forward else col[::-1]

    start_of = {}  # (node, arm index) -> the curbed corner starting at that arm's left side
    for nid, (j, arms) in junctions.items():
        for c in j["corners"]:
            if c["curbed"] and c["kind"] == "fillet":
                start_of[(nid, c["arms"][0])] = (nid, c)
    used_corners, used_sides, runs = set(), set(), []
    for key0, (nid0, c0) in start_of.items():
        if id(c0) in used_corners:
            continue
        chain, nid, c = [], nid0, c0
        while c is not None and id(c) not in used_corners:
            used_corners.add(id(c))
            chain.append((corner_col(c), "corner"))
            j, arms = junctions[nid]
            arm = arms[c["arms"][1]]
            seg, end = arm["seg"], arm["end"]
            forward = end == "s0"
            side_name = "R_back" if forward else "L_back"
            col = side_col(seg["id"], side_name, forward)
            if col is None:
                break
            chain.append((col, "side"))
            used_sides.add((seg["id"], side_name))
            other = seg["n1"] if forward else seg["n0"]
            if other not in junctions:
                break
            j2, arms2 = junctions[other]
            other_end = "s1" if forward else "s0"
            x = next((k for k, a in enumerate(arms2) if a["seg"]["id"] == seg["id"] and a["end"] == other_end), None)
            nxt = start_of.get((other, x)) if x is not None else None
            nid, c = (nxt[0], nxt[1]) if nxt else (None, None)
        runs.append(chain)
    for seg in B.segs:
        for side_name in ("R_back", "L_back"):
            if (seg["id"], side_name) in used_sides:
                continue
            col = side_col(seg["id"], side_name, side_name == "R_back")
            if col is not None:
                runs.append([(col, "side")])
    walks = []
    for k, chain in enumerate(runs):
        chain = [(ids, kind) for ids, kind in chain if len(ids) > 1]
        hosts = [(ids, V(ids), -1) for ids, _ in chain]
        if not hosts:
            continue
        # the measured width (curb's back to the first wall, else to the layout's sidewalk edge) at each vertex, then
        # one width per street side: a city lays a block's sidewalk at one width, and a building line stepping back
        # (a plaza, a forecourt) widens the paving, not the walk (that is a pad: lot_pads). A corner takes the mean of
        # its two sides; a side tapers to its corners' width over JOIN_SLOPE x the difference (the kit's 1 in 20)
        def measured(P):
            out_w = []
            for i in range(len(P)):
                a_, b_ = P[max(i - 1, 0), :2], P[min(i + 1, len(P) - 1), :2]
                out_w.append(max(B.walk_width(P[i, :2], -left(unit(b_ - a_))), 0.5))
            return np.array(out_w)

        side_w = [float(np.median(measured(V(ids)))) if kind == "side" else None for ids, kind in chain]
        closed = len(chain) > 1 and chain[0][0][0] == chain[-1][0][-1]  # round the whole block
        nbr = lambda q, d: (q + d) % len(chain) if closed else q + d
        for q, (ids, kind) in enumerate(chain):
            if kind == "corner":
                nb = [side_w[r] for r in (nbr(q, -1), nbr(q, 1)) if 0 <= r < len(chain) and side_w[r] is not None]
                side_w[q] = float(np.mean(nb)) if nb else float(np.median(measured(V(ids))))
        ids_all, w_all = [], []
        for q, (ids, kind) in enumerate(chain):
            P = V(ids)
            sl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1))]
            w = np.full(len(P), side_w[q])
            if kind == "side":
                for r, at_end in ((nbr(q, -1), sl), (nbr(q, 1), sl[-1] - sl)):
                    if 0 <= r < len(chain) and chain[r][1] == "corner":
                        ramp = min(rk.JOIN_SLOPE * abs(side_w[r] - side_w[q]), sl[-1] / 2)
                        x = np.clip(1 - at_end / max(ramp, 1e-6), 0, 1)
                        w = w + (side_w[r] - side_w[q]) * x * x * (3 - 2 * x)
            # the block's one width stops short of a dock platform in its way
            for i in range(len(P)):
                a_, b_ = P[max(i - 1, 0), :2], P[min(i + 1, len(P) - 1), :2]
                inward = -left(unit(b_ - a_))
                cap = B.walk_width(P[i, :2], inward)
                if cap < ray_width(P[i, :2], inward, B.walls, B.side_region)[0] - 0.3:
                    w[i] = min(w[i], cap)
            skip = 1 if ids_all and ids[0] == ids_all[-1] else 0
            ids_all += list(ids[skip:])
            w_all += list(w[skip:])
        P = V(ids_all)
        keep = [0] + [i for i in range(1, len(P)) if np.linalg.norm(P[i, :2] - P[i - 1, :2]) > 1e-4]
        P, widths = P[keep], np.array(w_all)[keep]
        if len(P) < 2:
            continue
        sv = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1))]
        prof = lambda kk, sv=sv, widths=widths: (lambda s_: sk.WalkProfile((float(np.interp(s_, sv, widths)) / 2,) * 2, (sk.Edge("joined"), sk.Edge()), 0.0))
        try:
            made = sk.along_network(pool, hosts, prof, lv.name, name=f"walk{k}", level_z=z_fill, weld_xy=TOL_XY)
        except Exception as e:  # a run the walk cannot follow (a curb back folding on itself): left out, reported
            pool.step("walk_skipped", piece=f"walk{k}", why=str(e)[:200])
            continue
        walks += made
    return walks


def lot_pads(B, refs, foot):
    """The ground the street does not cover, as one region per material, disjoint: the layout's sidewalk and road
    leftovers as the layout classed them by their height against the curb (sidewalk before road: road never eats
    sidewalk), then its curb and concrete leftovers (a curb's scrap, a patch it called concrete from the camera's
    brightness) each joined to the side whose height it has: the street's nearest road and sidewalk vertices
    (refs) within 10 m, else the pad it borders most. No hand-drawn regions: the data decides."""
    from shapely.geometry import Point, Polygon

    empty = Polygon()
    taken, out, rep = foot, {}, {"reclassed": {"asphalt": 0, "slab": 0}}
    for look in ("slab", "asphalt"):
        if look in B.regions:
            g = B.regions[look].difference(taken)
            out[look] = out.get(look, empty).union(g)
            taken = taken.union(g)
    ref = {}
    for look in ("asphalt", "slab"):
        v = refs.get(look, np.zeros((0, 3)))
        ref[look] = (cKDTree_(v[:, :2]), v[:, 2]) if len(v) else None
    for look in ("curb", "concrete"):
        if look not in B.regions:
            continue
        rest = B.regions[look].difference(taken)
        for comp in getattr(rest, "geoms", [rest]):
            if comp.is_empty or comp.geom_type != "Polygon" or comp.area < 0.05:
                continue
            x0, y0, x1, y1 = comp.bounds
            gx, gy = np.meshgrid(np.linspace(x0, x1, 6), np.linspace(y0, y1, 6))
            S = np.c_[gx.ravel(), gy.ravel()]
            S = S[[comp.contains(Point(*q)) for q in S]]
            if not len(S):
                S = np.array(comp.representative_point().coords)
            z = B.z_at(S)
            votes = {"asphalt": 0, "slab": 0}
            for k in range(len(S)):
                best = None
                for side in ("asphalt", "slab"):
                    if ref[side] is None or not np.isfinite(z[k]):
                        continue
                    d, j = ref[side][0].query(S[k])
                    if d < 10.0 and (best is None or abs(z[k] - ref[side][1][j]) < best[1]):
                        best = (side, abs(z[k] - ref[side][1][j]))
                if best:
                    votes[best[0]] += 1
            if votes["asphalt"] or votes["slab"]:
                side = max(votes, key=votes.get)
            else:
                grown = comp.buffer(0.1)
                side = max(("asphalt", "slab"), key=lambda s_: grown.intersection(out.get(s_, empty)).area)
            out[side] = out.get(side, empty).union(comp)
            taken = taken.union(comp)
            rep["reclassed"][side] += 1
    return out, rep


def one_look_per_area(B, pads, walk_foot, road_foot):
    """Each connected stretch of lot ground is one surface of one look (a mosaic of walk and asphalt cells under one
    apron was the cell votes' noise): the look of what it borders most, the walk's back (sidewalk) or the road (asphalt);
    bordering neither, its largest look. Returns the pads and how many areas were made one."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    looks = [k for k in pads if not pads[k].is_empty]
    if not looks:
        return pads, 0
    every = unary_union([pads[k] for k in looks]).buffer(0)
    reach = max(B.kit_cell, 0.5)
    walk_edge, road_edge = walk_foot.buffer(reach).difference(walk_foot), road_foot.buffer(reach).difference(road_foot)
    out = {k: [] for k in set(looks) | {"slab", "asphalt"}}
    for comp in getattr(every, "geoms", [every]):
        if comp.is_empty or comp.geom_type != "Polygon":
            continue
        w, r = comp.intersection(walk_edge).area, comp.intersection(road_edge).area
        if w > 0 or r > 0:
            look = "slab" if w >= r else "asphalt"
        else:
            look = max(looks, key=lambda k: comp.intersection(pads[k]).area)
        out[look].append(comp)
    n = sum(len(v) for v in out.values())
    return {k: unary_union(v) if v else Polygon() for k, v in out.items()}, n


def walk_level_lots(B, pads, refs):
    """Lot asphalt standing at the sidewalk's height, not the road's (an under-building apron, a forecourt), is
    sidewalk: per kit-piece cell, the lidar's height against the nearest road and walk vertices' (within 10 m), the
    nearer wins. Returns the pads and the area moved."""
    from shapely.geometry import Point
    from shapely.ops import unary_union

    asphalt = pads.get("asphalt")
    if asphalt is None or asphalt.is_empty or refs.get("asphalt") is None or refs.get("slab") is None:
        return pads, 0.0
    tree = {k: (cKDTree_(refs[k][:, :2]), refs[k][:, 2]) for k in ("asphalt", "slab") if len(refs[k])}
    if len(tree) < 2:
        return pads, 0.0
    move = []
    for cell in grid_split(asphalt, max(B.kit_cell, 0.5)):
        q = np.array(cell.representative_point().coords)
        z = B.field.top(q)
        z = z if np.isfinite(z).all() else B.field.nearest(q)
        da, ja = tree["asphalt"][0].query(q[0])
        ds, js = tree["slab"][0].query(q[0])
        if ds < 10.0 and abs(z[0] - tree["slab"][1][js]) < abs(z[0] - tree["asphalt"][1][ja]):
            move.append(cell)
    if not move:
        return pads, 0.0
    # one cell's vote is noise (a checkerboard of walk and asphalt): the moved area keeps only what survives an
    # opening by a cell, then a closing by one, so a patch is walk or asphalt as a whole
    c = max(B.kit_cell, 0.5)
    moved = unary_union(move).buffer(-c, join_style=2).buffer(2 * c, join_style=2).buffer(-c, join_style=2).intersection(asphalt)
    if moved.is_empty:
        return pads, 0.0
    pads = dict(pads)
    pads["asphalt"] = asphalt.difference(moved)
    pads["slab"] = unary_union([pads.get("slab", moved.difference(moved)), moved])
    return pads, round(float(moved.area), 1)


def fill_holes(B, pads, foot):
    """No hole through the ground: every gap enclosed by the street, the pads and the dock platforms, and every gap
    between them narrower than two of the layout's kit pieces (under a dock's stairs, between a walk and a platform)
    becomes concrete pad. Returns the pads and the area filled."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    ground = unary_union([foot, *pads.values(), *B.platforms()]).buffer(0)
    r = B.kit_cell or 0.5
    closed = ground.buffer(r, join_style=2).buffer(-r, join_style=2)
    holes = [Polygon(ring) for g in getattr(closed, "geoms", [closed]) if g.geom_type == "Polygon" for ring in g.interiors]
    fill = unary_union([closed, *holes]).difference(ground).buffer(0)
    if fill.is_empty:
        return pads, 0.0
    pads = dict(pads)
    pads["concrete"] = unary_union([pads.get("concrete", Polygon()), fill])
    return pads, round(float(fill.area), 1)


def driven_asphalt_only(B, pads):
    """An off-street pad is asphalt only where vehicles use it: it touches a vehicle lane (within half a lane) or holds
    a parking spot. Any other pad the layout called asphalt (a dock floor, an apron, a strip between buildings, which
    the photos show as concrete) becomes concrete. Returns the pads and how many pieces moved."""
    from shapely.geometry import LineString, Point
    from shapely.ops import unary_union

    lanes = [LineString(l["xyz"][:, :2]).buffer(l["width"] / 2) for ls in B.streets_raw.values() for l in ls if len(l["xyz"]) >= 2]
    driven = unary_union(lanes + [Point(*s["xy"][:2]).buffer(1.5) for s in B.spots]) if (lanes or B.spots) else None
    asphalt = pads.get("asphalt")
    if asphalt is None or asphalt.is_empty or driven is None:
        return pads, 0
    keep, move = [], []
    for comp in getattr(asphalt, "geoms", [asphalt]):
        (keep if comp.intersects(driven) else move).append(comp)
    if move:
        pads = dict(pads)
        pads["asphalt"] = unary_union(keep) if keep else asphalt.difference(asphalt)
        pads["concrete"] = unary_union([pads.get("concrete", asphalt.difference(asphalt))] + move)
    return pads, len(move)


def cKDTree_(xy):
    from scipy.spatial import cKDTree

    return cKDTree(xy)


def is_road_key(key):
    """A profile point on the road (it sits the level's road drop under the lidar, and keeps its own heights)."""
    return key == "axis" or (isinstance(key, tuple) and (key[1] in ROAD_KEYS or str(key[1]).startswith("road_")))


def run_at_arc(runs, s):
    for r in runs:
        if s <= r["s1"] + 0.25:
            return r
    return runs[-1]


def fill_nan(z, x, default):
    ok = np.isfinite(z)
    if ok.sum() >= 2:
        return np.interp(x, x[ok], z[ok])
    return np.full(len(z), z[ok][0] if ok.any() else default)


def fill_nan_nearest(xy, z, ref_xy=None, ref_z=None):
    z = np.array(z, float)
    if ref_xy is None:
        ref_xy, ref_z = xy, z
    ok = np.isfinite(ref_z)
    bad = ~np.isfinite(z)
    if bad.any() and ok.any():
        from scipy.spatial import cKDTree

        _, j = cKDTree(ref_xy[ok]).query(xy[bad])
        z[bad] = ref_z[ok][j]
    return z


def tri_area2(t):
    t = np.asarray(t)
    return (t[1, 0] - t[0, 0]) * (t[2, 1] - t[0, 1]) - (t[2, 0] - t[0, 0]) * (t[1, 1] - t[0, 1])


def dedupe_ring(ring, eps=0.02):
    out = []
    for p in ring:
        if not out or np.linalg.norm(p[:2] - out[-1][:2]) > eps:
            out.append(p)
    if len(out) > 1 and np.linalg.norm(out[0][:2] - out[-1][:2]) <= eps:
        out.pop()
    return np.array(out)


def cdt(ring):
    """Constrained Delaunay triangles of a 3D ring (z from the ring's own vertices)."""
    from scipy.spatial import cKDTree

    tris = cdt_polygon(__import__("shapely.geometry", fromlist=["Polygon"]).Polygon(ring[:, :2]).buffer(0))
    if not len(tris):
        return []
    _, j = cKDTree(ring[:, :2]).query(tris.reshape(-1, 2))
    return list(np.c_[tris.reshape(-1, 2), ring[j, 2]].reshape(-1, 3, 3))


def cdt_polygon(poly):
    """(n, 3, 2) triangles covering a shapely polygon (or multipolygon)."""
    import shapely

    if poly.is_empty or poly.area < 0.05:
        return np.zeros((0, 3, 2))
    out = []
    for g in getattr(poly, "geoms", [poly]):
        if g.geom_type != "Polygon" or g.area < 0.05:
            continue
        tri = shapely.constrained_delaunay_triangles(g)
        for t in tri.geoms:
            c = np.array(t.exterior.coords)[:3]
            out.append(c)
    return np.array(out) if out else np.zeros((0, 3, 2))


def grid_split(region, cell):
    from shapely.geometry import box

    x0, y0, x1, y1 = region.bounds
    out = []
    for gx in np.arange(np.floor(x0 / cell) * cell, x1, cell):
        for gy in np.arange(np.floor(y0 / cell) * cell, y1, cell):
            part = region.intersection(box(gx, gy, gx + cell, gy + cell))
            for g in getattr(part, "geoms", [part]):
                if g.geom_type == "Polygon" and g.area > 0.05:
                    out.append(g)
    return out


def split_faces(m):
    pts = np.array(m["pts"])
    k = 0
    for c in m["counts"]:
        yield pts[k: k + c]
        k += c


def joint_line(sink, group, pts, surf):
    """A scored joint: thin quads along the line through pts, 6 mm over the strip under them."""
    pts = np.array(pts)
    n = 0
    for a, b in zip(pts[:-1], pts[1:]):
        d = b[:2] - a[:2]
        if np.linalg.norm(d) < 0.05:
            continue
        w = left(unit(d)) * JOINT_W / 2
        q = np.array([np.r_[a[:2] - w, a[2]], np.r_[b[:2] - w, b[2]], np.r_[b[:2] + w, b[2]], np.r_[a[:2] + w, a[2]]])
        if surf is not None:
            z = surf.top(q[:, :2], below=q[:, 2] + 0.05)
            q[:, 2] = np.where(np.isfinite(z), z, q[:, 2])
        q[:, 2] += 0.006
        sink.face(group, "joint", q, top=True)
        n += 1
    return 1 if n else 0


# ---------------------------------------------------------------------------------------------------- USD
LOOK_OF = {"cover": "cover", "asphalt": "asphalt", "gutter": "gutter", "curb": "curb", "slab": "slab", "joint": "joint", "well": "well", "ramp": "ramp",
           "lot_asphalt": "asphalt", "lot_slab": "slab", "lot_curb": "curb", "lot_concrete": "concrete", "paint_white": "paint_white", "paint_yellow": "paint_yellow", "warning": "warning"}


def safe(name):
    name = re.sub(r"[^A-Za-z0-9_]", "_", name)
    return name if re.match(r"[A-Za-z_]", name) else "s" + name


TEXTURE_SET = {"asphalt": "asphalt", "slab": "slab", "curb": "curb", "gutter": "curb", "concrete": "slab"}  # surface_sets.py


def textured_look(stage, path, look, rgb):
    """A kit look (layout_kit.look_text's network, built here): the surface set's detail map times the mesh's
    primvars:tint, its normal and roughness maps; st in the set's repeats (the strips' and lots' st are metres)."""
    from pxr import Gf, Sdf, UsdShade

    import layout_kit

    maps = layout_kit.shared_set(TEXTURE_SET[look])
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    uv = UsdShade.Shader.Define(stage, f"{path}/uv")
    uv.CreateIdAttr("UsdPrimvarReader_float2")
    uv.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
    uv_out = uv.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    tint = UsdShade.Shader.Define(stage, f"{path}/tint")
    tint.CreateIdAttr("UsdPrimvarReader_float3")
    tint.CreateInput("varname", Sdf.ValueTypeNames.String).Set("tint")
    tint.CreateInput("fallback", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(*map(float, rgb)))
    tint_out = tint.CreateOutput("result", Sdf.ValueTypeNames.Float3)

    def tex(key, file, raw):
        t = UsdShade.Shader.Define(stage, f"{path}/{key}")
        t.CreateIdAttr("UsdUVTexture")
        t.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(file))
        if raw:
            t.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
        t.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        t.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        t.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv_out)
        return t

    col = tex("color", maps["detail"], False)
    col.CreateInput("scale", Sdf.ValueTypeNames.Float4).ConnectToSource(tint_out)
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(col.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
    nrm = tex("normal", maps["normal"], True)
    nrm.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
    nrm.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
    sh.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(nrm.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
    rough = tex("roughness", maps["roughness"], True)
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(rough.CreateOutput("r", Sdf.ValueTypeNames.Float))
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    repeat_m = maps["tile_m"][0] * maps.get("grid", 1)
    return mat, 1.0 / repeat_m


def _material(stage, mp, level, look):
    """The level's material for a look (street_looks.LOOKS): flat colour, or textures (colour x the per-vertex
    variation; normal and roughness at high); returns (material, tile m, world_uv)."""
    from pxr import Gf, Sdf, UsdShade
    import street_looks as sl

    spec = sl.LOOKS[level].get(look) or sl.LOOKS["low"].get(look) or {"tint": (0.5, 0.5, 0.5)}
    tint = spec.get("tint") or sl.LOOKS["low"].get(look, {"tint": (0.5, 0.5, 0.5)})["tint"]
    mat = UsdShade.Material.Define(stage, mp)
    sh = UsdShade.Shader.Define(stage, f"{mp}/surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    f = spec.get("color")
    if f:
        uv = UsdShade.Shader.Define(stage, f"{mp}/uv")
        uv.CreateIdAttr("UsdPrimvarReader_float2")
        uv.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
        uvo = uv.CreateOutput("result", Sdf.ValueTypeNames.Float2)

        def tex(key, file, raw):
            t = UsdShade.Shader.Define(stage, f"{mp}/{key}")
            t.CreateIdAttr("UsdUVTexture")
            t.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(file))
            if raw:
                t.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
            t.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
            t.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
            t.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uvo)
            return t
        c = tex("color", f, False)
        if spec.get("alpha"):
            c.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*tint, 1.0))
            sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(c.CreateOutput("a", Sdf.ValueTypeNames.Float))
        else:
            vr = UsdShade.Shader.Define(stage, f"{mp}/variation")
            vr.CreateIdAttr("UsdPrimvarReader_float3")
            vr.CreateInput("varname", Sdf.ValueTypeNames.String).Set("variation")
            vr.CreateInput("fallback", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(1, 1, 1))
            c.CreateInput("scale", Sdf.ValueTypeNames.Float4).ConnectToSource(vr.CreateOutput("result", Sdf.ValueTypeNames.Float3))
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(c.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
        if spec.get("normal"):
            n = tex("normal", spec["normal"], True)
            n.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
            n.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
            sh.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(n.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
        if spec.get("roughness"):
            r = tex("roughness", spec["roughness"], True)
            sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(r.CreateOutput("r", Sdf.ValueTypeNames.Float))
        else:
            sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.75)
    else:
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*map(float, tint)))
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.85)
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat, float(spec.get("tile_m", 1.0)), bool(spec.get("world_uv"))


def write_usd(out: Path, B: Builder, levels: dict, doc: str):
    """levels: name -> (pool, sink). Each level under street/<level>/visual: one mesh per look of the welded street
    and sidewalk network (st along each strip, metres / the material's tile; asphalt in the plan's frame), the lots
    and decals (sink), the level's materials (street_looks); street/collision: the low level's ground as convex
    prisms (one per ground triangle seen from above) and the lots' prisms, for every level (physics walks one
    surface). The `lod` variant set shows one level; at every level the layout's ground is off."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt
    from world_builder import rk
    import street_looks as sl

    if out.exists():
        out.unlink()
    stage = Usd.Stage.CreateNew(str(out))
    stage.SetMetadata("metersPerUnit", 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = stage.OverridePrim(f"/{ROOT}")
    stage.SetDefaultPrim(root)
    stage.GetRootLayer().documentation = doc
    stage.OverridePrim(f"/{ROOT}/ground")
    base = f"/{ROOT}/ground/street"
    street = UsdGeom.Xform.Define(stage, base).GetPrim()
    counts = {}
    for level, (pool, sink) in levels.items():
        UsdGeom.Scope.Define(stage, f"{base}/{level}")
        UsdGeom.Scope.Define(stage, f"{base}/{level}/visual")
        UsdGeom.Scope.Define(stage, f"{base}/{level}/Looks")
        mats = {}

        def mat_for(look):
            name = LOOK_OF.get(look, look)
            if name not in mats:
                mats[name] = _material(stage, f"{base}/{level}/Looks/{safe(name)}", level, name)
            return mats[name]
        V = np.asarray(pool.V, float)
        by = {}
        for (a, b, c, lk), st in zip(pool.F, pool.ST):
            by.setdefault(lk, []).append(((a, b, c), st))
        for lk, faces in sorted(by.items()):
            mat, tile, world = mat_for(lk)
            P = np.array([V[q] for f, _ in faces for q in f], np.float32)
            st = np.array([V[q][:2] if world else s_ for f, st_ in faces for q, s_ in zip(f, st_)], np.float32) / tile
            _mesh_out(stage, f"{base}/{level}/visual/{safe(lk)}", P, st, mat, lk)
        for (group, look), m in sorted(sink.meshes.items()):
            mat, tile, _ = mat_for(look)
            P = np.array(m["pts"], np.float32)
            idx = []
            k = 0
            for c in m["counts"]:  # fan each face into triangles
                for t in range(1, c - 1):
                    idx += [k, k + t, k + t + 1]
                k += c
            P3 = P[idx]
            _mesh_out(stage, f"{base}/{level}/visual/{safe(group)}_{safe(look)}", P3, P3[:, :2] / tile, mat, look)
        counts[level] = {"triangles": len(pool.F) + sum(c - 2 for m in sink.meshes.values() for c in m["counts"])}
    # collision: the low level's ground (or the first level's)
    lowp, lows = levels.get("low") or next(iter(levels.values()))
    UsdGeom.Scope.Define(stage, f"{base}/collision")
    V = np.asarray(lowp.V, float)
    k = 0
    prisms = [V[[a, b, c]] for a, b, c, lk in lowp.F if not rk.is_overlay(lk)] + [np.asarray(t, float) for _, t in lows.colliders]
    for top in prisms:
        top = np.asarray(top, float)
        a2 = 0.5 * np.sum(top[:, 0] * np.roll(top[:, 1], -1) - np.roll(top[:, 0], -1) * top[:, 1])
        if abs(a2) < 1e-4:
            continue  # seen edge-on from above (a curb's face): its neighbours' prisms hold it
        if a2 < 0:
            top = top[::-1]
        n = len(top)
        bot = top.copy()
        bot[:, 2] = top[:, 2].min() - COLLIDER_DEPTH
        pts = np.r_[top, bot]
        faces = [list(range(n)), list(range(2 * n - 1, n - 1, -1))] + [[q, q + n, (q + 1) % n + n, (q + 1) % n] for q in range(n)]
        mesh = UsdGeom.Mesh.Define(stage, f"{base}/collision/c{k:05d}")
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts.astype(np.float32)))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray([len(f) for f in faces]))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray([v for f in faces for v in f]))
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        pv = UsdGeom.PrimvarsAPI(mesh)
        pv.CreatePrimvar("displayOpacity", Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.constant).Set(Vt.FloatArray([0.0]))
        mesh.GetPrim().SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["PhysicsCollisionAPI", "MjcCollisionAPI"]))
        k += 1
    for lv_ in counts:
        counts[lv_]["colliders"] = k
    vs = street.GetVariantSets().AddVariantSet("lod")
    for level in ("low", "medium", "high"):
        vs.AddVariant(level)
        vs.SetVariantSelection(level)
        with vs.GetVariantEditContext():
            for other in levels:
                if other != level:
                    stage.OverridePrim(f"{base}/{other}").SetActive(False)
    vs.SetVariantSelection("high")
    laid = stage.OverridePrim(f"/{ROOT}/ground/laid")
    lvs = laid.GetVariantSets().AddVariantSet("lod")
    for level in ("low", "medium", "high"):
        lvs.AddVariant(level)
        lvs.SetVariantSelection(level)
        with lvs.GetVariantEditContext():
            for name in ("ground", "fill", "collision_ground"):
                stage.OverridePrim(f"/{ROOT}/ground/laid/{name}").SetActive(False)
    del stage.GetRootLayer().GetPrimAtPath(f"/{ROOT}/ground/laid").variantSelections["lod"]
    stage.GetRootLayer().Save()
    return counts


def _mesh_out(stage, path, P, st, mat, look):
    from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt
    import street_looks as sl

    for k in range(3, path.count("/") + 1):
        parent = "/".join(path.split("/")[:k])
        if not stage.GetPrimAtPath(parent):
            UsdGeom.Scope.Define(stage, parent)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(P, np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * (len(P) // 3)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(list(range(len(P)))))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(False)
    lo, hi = P.min(0), P.max(0)
    mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, lo)), Gf.Vec3f(*map(float, hi))]))
    pv = UsdGeom.PrimvarsAPI(mesh)
    pv.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(st, np.float32)))
    var = sl.variation(P[:, :2].astype(float)).astype(np.float32)
    pv.CreatePrimvar("variation", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex).Set(Vt.Vec3fArray.FromNumpy(np.repeat(var[:, None], 3, 1)))
    p = mesh.GetPrim()
    p.CreateAttribute("mjc:contype", Sdf.ValueTypeNames.Int).Set(0)
    p.CreateAttribute("mjc:conaffinity", Sdf.ValueTypeNames.Int).Set(0)
    p.CreateAttribute("dimos:street:part", Sdf.ValueTypeNames.String).Set(look)
    UsdShade.MaterialBindingAPI.Apply(p).Bind(mat)


# ---------------------------------------------------------------------------------------------------- report
def layout_triangles(lay: Path):
    """Triangles the layout draws for the ground (its kit pieces, instances counted, and its fill)."""
    from pxr import Usd, UsdGeom

    st = Usd.Stage.Open(str(lay))
    root = st.GetDefaultPrim()
    vs = root.GetVariantSets().GetVariantSet("lod")
    if vs and "low" in vs.GetVariantNames():
        vs.SetVariantSelection("low")
    n = {}
    for scope in ("ground", "fill"):
        p = root.GetChild(scope)
        if not p:
            continue
        tot = 0
        for q in Usd.PrimRange(p, Usd.TraverseInstanceProxies()):
            if q.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(q).ComputeVisibility() != UsdGeom.Tokens.invisible:
                c = UsdGeom.Mesh(q).GetFaceVertexCountsAttr().Get() or []
                tot += int(sum(x - 2 for x in c))
        n[scope] = tot
    return n


def plot(B: Builder, sink: Sink, corners, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    fig, ax = plt.subplots(figsize=(16, 20))
    col = {"asphalt": "#4a4a4a", "gutter": "#b9b4a8", "curb": "#e0dccf", "slab": "#a9a59c", "joint": "#6b6860", "well": "#5a4630",
           "lot_asphalt": "#5a5a5a", "lot_slab": "#9a968c", "lot_curb": "#9a968c", "lot_concrete": "#8f9a8f"}
    for (g, look), m in sink.meshes.items():
        faces = [f[:, :2] for f in split_faces(m)]
        ax.add_collection(PolyCollection(faces, facecolors=col.get(look, "r"), edgecolors=("#00000030" if not look.startswith("lot") else "none"), linewidths=0.2))
    for name, st in B.S.items():
        xy = st["axis"].xy
        ax.plot(xy[:, 0], xy[:, 1], "y--", lw=0.8)
        ax.text(*xy[len(xy) // 2], name, color="y", fontsize=8)
    for n in B.nodes:
        ax.plot(*n["xy"], "o", mfc="none", mec="c", ms=10)
    for c in corners:
        if c["kind"] == "fillet":
            ax.add_patch(plt.Circle(c["O"], c["R"], fill=False, ec="m", lw=0.6, ls=":"))
            ax.text(*c["O"], f"R {c['R']:.1f}", color="m", fontsize=7)
    cls_col = {"rolled": "orange", "vertical": "red", "high": "purple", "flush": "cyan", "ramp": "lime"}
    for c in B.curbs:
        ax.plot(*c["at"], ".", ms=1.5, color=cls_col.get(c["class"], "k"))
    ax.autoscale()
    ax.set_aspect("equal")
    ax.set_title("street_builder: road, gutter, curb, sidewalk strips; junction patches; lots (the layout's leftover regions); measured curb points by class")
    fig.savefig(path, dpi=80, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sim_live", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--report", type=Path, help="DIR for network.json and network.png (default SIM_LIVE/verify/street_builder)")
    ap.add_argument("--layout", type=Path, help="a layout dir to build on in place of the live one (scene_ws.py gen layout: the staged layout, before it is published)")
    ap.add_argument("--levels", nargs="+", default=["low", "medium", "high"], choices=["low", "medium", "high"])
    args = ap.parse_args()
    root = args.sim_live.resolve()
    B = Builder(root, args.layout.resolve() if args.layout else None)
    high = Level("high")
    high.set_noise(B.field.noise, 0.0)
    from world_builder import rk

    levels, reports, tris, logs = {}, {}, {}, {}
    for name in args.levels:
        lv = Level(name)
        lv.set_noise(B.field.noise, high.tol_z)
        B.level = lv
        B.report = {"streets": {}, "nodes": [], "segments": [], "corners": []}
        pool, sink = rk.Pool(), Sink()
        build(B, pool, sink)
        bad = pool.open_inside()
        levels[name], reports[name], logs[name] = (pool, sink), B.report, pool.log
        tris[name] = len(pool.F) + sink.triangles()
        B.report["open_inside"] = [[np.round(pool.V[a_], 3).tolist(), np.round(pool.V[b_], 3).tolist()] for a_, b_ in bad]
        print(f"{name}: {tris[name]} triangles ({len(pool.F)} street and sidewalk, {sink.triangles()} lots and decals), {len(bad)} open edges inside")
    doc = (f"The street ground (street_builder.py on road_kit / sidewalk_kit): {len(B.S)} streets, {len(B.nodes)} junctions, {len(B.segs)} segments "
           f"swept and joined, sidewalks their own network on the curbs' backs, one pad per material off them, heights from the lidar; "
           f"triangles per level {tris}; the layout's ground is off at every level")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    counts = write_usd(args.out, B, levels, doc)
    from scene_assets import relative_assets

    # the textures it names (the material cache's) copied into the scene library, named relative to live/layers
    relative_assets(args.out, root / "live" / "library", root / "live" / "layers")
    rep = reports.get("high") or next(iter(reports.values()))
    rep["levels"] = {name: {**counts[name], "lots": reports[name].get("lots"), "open_inside": len(reports[name]["open_inside"]),
                            "sidewalks": reports[name].get("sidewalks")} for name in levels}
    rep["lidar_noise_m"] = {"median": round(B.field.noise[0], 4), "p90": round(B.field.noise[1], 4)}
    lay = B.layout_dir / "layout.usda"
    rep["layout_ground_triangles_low"] = layout_triangles(lay) if lay else {}
    rdir = args.report or root / "verify" / "street_builder"
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / "network.json").write_text(json.dumps(rep, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    for name, log in logs.items():
        with open(rdir / f"build_log_{name}.jsonl", "w") as fh:
            for step in log:
                fh.write(json.dumps(step, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")
    print(f"{args.out}: triangles per level {tris}")
    print(f"report: {rdir / 'network.json'}, {rdir / 'network.png'}")


if __name__ == "__main__":
    main()
