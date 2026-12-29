"""Raised platforms (loading docks), the ceiling over an open ground floor (an arcade, a covered dock), the pillars
under it, and the street walls opened under it, as solids fitted to the map instead of ground cells and wall slabs.

From map_points.npz on a 0.1 m raster:
- floor: the lowest ground point per cell (ground.npz's is_ground, which counts a dock's top as ground). Cells on a wall's face are barriers. Smooth floor (no 0.2 m step within 0.3 m) is
  split into regions; a region of 3 m2 or more that stands --min-step (0.4 m) or more over the floor just outside it
  on a third of its edge, is flat (plane residual 5 cm) and lies against a wall, is a raised platform. It is fitted as
  a rectangle: the plane by RANSAC, the minimum-area rectangle of its cells turned to the nearest wall's direction, its
  sides at the 1st/99th percentile of the cells, a side within 0.6 m of a parallel wall face moved onto it. It is a
  solid from the lowest ground around it to its top, so its face reaches the street.
- ceiling: per cell, the lowest point 2.4 m or more over the floor, kept when most of the cell's points up to 3 m over
  it sit within 0.35 m of it (a ceiling is a thin layer seen from below; a wall's points go all the way up) and the
  layer is flat around it. A region of 4 m2 or more is a 0.4 m slab, a rectangle fitted the same way.
- pillars: under a ceiling, a column of points from the floor to the ceiling (70% of its 0.25 m height bins) no wider
  than 1 m is a box from the floor to the ceiling.
- walls opened: a wall whose face runs along a ceiling's side is open under it where the lidar saw floor behind its
  face (the street's ground, or a dock's top) and saw through the face over head height (under 30% of its 0.25 m
  height bins from 2.2 m over that floor to the beam hit within 0.35 m of the face: a dock's face, a gate or a
  railing below is no wall); up to the beam (the lowest points
  on the face over the opening). A beam solid spans the opened stretches.

Writes <model>/dock/{docks.json, dock.usda, textures, overview.png}. docks.json is what the other steps read:
ground_model.py cuts the ground cells a platform covers ("platforms"), facade_model.py opens the walls ("open"
merged with facades_open.json), and a layout (recording2sim_layout) can lay the same platforms, ceilings and
openings. --scene adds dock.usda to an assembled scene.usda (copied beside it as dock/), under its ground scope.

usage: python dock.py <sim_build> <model> [--region x0 y0 x1 y1] [--scene scene.usda]
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np
from scipy import ndimage

parser = argparse.ArgumentParser()
parser.add_argument("sim_build", type=Path)
parser.add_argument("model", type=Path)
parser.add_argument("--region", type=float, nargs=4, metavar=("X0", "Y0", "X1", "Y1"), action="append",
                    help="only find platforms, ceilings and landings whose center is in one of these boxes (map m; repeatable)")
parser.add_argument("--res", type=float, default=0.1, help="raster cell (m)")
parser.add_argument("--min-step", type=float, default=0.4, help="how far a platform stands over the floor around it (m)")
parser.add_argument("--scene", type=Path, help="an assembled scene.usda to add the dock layer to")
args = parser.parse_args()

sys.path.insert(0, str(Path(__file__).parent))
from materials import lod_variants, material, srgb_to_linear, tinted_material  # noqa: E402
from object_names import find  # noqa: E402

SB, MODEL = args.sim_build, args.model
OUT = MODEL / "dock"
R = args.res

# ---------------------------------------------------------------- inputs
pts = np.load(SB / "map_points.npz")["xyz"].astype(np.float64)
walls = []
for f in json.loads((MODEL / "facades" / "index.json").read_text()):
    b = f["box"]
    p0, p1 = np.array(b["front0"]), np.array(b["front1"])
    n = np.array(b["normal"], float)
    p0, p1 = p0 + n * f.get("offset", 0.0), p1 + n * f.get("offset", 0.0)
    L = float(np.linalg.norm(p1 - p0))
    if L < 0.5:
        continue
    walls.append({"id": f["id"], "p0": p0, "p1": p1, "u": (p1 - p0) / L, "n": n, "L": L, "bottom": float(f["bottom"]), "top": float(f["top"])})

lo = pts[:, :2].min(0) - 1
hi = pts[:, :2].max(0) + 1
nx, ny = (np.ceil((hi - lo) / R)).astype(int)
ci = ((pts[:, 0] - lo[0]) / R).astype(int)
cj = ((pts[:, 1] - lo[1]) / R).astype(int)
flat_idx = ci * ny + cj
to_px = lambda xy: (np.asarray(xy) - lo) / R
center_of = lambda i, j: lo + (np.c_[i, j] + 0.5) * R

# floor: the lowest ground point per cell (two points at least); the lowest of all points is not the floor where the
# lidar saw no floor (under a ceiling's edge, a wall's top: a "floor" 5 m up)
gz = np.load(SB / "ground.npz")
is_ground = np.unpackbits(gz["is_ground"])[: int(gz["n_points"])].astype(bool)
gfi = flat_idx[is_ground]
order = np.lexsort((pts[is_ground, 2], gfi))
fi_sorted = gfi[order]
first = np.r_[True, fi_sorted[1:] != fi_sorted[:-1]]
count = np.bincount(gfi, minlength=nx * ny).reshape(nx, ny)
F = np.full(nx * ny, np.nan)
F[fi_sorted[first]] = pts[is_ground][order[first], 2]
F = F.reshape(nx, ny)
F[count < 2] = np.nan
valid = ~np.isnan(F)
print(f"raster {nx}x{ny} at {R} m, floor seen on {valid.mean():.0%}")

# walls' faces as barriers (0.2 m each side)
barrier = np.zeros((nx, ny), np.uint8)
for w in walls:
    q = np.array([w["p0"] - w["n"] * 0.2, w["p1"] - w["n"] * 0.2, w["p1"] + w["n"] * 0.2, w["p0"] + w["n"] * 0.2])
    cv2.fillPoly(barrier, [np.round(to_px(q)[:, ::-1]).astype(np.int32)], 1)
barrier = barrier.astype(bool)

# vehicles are not platforms
vehicle = np.zeros((nx, ny), np.uint8)
objs = json.loads((SB / "detect" / "objects.json").read_text())["objects"]
VEH = ("car", "suv", "van", "truck", "pickup", "bus", "box_truck", "vehicle", "pickup truck", "box truck", "minivan", "sedan")
for o in objs:
    if o.get("family") in VEH or o.get("label") in VEH:
        b = o["box"]
        d = np.array([np.cos(b.get("yaw", 0.0)), np.sin(b.get("yaw", 0.0))])
        e = np.array([-d[1], d[0]])
        c = np.array(b["center"][:2])
        hl, hw = b["size"][0] / 2 + 0.3, b["size"][1] / 2 + 0.3
        q = np.array([c - d * hl - e * hw, c + d * hl - e * hw, c + d * hl + e * hw, c - d * hl + e * hw])
        cv2.fillPoly(vehicle, [np.round(to_px(q)[:, ::-1]).astype(np.int32)], 1)
vehicle = vehicle.astype(bool)


def in_region(xy):
    if not args.region:
        return True
    return any(x0 <= xy[0] <= x1 and y0 <= xy[1] <= y1 for x0, y0, x1, y1 in args.region)


def nearest_wall_dir(xy, max_d=6.0):
    best, bd = None, max_d
    for w in walls:
        t = np.clip((xy - w["p0"]) @ w["u"], 0, w["L"])
        d = np.linalg.norm(w["p0"] + w["u"] * t - xy)
        if d < bd:
            best, bd = w, d
    return best


def fit_rect(mask, snap_to=None, pct=1.0, snap_deg=12.0):
    """A rectangle over a cell mask: (center, u, v, half_u, half_v, fill). u is turned to the nearest wall's direction
    when within snap_deg degrees; the sides sit at the pct/100-pct percentiles of the cells along u and v."""
    i, j = np.nonzero(mask)
    xy = center_of(i, j)
    (cx, cy), (w_, h_), ang = cv2.minAreaRect(xy.astype(np.float32))
    u = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
    wall = snap_to if snap_to is not None else nearest_wall_dir(np.array([cx, cy]))
    if wall is not None:
        for cand in (wall["u"], wall["n"]):
            if abs(u @ cand) > np.cos(np.radians(snap_deg)):
                u = cand if u @ cand > 0 else -cand
                break
    v = np.array([-u[1], u[0]])
    a, b = xy @ u, xy @ v
    a0, a1 = np.percentile(a, [pct, 100 - pct])
    b0, b1 = np.percentile(b, [pct, 100 - pct])
    a0, a1, b0, b1 = a0 - R / 2, a1 + R / 2, b0 - R / 2, b1 + R / 2
    fill = len(xy) * R * R / max((a1 - a0) * (b1 - b0), 1e-6)
    return {"u": u, "v": v, "a": [a0, a1], "b": [b0, b1], "fill": float(fill)}


def snap_sides(rect, reach=0.6):
    """Move each side of the rectangle onto a parallel wall face within `reach` m that overlaps it (overextending past
    the face by 5 cm, so nothing shows between)."""
    u, v = rect["u"], rect["v"]
    snapped = []
    for axis, span, along, other in (("a", rect["a"], u, rect["b"]), ("b", rect["b"], v, rect["a"])):
        perp = v if axis == "a" else u
        for k in (0, 1):
            best = None
            for w in walls:
                if abs(abs(w["n"] @ along) - 1) > 0.02:  # the face must be across this axis (parallel to the side)
                    continue
                c = np.array([w["p0"] @ along, w["p1"] @ along])
                if abs(c[0] - c[1]) > 0.3:
                    continue
                face = c.mean()
                o = sorted([w["p0"] @ perp, w["p1"] @ perp])
                overlap = min(o[1], other[1]) - max(o[0], other[0])
                if overlap < 0.5 * (other[1] - other[0]) and overlap < 2.0:
                    continue
                dist = abs(face - span[k])
                if dist < reach and (best is None or dist < best[0]):
                    best = (dist, face, w["id"])
            if best:
                out_dir = -1 if k == 0 else 1
                span[k] = best[1] + out_dir * 0.05
                snapped.append({"side": f"{axis}{k}", "wall": best[2], "moved_m": round(best[0], 2)})
    rect["snapped"] = snapped
    return rect


def corners(rect, grow=0.0):
    u, v, (a0, a1), (b0, b1) = rect["u"], rect["v"], rect["a"], rect["b"]
    return np.array([u * a + v * b for a, b in ((a0 - grow, b0 - grow), (a1 + grow, b0 - grow), (a1 + grow, b1 + grow), (a0 - grow, b1 + grow))])


def rect_mask(rect, grow=0.0):
    m = np.zeros((nx, ny), np.uint8)
    cv2.fillPoly(m, [np.round(to_px(corners(rect, grow))[:, ::-1]).astype(np.int32)], 1)
    return m.astype(bool)


def ransac_plane(xy, z, iters=200, tol=0.03, rng=np.random.default_rng(0)):
    best, best_in = None, None
    A = np.c_[xy, np.ones(len(xy))]
    for _ in range(iters):
        s = rng.choice(len(xy), 3, replace=False)
        try:
            p = np.linalg.solve(A[s], z[s])
        except np.linalg.LinAlgError:
            continue
        inl = np.abs(A @ p - z) < tol
        if best_in is None or inl.sum() > best_in.sum():
            best, best_in = p, inl
    p, *_ = np.linalg.lstsq(A[best_in], z[best_in], rcond=None)
    return p, best_in


# ---------------------------------------------------------------- raised platforms
_, (fi_, fj_) = ndimage.distance_transform_edt(~valid, return_indices=True)
F_filled = F[fi_, fj_]
# the lowest point is noisy (a stray return under the floor): a 5x5 median, on the seen cells only
F = np.where(valid, ndimage.median_filter(F_filled, 5), np.nan)
F_filled = ndimage.median_filter(F_filled, 5)
big = np.where(valid, F, -np.inf)
small = np.where(valid, F, np.inf)
step = (ndimage.maximum_filter(big, 3) - ndimage.minimum_filter(small, 3)) > 0.2
smooth = valid & ~step & ~barrier
n_c, lab = cv2.connectedComponents(smooth.astype(np.uint8), connectivity=8)
sizes = np.bincount(lab.ravel())
near_wall = cv2.dilate(barrier.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool)
why = lambda xy, msg: print(f"  not a platform at {np.round(xy, 1)}: {msg}") if args.region else None

platforms = []
for k in np.nonzero(sizes * R * R >= 3.0)[0]:
    if k == 0:
        continue
    comp = lab == k
    if sizes[k] * R * R > 600:  # a street, not a platform
        continue
    i, j = np.nonzero(comp)
    xy = center_of(i, j)
    if not in_region(xy.mean(0)) or not (comp & near_wall).any() or (comp & vehicle).mean() > 0.3:
        continue
    z = F[i, j]
    p, inl = ransac_plane(xy, z, tol=0.04)
    # a platform may follow the street's slope (vf20's dock falls 4% with the sidewalk beside it), never more than 8%
    if inl.mean() < 0.7 or np.hypot(p[0], p[1]) > 0.08:
        why(xy.mean(0), f"not flat (inliers {inl.mean():.0%}, slope {np.hypot(p[0], p[1]):.1%})")
        continue
    if np.hypot(p[0], p[1]) < 0.01:  # level: one height
        p = np.array([0.0, 0.0, float(np.median(z[inl]))])
    zc = float(xy.mean(0) @ p[:2] + p[2])
    ring = cv2.dilate(comp.astype(np.uint8), np.ones((13, 13), np.uint8)).astype(bool) & ~cv2.dilate(comp.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    ring &= valid & ~barrier
    if ring.sum() < 20:
        why(xy.mean(0), "no floor seen around it")
        continue
    ri_, rj_ = np.nonzero(ring)
    drop = (center_of(ri_, rj_) @ p[:2] + p[2]) - F[ring]  # against the platform's own plane
    # down on a third of its edge (the rest is walls, the stairs, a ramp); a terrace in a hillside is down on one side
    # and up on the other, so up on at most half
    if (drop >= args.min_step).mean() < 0.33 or (drop <= -0.3).mean() > 0.5:
        why(xy.mean(0), f"no step around it ({(drop >= args.min_step).mean():.0%} of its edge {args.min_step} m down, {(drop <= -0.3).mean():.0%} up)")
        continue
    ring_low = float(np.percentile(F[ring], 5))
    if not args.min_step <= zc - ring_low <= 1.8:
        why(xy.mean(0), f"{zc - ring_low:.2f} m over the floor around it: not a dock's height")
        continue
    rect = fit_rect(ndimage.binary_opening(comp, np.ones((3, 3))) if sizes[k] > 400 else comp)
    if rect["fill"] < 0.7:
        print(f"platform at {xy.mean(0).round(1)}: not a rectangle (fills {rect['fill']:.0%}), skipped")
        continue
    rect = snap_sides(rect)
    # a free side (not on a wall) lost its edge cells to the step mask and the 5x5 median: grow it back
    held = {x["side"] for x in rect["snapped"]}
    for axis in ("a", "b"):
        for k_, sign in ((0, -1), (1, 1)):
            if f"{axis}{k_}" not in held:
                rect[axis][k_] += sign * 0.15
    level = abs(p[0]) < 0.02 and abs(p[1]) < 0.02
    out_ring = rect_mask(rect, 0.6) & ~rect_mask(rect, 0.15) & valid
    ground = float(np.percentile(F[out_ring], 5)) if out_ring.any() else zc - 1.0
    platforms.append({"id": f"dock{len(platforms)}", "rect": rect, "top_z": round(zc, 3), "plane": [round(float(x), 5) for x in p],
                      "level": bool(level), "ground_z": round(ground, 3), "area_m2": round(float(sizes[k] * R * R), 1)})
print(f"platforms: {len(platforms)}" + "".join(f"\n  {d['id']} top {d['top_z']} m over ground {d['ground_z']} m, {np.ptp(d['rect']['a']):.1f} x {np.ptp(d['rect']['b']):.1f} m, fill {d['rect']['fill']:.0%}, snapped {d['rect']['snapped']}" for d in platforms))

# stairs from build_objects onto a platform: their top against the platform's
stairs_report = []
for f in sorted((MODEL / "objects").glob("obj*.json")):
    st = json.loads(f.read_text()).get("info", {}).get("stairs") or {}
    if "top_edge" not in st:
        continue
    edge = np.array(st["top_edge"]).mean(0)
    for d in platforms:
        m = rect_mask(d["rect"], 1.0)
        pi_ = np.floor(to_px(edge)).astype(int)
        if 0 <= pi_[0] < nx and 0 <= pi_[1] < ny and m[pi_[0], pi_[1]]:
            # a flight that climbs alongside the platform hugs its face: the side parallel to the climb, within 0.8 m
            # of the flight's near side, moves out to it (vf20: obj0142 runs up the dock's face)
            r_ = d["rect"]
            climb = np.array([np.cos(st["yaw"]), np.sin(st["yaw"])])
            ctr = np.array(st["center"])
            hugged = None
            for axis, ax in (("a", r_["u"]), ("b", r_["v"])):
                if abs(ax @ climb) > 0.2:
                    continue
                along = r_["v"] if axis == "a" else r_["u"]
                span = r_["b"] if axis == "a" else r_["a"]
                if not span[0] - 0.5 <= ctr @ along <= span[1] + 0.5:
                    continue
                acr = np.array([-climb[1], climb[0]])
                fl_corners = [ctr + climb * sr * st["run"] / 2 + acr * sw * st["width"] / 2 for sr in (-1, 1) for sw in (-1, 1)]
                for k_, sign in ((0, -1), (1, 1)):
                    # the gap to the flight's nearest corner (it may run a degree or two off the face): the side stops
                    # 2 cm short of it, never in the flight (it overlapped obj0142's bottom steps by 8 cm)
                    gap = min(sign * (q @ ax - r_[axis][k_]) for q in fl_corners)
                    if 0 < gap < 0.8:
                        r_[axis][k_] += sign * (gap - 0.02)
                        hugged = round(gap, 2)
            at = float(edge @ np.array(d["plane"][:2]) + d["plane"][2])
            stairs_report.append({"stairs": f.stem, "platform": d["id"], "stairs_top_z": st["top_z"], "platform_top_z": round(at, 3),
                                  "off_m": round(at - st["top_z"], 3), "side_moved_to_stairs_m": hugged})
# a platform is level unless what stands on it says otherwise: its top is one height (the median of its points)
# unless the points slope clearly (over 2%) AND the things that must sit flush on it (the top steps of the stairs
# onto it, the sills of the doors on its edge) lie on the sloped plane better than on a level top. vf20's dock falls
# 5.5% in the map, as the arcade's ceiling over it (5.4%) and the street beside it do: the map is tilted there, and
# obj0142's top step (1.81 m) and the far roll-ups' sills (2.25 m) both sit on the plane within 5 mm, 0.44 m apart
for d in platforms:
    anchors = []
    grown = rect_mask(d["rect"], 0.8)
    for f in sorted((MODEL / "objects").glob("obj*.json")):
        o_ = json.loads(f.read_text())
        st_ = o_.get("info", {}).get("stairs") or {}
        if "top_edge" in st_:
            q = np.array(st_["top_edge"]).mean(0)
            z_ = float(st_["top_z"])
        elif o_.get("build") in ("door", "garage_door"):
            q, z_ = np.array(o_["pose"][:2]), float(o_["pose"][2])
        else:
            continue
        pi_ = np.floor(to_px(q)).astype(int)
        if 0 <= pi_[0] < nx and 0 <= pi_[1] < ny and grown[pi_[0], pi_[1]] and abs(z_ - (q @ np.array(d["plane"][:2]) + d["plane"][2])) < 0.5:
            anchors.append((f.stem, q, z_))
    slope = float(np.hypot(*d["plane"][:2]))
    level_z = float(np.median([a[2] for a in anchors])) if anchors else d["top_z"]
    on_plane = [abs(z_ - (q @ np.array(d["plane"][:2]) + d["plane"][2])) for _, q, z_ in anchors]
    on_level = [abs(z_ - level_z) for _, q, z_ in anchors]
    keep_slope = slope > 0.02 and (len(anchors) < 2 or np.mean(on_plane) < np.mean(on_level))
    if not keep_slope:
        d["plane"] = [0.0, 0.0, round(level_z if anchors else d["top_z"], 3)]
        d["top_z"] = d["plane"][2]
    d["level"] = not keep_slope
    d["level_basis"] = ("sloped: " if keep_slope else "level: ") + (
        ", ".join(f"{n} at {z_:.2f} m ({dp * 100:.0f} cm off the plane, {dl * 100:.0f} cm off level)" for (n, _, z_), dp, dl in zip(anchors, on_plane, on_level))
        or f"no stairs or doors on it; the points slope {slope:.1%}")
    print(f"  {d['id']} {d['level_basis']}")
# a top decided from the photos (relations.py apply writes {"id": "dock0", "plane": [a, b, c]} to placement.jsonl) wins
decided = {d_["id"]: d_ for d_ in map(json.loads, filter(str.strip, (MODEL / "placement.jsonl").read_text().splitlines()))} if (MODEL / "placement.jsonl").exists() else {}
for d in platforms:
    if "plane" in decided.get(d["id"], {}):
        d["plane"] = [float(x) for x in decided[d["id"]]["plane"]]
        center = d["rect"]["u"] * np.mean(d["rect"]["a"]) + d["rect"]["v"] * np.mean(d["rect"]["b"])
        d["top_z"] = round(float(np.array(d["plane"][:2]) @ center + d["plane"][2]), 3)
        d["level"] = bool(np.hypot(*d["plane"][:2]) < 0.02)
        d["level_basis"] = "decided: " + decided[d["id"]].get("relations", decided[d["id"]].get("why", ""))
        print(f"  {d['id']} {d['level_basis']}")

for s in stairs_report:
    print(f"  stairs {s['stairs']} -> {s['platform']}: top step {s['stairs_top_z']} m, platform {s['platform_top_z']} m ({s['off_m']:+.2f} m)"
          + (f"; its side moved {s['side_moved_to_stairs_m']} m out to the flight" if s["side_moved_to_stairs_m"] else ""))

def stairs_geometry(obj):
    """A flight's top edge (2 xy), top z, climb direction, run and rise: from info.stairs' top_edge/top_z when
    build_objects measured the treads, else from its box (center, yaw = climb, run, width) on its pose z (the foot)."""
    st = obj.get("info", {}).get("stairs") or {}
    if obj.get("build") != "stairs" or not st:
        return None
    climb = np.array([np.cos(st["yaw"]), np.sin(st["yaw"])])
    if "top_edge" in st:
        e0, e1 = np.array(st["top_edge"], float)
        top_z = float(st["top_z"])
    else:
        across = np.array([-climb[1], climb[0]])
        mid = np.array(st["center"], float) + climb * (st["run"] / 2 - st.get("landing", 0.0))
        e0, e1 = mid - across * st["width"] / 2, mid + across * st["width"] / 2
        top_z = float(obj["pose"][2]) + float(st["rise"])
    return {"e0": e0, "e1": e1, "top_z": top_z, "climb": climb, "run": float(st["run"]), "rise": float(st["rise"])}


# ---------------------------------------------------------------- landings at the top of each flight
# A flight leads somewhere walkable: beyond its top edge the map's points say what is there. Flat points at the top
# step's height (within 6 cm), across the flight's width, from the top edge on without a gap over 0.3 m and at least
# 0.6 m deep, are a landing (a dock's top, a steel landing): a slab is fitted to them, out to a wall when one stands
# within 0.4 m past them, its sides out to a platform beside it within 0.6 m. Already on a platform: nothing to add.
# A decision ("landing": {"depth": m}, {"to": "wall"}: out to the wall ahead, or "landing": "none", "why": ...) in
# decisions.jsonl overrides the points; with no points and no decision nothing is added, and walkable_check.py lists
# the flight to be decided from its photos. A steel flight's landing is a steel deck on posts; any other is solid
# concrete from the ground up (a dock's top, a stoop), so it reads as a platform, not a table.
decisions = {}
for dp in (MODEL / "decisions.jsonl", MODEL / "decisions_extra.jsonl"):
    if dp.exists():
        for line in dp.read_text().splitlines():
            if line.strip():
                d_ = json.loads(line)
                decisions[d_.get("id")] = d_
landings = []
for f in sorted((MODEL / "objects").glob("obj*.json")):
    obj = json.loads(f.read_text())
    g = stairs_geometry(obj)
    if g is None:
        continue
    e0, e1, climb, tz = g["e0"], g["e1"], g["climb"], g["top_z"]
    mid = (e0 + e1) / 2  # every flight, map-wide: where each leads is checked (--region limits platforms and ceilings)
    across = (e1 - e0) / max(np.linalg.norm(e1 - e0), 1e-6)
    half_w = np.linalg.norm(e1 - e0) / 2
    dec = decisions.get(f.stem, {}).get("landing")
    rel_ = pts[:, :2] - mid
    t_, w_ = rel_ @ climb, rel_ @ across
    box = (t_ > -0.1) & (t_ < 3.0) & (np.abs(w_) < half_w + 0.6)
    t_, w_, z_ = t_[box], w_[box], pts[box, 2]
    # a wall ahead: points standing 0.3-2 m over the top, across the flight's width
    tall = (np.abs(w_) < half_w) & (z_ > tz + 0.3) & (z_ < tz + 2.0) & (t_ > 0.2)
    wall_t = float(np.percentile(t_[tall], 5)) if tall.sum() > 50 else None
    flat = (np.abs(w_) < half_w) & (np.abs(z_ - tz) < 0.06)
    depth, why = 0.0, ""
    if flat.sum() >= 20:
        bins = np.zeros(31, bool)
        bins[np.clip((t_[flat] / 0.1).astype(int), 0, 30)] = True
        k_, gap = 0, 0
        while k_ < 31 and gap <= 3:
            gap = 0 if bins[k_] else gap + 1
            k_ += 1
        depth = (k_ - gap) * 0.1
    on_platform = False
    for d in platforms:
        u, cc = d["rect"]["u"], corners(d["rect"]).mean(0)
        v = np.array([-u[1], u[0]])
        probe = mid + climb * 0.5
        if abs((probe - cc) @ u) <= np.ptp(d["rect"]["a"]) / 2 and abs((probe - cc) @ v) <= np.ptp(d["rect"]["b"]) / 2:
            on_platform = True
    if on_platform:
        why = "the top lands on a platform"
        depth = 0.0
    elif isinstance(dec, dict) and dec.get("to") == "wall" and wall_t is not None:
        depth, why = wall_t + 0.05, "decided: out to the wall ahead"
    elif isinstance(dec, dict) and "depth" in dec:
        depth, why = float(dec["depth"]), "decided"
    elif dec == "none":
        depth, why = 0.0, "decided none: " + decisions[f.stem].get("why", "")
    elif depth >= 0.6:
        why = f"flat points at the top step's height {depth:.1f} m deep"
        if wall_t is not None and wall_t < depth + 0.4:
            depth, why = wall_t + 0.05, why + ", out to the wall"
    else:
        why, depth = "no flat points beyond the top: decide from its photos", 0.0
    rec = {"stairs": f.stem, "top_z": tz, "depth": round(depth, 2), "why": why, "wall_ahead_m": None if wall_t is None else round(wall_t, 2)}
    if depth > 0:
        lo_w, hi_w = -half_w, half_w
        # out to a platform beside it
        for d in platforms:
            for side, sign in ((0, -1), (1, 1)):
                edge_pt = mid + across * (sign * half_w) + climb * depth / 2
                for step_ in np.arange(0.05, 0.65, 0.05):
                    q = edge_pt + across * sign * step_
                    u, cc = d["rect"]["u"], corners(d["rect"]).mean(0)
                    v = np.array([-u[1], u[0]])
                    if abs((q - cc) @ u) <= np.ptp(d["rect"]["a"]) / 2 and abs((q - cc) @ v) <= np.ptp(d["rect"]["b"]) / 2:
                        if sign < 0:
                            lo_w = min(lo_w, -half_w - step_)
                        else:
                            hi_w = max(hi_w, half_w + step_)
                        break
        cr = np.array([mid + across * lo_w, mid + across * hi_w, mid + across * hi_w + climb * depth, mid + across * lo_w + climb * depth])
        fz = [float(F_filled[tuple(np.floor(to_px(q)).astype(int))]) for q in cr]
        rec.update({"corners": [[round(float(x), 3) for x in q] for q in cr], "ground_z": round(min(fz), 3),
                    "rgb": obj.get("decision", {}).get("rgb", [140, 145, 150])})
        if obj.get("decision", {}).get("material") != "steel":
            rec["look"] = "concrete"
    landings.append(rec)
print(f"landings: {sum(l['depth'] > 0 for l in landings)} of {len(landings)} flights" + "".join(f"\n  {l['stairs']}: {l['depth']} m ({l['why']})" for l in landings))

# ---------------------------------------------------------------- ceilings
rel = pts[:, 2] - F_filled[ci.clip(0, nx - 1), cj.clip(0, ny - 1)]
band = rel >= 2.4
bi = flat_idx[band]
bz = pts[band, 2]
o2 = np.lexsort((bz, bi))
bi_s, bz_s = bi[o2], bz[o2]
firstb = np.r_[True, bi_s[1:] != bi_s[:-1]]
C = np.full(nx * ny, np.nan)
C[bi_s[firstb]] = bz_s[firstb]
starts = np.nonzero(firstb)[0]
cell_low = np.repeat(bz_s[firstb], np.diff(np.r_[starts, len(bz_s)]))
near_n = np.bincount(bi_s[bz_s - cell_low < 0.35], minlength=nx * ny)
all_n = np.bincount(bi_s[bz_s - cell_low < 3.0], minlength=nx * ny)
C = C.reshape(nx, ny)
layer = (near_n >= 2).reshape(nx, ny) & ((near_n / np.maximum(all_n, 1)) >= 0.6).reshape(nx, ny)
Cl = np.where(layer, C, np.nan)
w_ = layer.astype(np.float32)
m1 = cv2.boxFilter(np.nan_to_num(Cl).astype(np.float32), -1, (5, 5), normalize=False)
m2 = cv2.boxFilter((np.nan_to_num(Cl) ** 2).astype(np.float32), -1, (5, 5), normalize=False)
cnt = cv2.boxFilter(w_, -1, (5, 5), normalize=False)
sd = np.sqrt(np.maximum(m2 / np.maximum(cnt, 1) - (m1 / np.maximum(cnt, 1)) ** 2, 0))
ceil_px = layer & (cnt >= 8) & (sd < 0.2)
ceil_px = cv2.morphologyEx(ceil_px.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
ceil_px = cv2.morphologyEx(ceil_px, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)).astype(bool)
n_k, lab_k = cv2.connectedComponents(ceil_px.astype(np.uint8), connectivity=8)
ksz = np.bincount(lab_k.ravel())
ceilings = []
for k in range(1, n_k):
    if ksz[k] * R * R < 4.0:
        continue
    comp = lab_k == k
    i, j = np.nonzero(comp & layer)
    if len(i) < 50:
        continue
    xy = center_of(i, j)
    if not in_region(xy.mean(0)):
        continue
    rect = fit_rect(comp, pct=0.5)
    if rect["fill"] < 0.6:
        print(f"ceiling at {xy.mean(0).round(1)}: not a rectangle (fills {rect['fill']:.0%}), skipped")
        continue
    rect = snap_sides(rect, reach=0.8)
    zs = C[i, j]
    # a ceiling is flat but, like a platform, may lie in the map's tilt (vf20's arcade falls 5.4% with its dock)
    cp, cin = ransac_plane(xy, zs, tol=0.08)
    if np.hypot(cp[0], cp[1]) < 0.01:
        cp = np.array([0.0, 0.0, float(np.median(zs))])
    ceilings.append({"id": f"ceiling{len(ceilings)}", "rect": rect, "_cells": comp, "z": round(float(np.median(zs)), 3), "plane": [round(float(x), 5) for x in cp],
                     "floor_z": round(float(np.percentile(F_filled[i, j], 10)), 3), "area_m2": round(float(ksz[k] * R * R), 1)})
print(f"ceilings: {len(ceilings)}" + "".join(f"\n  {c['id']} underside {c['z']} m, {np.ptp(c['rect']['a']):.1f} x {np.ptp(c['rect']['b']):.1f} m, fill {c['rect']['fill']:.0%}, snapped {c['rect']['snapped']}" for c in ceilings))

# ---------------------------------------------------------------- pillars under each ceiling
import vehicle_space  # noqa: E402
VEHICLES = vehicle_space.load_for(SB, MODEL / "objects")
pillars = []
for c in ceilings:
    region = rect_mask(c["rect"], 0.8)
    sel = region[ci.clip(0, nx - 1), cj.clip(0, ny - 1)]
    z_lo = F_filled[ci[sel], cj[sel]] + 0.3
    z_hi = c["z"] - 0.3
    ok = (pts[sel, 2] > z_lo) & (pts[sel, 2] < z_hi)
    nb = max(int((z_hi - np.median(z_lo)) / 0.25), 1)
    hb = ((pts[sel, 2][ok] - z_lo[ok]) / 0.25).astype(int).clip(0, nb - 1)
    key = np.unique(flat_idx[sel][ok] * nb + hb)
    bins = np.bincount(key // nb, minlength=nx * ny).reshape(nx, ny)
    col0 = (bins >= 0.7 * nb) & region
    col = cv2.dilate(col0.astype(np.uint8), np.ones((5, 5), np.uint8))  # a pillar's faces seen apart are one pillar
    n_p, lab_p = cv2.connectedComponents(col, connectivity=8)
    for k in range(1, n_p):
        comp = lab_p == k
        (cx, cy), (a_, b_), _ = cv2.minAreaRect(center_of(*np.nonzero(comp)).astype(np.float32))
        if max(a_, b_) > 1.4 or min(a_, b_) < 0.55:  # 1.0 m / 0.15 m after the dilation's 2 cells each side
            continue
        # its footprint: the column cells themselves (the dilation only joined them), less a cell each side: a face's
        # points (and their noise) spill into the cells outside it (vf20's corner pillar came out 0.8 m for 0.6); a
        # square's min-area rectangle has no meaningful angle: a pillar always stands square to the nearest wall
        rect = fit_rect(comp & col0, pct=0.0, snap_deg=45.0)
        rect["a"] = [rect["a"][0] + R, rect["a"][1] - R]
        rect["b"] = [rect["b"][0] + R, rect["b"][1] - R]
        if min(np.ptp(rect["a"]), np.ptp(rect["b"])) < 0.15:
            continue
        i, j = np.nonzero(comp)
        pz1 = float(corners(rect).mean(0) @ np.array(c["plane"][:2]) + c["plane"][2])
        pz0 = float(F_filled[i, j].min()) - 0.1
        # a column of points inside a recorded vehicle is the vehicle's own side (a parked truck), not a pillar
        if hit := vehicle_space.footprint_hits(corners(rect), pz0, pz1, VEHICLES):
            print(f"  not a pillar: the column at {np.mean(corners(rect), 0).round(2)} is inside {', '.join(hit)}")
            continue
        pillars.append({"id": f"pillar{len(pillars)}", "ceiling": c["id"], "rect": rect, "z0": round(float(F_filled[i, j].min()) - 0.1, 3), "z1": round(pz1, 3)})
print(f"pillars: {len(pillars)}" + "".join(f"\n  {p['id']} at {np.mean(corners(p['rect']), 0).round(2)}, {np.ptp(p['rect']['a']):.2f} x {np.ptp(p['rect']['b']):.2f} m" for p in pillars))

# ---------------------------------------------------------------- walls open under a ceiling
opened, beams = {}, []
for c in ceilings:
    cr = corners(c["rect"])
    for w in walls:
        if abs(w["u"] @ c["rect"]["u"]) < 0.98 and abs(w["u"] @ c["rect"]["v"]) < 0.98:
            continue
        d_c = (cr - w["p0"]) @ w["n"]
        s_c = (cr - w["p0"]) @ w["u"]
        # the face runs along a side of the ceiling (within 1 m), not across its middle or far from it
        if not (np.min(np.abs(d_c)) < 1.0 and d_c.min() < 0.5):
            continue
        s0, s1 = max(s_c.min(), 0.0), min(s_c.max(), w["L"])
        if s1 - s0 < 1.0:
            continue
        rel_p = pts[:, :2] - w["p0"]
        s_p, d_p = rel_p @ w["u"], rel_p @ w["n"]
        near = (s_p > s0) & (s_p < s1) & (d_p > -4.0) & (d_p < 0.35)
        s_p, d_p, z_p, g_p = s_p[near], d_p[near], pts[near, 2], is_ground[near]
        on = np.abs(d_p) < 0.35
        behind = d_p < -0.5
        cz = lambda q: np.atleast_2d(q) @ np.array(c["plane"][:2]) + c["plane"][2]
        # the beam's underside under the ceiling's plane (its hang below it), at each point along the face
        face_rel = z_p[on] - cz(w["p0"] + np.outer(s_p[on], w["u"]))
        hang_m = 0.0
        hang = face_rel[(face_rel > -1.5) & (face_rel < 0.3)]
        if len(hang) > 50:
            hang_m = -float(np.percentile(hang, 5))
        top_open = float(cz(w["p0"] + w["u"] * (s0 + s1) / 2)[0]) - hang_m
        edges = np.arange(s0, s1 + 1e-6, 0.25)
        is_open = np.zeros(len(edges) - 1, bool)
        for e in range(len(edges) - 1):
            in_bin = on & (s_p >= edges[e]) & (s_p < edges[e + 1])
            mid = w["p0"] + w["u"] * (edges[e] + 0.125)
            pi_ = np.floor(to_px(mid)).astype(int)
            fz = F_filled[pi_[0], pi_[1]] if 0 <= pi_[0] < nx and 0 <= pi_[1] < ny else np.nan
            # floor behind the face: the street's ground going on, or a dock's top up to 1.8 m over it
            fb = behind & g_p & (s_p >= edges[e]) & (s_p < edges[e + 1]) & (z_p > fz - 0.3) & (z_p < fz + 1.8)
            floor_behind = int(fb.sum())
            if floor_behind < 3:
                continue
            # the face is judged over head height above that floor: a dock's face, a railing or a gate under it is not
            # a wall (the dock is its own solid)
            zb = np.arange(max(fz, float(np.median(z_p[fb]))) + 2.2, float(cz(mid)[0]) - hang_m - 0.3, 0.25)
            if len(zb) < 2:
                continue
            hits = np.unique(((z_p[in_bin] - zb[0]) / 0.25).astype(int))
            frac = np.sum((hits >= 0) & (hits < len(zb))) / len(zb)
            is_open[e] = frac < 0.3
            if os.environ.get("DOCK_DEBUG"):
                print(f"    {w['id']} s {edges[e]:.2f} floor {fz:.2f} face hits {frac:.0%} floor behind {floor_behind}")
        # pillars (modelled on their own) and runs under 1 m do not split an opening
        runs, e = [], 0
        while e < len(is_open):
            if is_open[e]:
                f_ = e
                while f_ < len(is_open) and is_open[f_]:
                    f_ += 1
                runs.append([edges[e], edges[f_]])
                e = f_
            else:
                e += 1
        merged = []
        for r_ in runs:
            if merged and r_[0] - merged[-1][1] <= 1.0:
                merged[-1][1] = r_[1]
            else:
                merged.append(r_)
        merged = [r_ for r_ in merged if r_[1] - r_[0] >= 1.0]
        if not merged:
            continue
        fid = f"f{w['id']:03d}" if isinstance(w["id"], int) else str(w["id"])
        for a0, a1 in merged:
            q0, q1 = w["p0"] + w["u"] * (a0 - 0.3), w["p0"] + w["u"] * (a1 + 0.3)
            under = cz(np.array([q0, q1])) - hang_m  # the beam's sloped underside at its two ends
            # the wall over the opening starts at its highest point; the beam reaches up to it, so nothing shows between
            top_open = float(under.max())
            opened.setdefault(fid, []).append([round(a0, 2), round(a1, 2), round(top_open - w["bottom"], 2)])
            beams.append({"wall": fid, "ceiling": c["id"], "p0": q0.tolist(), "p1": q1.tolist(), "n": w["n"].tolist(),
                          "z0": [round(float(x), 3) for x in under], "z1": round(max(float(cz(np.array([q0, q1])).max()) + 0.4, top_open + 0.05), 3)})
        print(f"  {fid} open under {c['id']}: " + ", ".join(f"{a0:.1f}-{a1:.1f} m" for a0, a1 in merged) + f" up to {top_open:.2f} m")

# ---------------------------------------------------------------- doorways: a door is an opening into the building
# Every door and roll-up door (build_objects' panels on a facade) gets its opening cut into the facade's slab (its
# width, from the slab's bottom to the door's top: a person door at least 2.1 m) and a standable floor at its sill
# behind it, through the slab and 1.5 m in, from the ground in front up (so under a roll-up on a dock's ledge it is
# the ledge). The panel stays, set 12 cm into the opening, a closed door; one shorter than the opening is stretched
# to it. A landing decided as a recess ({"depth": m, "recess": true}: a flight that runs into a wall, vf23's obj0144)
# opens its wall the same way over the landing's width, 2.2 m over its top. Map-wide: every door is checked.
from pxr import Usd as _Usd, UsdGeom as _UsdGeom  # noqa: E402

THICK = 0.4  # the facade slab behind its street face (facade_model --thickness)
FLOOR_IN = 1.5  # a doorway's floor reaches this far in behind the slab
wall_of = {(f"f{w['id']:03d}" if isinstance(w["id"], int) else str(w["id"])): w for w in walls}
_bbox = _UsdGeom.BBoxCache(_Usd.TimeCode.Default(), [_UsdGeom.Tokens.default_, _UsdGeom.Tokens.render, _UsdGeom.Tokens.proxy])
def local_grad(xy):
    """The local frame's tilt at xy, as the height gradient (dz/dx, dz/dy) of what is level there: the ceiling over it
    (within 1 m of its footprint), else the platform it is on or beside, else none. The map is tilted ~3.3 degrees
    at vf20's dock (the ceiling, the dock and the street all fall 5.4%); things built level there (door sills, landing
    decks, the ledge under a roll-up) follow that frame, so they sit flush along their whole width."""
    for group in (ceilings, platforms):
        for x in group:
            r_ = x["rect"]
            c_ = corners(r_).mean(0)
            if abs((xy - c_) @ r_["u"]) <= np.ptp(r_["a"]) / 2 + 1.0 and abs((xy - c_) @ r_["v"]) <= np.ptp(r_["b"]) / 2 + 1.0:
                return np.array(x["plane"][:2], float)
    return np.zeros(2)


def measured_recess(w, s_lo, s_hi, z_lo, z_hi, reach):
    """Where the lidar's wall stands set back behind the face between s_lo and s_hi (points z_lo..z_hi, up to `reach`
    behind the face): each R column's median depth, split in two levels (the face, the recess); a recess when the
    levels are further apart than two of the columns' own scatters and the slab. (s0, s1, depth behind the face) or None."""
    rel_ = pts[:, :2] - w["p0"]
    s_, d_ = rel_ @ w["u"], rel_ @ w["n"]
    m = (s_ >= s_lo) & (s_ < s_hi) & (pts[:, 2] > z_lo) & (pts[:, 2] < z_hi) & (d_ > -reach) & (d_ < THICK)
    col = ((s_[m] - s_lo) / R).astype(int)
    cols = [(k, d_[m][col == k]) for k in np.unique(col) if (col == k).sum() >= 5]
    if len(cols) < 3:
        return None
    med = np.array([np.median(x) for _, x in cols])
    spread = float(np.median([1.4826 * np.median(np.abs(x - np.median(x))) for _, x in cols]))
    face_l, back_l = med.max(), med.min()
    for _ in range(10):  # two-means on the columns' depths
        deep = np.abs(med - back_l) < np.abs(med - face_l)
        if deep.all() or not deep.any():
            return None
        face_l, back_l = float(np.median(med[~deep])), float(np.median(med[deep]))
    if face_l - back_l < max(2 * spread, THICK):  # set back within the slab: the bay's own face, not a recess
        return None
    ks = np.array([k for k, _ in cols])[deep]
    return s_lo + ks.min() * R, s_lo + (ks.max() + 1) * R, float(-back_l)


doorways, doorway_spans = [], {}
for f in sorted((MODEL / "objects").glob("obj*.json")):
    o_ = json.loads(f.read_text())
    if o_.get("build") not in ("door", "garage_door"):
        continue
    if decisions.get(f.stem, {}).get("doorway") == "none":  # decided from its photos: not a way in (a grille on a base)
        continue
    fid = o_.get("info", {}).get("facade")
    fid = f"f{fid:03d}" if isinstance(fid, int) else fid
    w = wall_of.get(fid)
    if w is None:
        continue
    _stage = _Usd.Stage.Open(str(f.with_suffix(".usda")))  # held: a stage dropped mid-call expires its prims
    rng = _bbox.ComputeLocalBound(_stage.GetDefaultPrim()).ComputeAlignedRange()
    lo_, hi_ = np.array(rng.GetMin()), np.array(rng.GetMax())
    xy4 = np.array([[lo_[0], lo_[1]], [hi_[0], lo_[1]], [hi_[0], hi_[1]], [lo_[0], hi_[1]]])
    sv = (xy4 - w["p0"]) @ w["u"]
    s0, s1 = float(sv.min()), float(sv.max())
    sill, height = float(lo_[2]), float(hi_[2] - lo_[2])
    # set back into a recess the lidar shows: over its own span and any flight whose top step is its sill (vf23's
    # obj0063 stood on the face, over obj0144's steps, its real door at the back of a 0.7 m recess beside it)
    rec_at, shift = None, 0.0
    if o_["build"] == "door":
        span = [s0, s1]
        for l in landings:
            so = json.loads((MODEL / "objects" / f"{l['stairs']}.json").read_text())
            g_ = stairs_geometry(so)
            sv_ = (np.array([g_["e0"], g_["e1"]]) - w["p0"]) @ w["u"]
            if (g_["climb"] @ w["n"] < 0 and abs(g_["top_z"] - sill) <= so["info"]["stairs"].get("riser", g_["rise"])
                    and sv_.min() < s1 and s0 < sv_.max() and -(THICK + FLOOR_IN) <= (g_["e0"] - w["p0"]) @ w["n"] <= g_["run"]):
                span = [min(span[0], float(sv_.min())), max(span[1], float(sv_.max()))]
        rec_at = measured_recess(w, span[0], span[1], sill + height / 2, sill + height, THICK + FLOOR_IN)
        if rec_at is not None:
            c_now, c_rec = (s0 + s1) / 2, (rec_at[0] + rec_at[1]) / 2
            shift = 0.0 if rec_at[0] <= c_now <= rec_at[1] else c_rec - c_now
            s0, s1 = s0 + shift, s1 + shift
            xy4 = xy4 + w["u"] * shift
            lo_[:2], hi_[:2] = lo_[:2] + w["u"][:2] * shift, hi_[:2] + w["u"][:2] * shift
    opening = max(height, 2.1)  # a person walks through a door, and a roll-up passes a truck: at least 2.1 m
    front = w["p0"] + w["u"] * (s0 + s1) / 2 + w["n"] * 0.5
    pi_ = np.floor(to_px(front)).astype(int)
    ground_front = float(F_filled[pi_[0], pi_[1]]) if 0 <= pi_[0] < nx and 0 <= pi_[1] < ny else sill
    # the opening goes through every wall slab there: a face found twice (vf23's f018 and f036 on one line, f033 and
    # f050) or another wall's slab overlapping it within 0.8 m
    door_mid = w["p0"] + w["u"] * (s0 + s1) / 2
    rollup = o_["build"] == "garage_door"
    for fid2, w2 in ([] if rollup else wall_of.items()):  # a roll-up stays closed in front of its wall (Jeff 12-19)
        if abs(w2["u"] @ w["u"]) < 0.98 or abs((door_mid - w2["p0"]) @ w2["n"]) > 0.8:
            continue
        sv2 = (xy4 - w2["p0"]) @ w2["u"]
        if sv2.max() < 0 or sv2.min() > w2["L"]:
            continue
        doorway_spans.setdefault(fid2, []).append([round(float(sv2.min()) - 0.02, 2), round(float(sv2.max()) + 0.02, 2), round(sill + opening - w2["bottom"], 2)])
    a0, a1 = w["p0"] + w["u"] * (s0 - 0.1), w["p0"] + w["u"] * (s1 + 0.1)
    # a sill over the ground in front is a doorstep: the floor reaches 0.3 m out as its step
    out_ = 0.3 if sill - ground_front > 0.05 else 0.02
    # a door at the back of a recess: its floor (and doorstep) from there in
    back = 0.0 if rec_at is None else rec_at[2]
    floor = np.array([a0 + w["n"] * (out_ - back), a1 + w["n"] * (out_ - back), a1 - w["n"] * (THICK + FLOOR_IN), a0 - w["n"] * (THICK + FLOOR_IN)])
    # the wall face the panel stands on: the layout's wall line for this facade when it laid walls, else the facade's
    face_p0, face_n = w["p0"], w["n"]
    if (MODEL / "layout" / "walls.json").exists():
        lw = next((x for x in json.loads((MODEL / "layout" / "walls.json").read_text())["walls"] if x["id"] == fid), None)
        if lw:
            face_p0, face_n = np.array(lw["f0"], float), np.array(lw["normal"], float)
    base_xy = np.array([(lo_[0] + hi_[0]) / 2, (lo_[1] + hi_[1]) / 2])
    if rollup:
        # closed, a few cm in front of the wall, standing on the ledge under it: a strip from the street up to its
        # sill in front of the face (none when it is at street level)
        d_back = float((base_xy - face_p0) @ face_n) - 0.035  # the panel's back (its box is centred on its 7 cm depth)
        recess = face_n * (0.03 - d_back)
        b0_, b1_ = a0 + face_n * ((face_p0 - a0) @ face_n), a1 + face_n * ((face_p0 - a1) @ face_n)
        floor = np.array([b0_ + face_n * 0.12, b1_ + face_n * 0.12, b1_ - face_n * 0.05, b0_ - face_n * 0.05]) if sill - ground_front > 0.3 else None
        opening = height
    elif rec_at is not None:
        recess = -w["n"] * (rec_at[2] + float((base_xy - w["p0"]) @ w["n"]))  # its panel at the recess's back
    else:
        recess = -w["n"] * 0.12
    doorways.append({"object": f.stem, "build": o_["build"], "facade": fid, "s": [round(s0, 2), round(s1, 2)], "sill": round(sill, 3),
                     "height": round(height, 3), "opening": round(opening, 3), "scale_z": round(opening / max(height, 1e-3), 3),
                     "base": [float((lo_[0] + hi_[0]) / 2), float((lo_[1] + hi_[1]) / 2), sill], "recess": recess.tolist(), "slid": (w["u"] * shift).tolist(),
                     "grad": [round(float(x), 5) for x in local_grad(np.array([(lo_[0] + hi_[0]) / 2, (lo_[1] + hi_[1]) / 2]))],
                     "u": w["u"].tolist(), "n": w["n"].tolist(),
                     "floor": None if floor is None else [[round(float(x), 3) for x in q] for q in floor],
                     "floor_z": [round(min(ground_front, sill) - 0.15, 3), round(sill, 3)]})
recess_holes = []
for l in landings:
    dec = decisions.get(l["stairs"], {}).get("landing")
    if not (isinstance(dec, dict) and dec.get("recess")) or l["depth"] <= 0:
        continue
    cr = np.array(l["corners"])
    climb = (cr[3] - cr[0]) / np.linalg.norm(cr[3] - cr[0])
    l["look"] = "concrete"
    for fid, w in wall_of.items():
        if w["n"] @ climb > -0.7:
            continue
        t_w = ((w["p0"] - cr[0]) @ w["n"]) / (climb @ w["n"])
        sv = (cr - w["p0"]) @ w["u"]
        st_run = stairs_geometry(json.loads((MODEL / "objects" / f"{l['stairs']}.json").read_text()))["run"]
        if -st_run - 0.3 < t_w < l["depth"] + 0.3 and sv.max() > 0 and sv.min() < w["L"]:  # in front of its top, or over the flight
            doorway_spans.setdefault(fid, []).append([round(float(sv.min()) - 0.05, 2), round(float(sv.max()) + 0.05, 2), round(l["top_z"] + 2.2 - w["bottom"], 2)])
            recess_holes.append((w["u"], w["n"], w["p0"] + w["u"] * float(sv.min() + sv.max()) / 2, [float(sv.min()) - 0.05, float(sv.max()) + 0.05],
                                 float(stairs_geometry(json.loads((MODEL / "objects" / f"{l['stairs']}.json").read_text()))["top_z"]) - 1.0, l["top_z"] + 2.2))
            l.setdefault("recess_in", []).append(fid)
print(f"doorways: {len(doorways)} doors opened into {len(doorway_spans)} facades" +
      "".join(f"\n  {l['stairs']}: recess opened in {l['recess_in']}" for l in landings if l.get("recess_in")))

# ---------------------------------------------------------------- colors from the camera-colored map
cv_ = np.load(SB / "colored_voxels.npz")
vxyz, vrgb = cv_["xyz"].astype(np.float64), cv_["rgb"].astype(np.float64)


def color_in(poly, z0, z1, fallback):
    m = np.zeros((nx, ny), np.uint8)
    cv2.fillPoly(m, [np.round(to_px(poly)[:, ::-1]).astype(np.int32)], 1)
    vi = np.floor(to_px(vxyz[:, :2])).astype(int)
    ok = (vi[:, 0] >= 0) & (vi[:, 0] < nx) & (vi[:, 1] >= 0) & (vi[:, 1] < ny)
    ok[ok] = m[vi[ok, 0], vi[ok, 1]].astype(bool)
    ok &= (vxyz[:, 2] > z0) & (vxyz[:, 2] < z1)
    return [int(x) for x in np.median(vrgb[ok], 0)] if ok.sum() >= 20 else list(fallback)


# ---------------------------------------------------------------- solids
solids = []  # (name, look, rgb, bottom corners (4 xy), z0, z1)
for d in platforms:
    cr = corners(d["rect"])
    dz = 0.08 + np.hypot(*d["plane"][:2]) * max(np.ptp(d["rect"]["a"]), np.ptp(d["rect"]["b"])) / 2
    top_rgb = color_in(corners(d["rect"], -0.3), d["top_z"] - dz, d["top_z"] + dz, (150, 152, 155))
    face_rgb = color_in(corners(d["rect"], 0.15), d["ground_z"] + 0.1, d["top_z"] - 0.1, (120, 124, 130))
    d["rgb"], d["face_rgb"] = top_rgb, face_rgb
    # the face: the whole block in the face's color; the top: a 4 cm skin in the top's color
    zt = cr @ np.array(d["plane"][:2]) + d["plane"][2]  # the top on its plane at each corner
    solids.append((f"{d['id']}_block", "concrete", face_rgb, cr, d["ground_z"] - 0.15, zt - 0.04))
    solids.append((f"{d['id']}_top", "concrete", top_rgb, cr, zt - 0.04, zt))
for c in ceilings:
    crc = corners(c["rect"])
    zc_ = crc @ np.array(c["plane"][:2]) + c["plane"][2]
    dz_ = np.ptp(zc_) / 2 + 0.3
    c["rgb"] = color_in(corners(c["rect"], -0.3), c["z"] - dz_, c["z"] + dz_, (190, 190, 185))
    # the road on the dock's grid (the lidar's labels), which no ceiling panel spans
    if "ON_ROAD" not in globals():
        lab_ = np.load(MODEL / "ground" / "labels.npz")
        ij_ = np.stack(np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij"), -1).reshape(-1, 2)
        li_ = ((center_of(ij_[:, 0], ij_[:, 1]) - lab_["origin_xy"]) / float(lab_["cell"])).astype(int)
        ok_ = (li_ >= 0).all(1) & (li_ < lab_["labels"].shape).all(1)
        ON_ROAD = np.zeros(nx * ny, bool)
        ON_ROAD[ok_] = lab_["labels"][li_[ok_, 0], li_[ok_, 1]] == 1
        ON_ROAD = ON_ROAD.reshape(nx, ny)
    # the slab in kit-bay panels, each kept where the lidar saw ceiling over most of it: one box over the fitted
    # rectangle roofed the street beside a hall that fills 60% of it (ceiling8, 113 x 166 m)
    import layout_kit

    (a0_, a1_), (b0_, b1_) = c["rect"]["a"], c["rect"]["b"]
    na_, nb_ = max(1, round((a1_ - a0_) / layout_kit.W)), max(1, round((b1_ - b0_) / layout_kit.W))
    for ka_ in range(na_):
        for kb_ in range(nb_):
            cell_ = {**c["rect"], "a": (a0_ + (a1_ - a0_) * ka_ / na_, a0_ + (a1_ - a0_) * (ka_ + 1) / na_),
                     "b": (b0_ + (b1_ - b0_) * kb_ / nb_, b0_ + (b1_ - b0_) * (kb_ + 1) / nb_)}
            m_ = rect_mask(cell_)
            seen_ = m_ & c["_cells"] & ~ON_ROAD
            if not m_.sum() or seen_.sum() / m_.sum() < 0.5:
                continue
            # the panel ends where the road begins: no slab over the street (an awning's edge, a tree over the gutter)
            if (m_ & ON_ROAD).any():
                i_, j_ = np.nonzero(seen_)
                pa_ = center_of(i_, j_) @ c["rect"]["u"]
                pb_ = center_of(i_, j_) @ c["rect"]["v"]
                cell_ = {**cell_, "a": (max(cell_["a"][0], pa_.min() - R / 2), min(cell_["a"][1], pa_.max() + R / 2)),
                         "b": (max(cell_["b"][0], pb_.min() - R / 2), min(cell_["b"][1], pb_.max() + R / 2))}
                if (rect_mask(cell_) & ON_ROAD).any():
                    continue
            cc_ = corners(cell_)
            zcc_ = cc_ @ np.array(c["plane"][:2]) + c["plane"][2]
            solids.append((f"{c['id']}_{ka_:03d}_{kb_:03d}", "concrete", c["rgb"], cc_, zcc_, zcc_ + 0.4))
for p in pillars:
    p["rgb"] = color_in(corners(p["rect"], 0.1), p["z0"] + 0.3, p["z1"] - 0.3, (200, 195, 180))
    solids.append((p["id"], "stucco", p["rgb"], corners(p["rect"]), p["z0"], p["z1"]))
for l in landings:
    if l["depth"] <= 0:
        continue
    cr = np.array(l["corners"])
    if l.get("look") == "concrete":  # a recess's floor or a concrete flight's top: solid concrete from the ground up
        solids.append((f"landing_{l['stairs']}", "concrete", l["rgb"], cr, l["ground_z"] - 0.1, l["top_z"]))
        continue
    # a steel landing: a 10 cm deck at the top step's height, on two posts at its far corners
    edge_mid = (cr[0] + cr[1]) / 2
    zt_ = l["top_z"] + (cr - edge_mid) @ local_grad(edge_mid)  # level in the local frame, flush with the top step
    solids.append((f"landing_{l['stairs']}", "painted_metal", l["rgb"], cr, zt_ - 0.1, zt_))
    for k_, q in enumerate((cr[2], cr[3])):
        inward = (cr.mean(0) - q) / np.linalg.norm(cr.mean(0) - q) * 0.1
        c_ = q + inward
        solids.append((f"landing_{l['stairs']}_post{k_}", "painted_metal", l["rgb"],
                       np.array([c_ + (-0.04, -0.04), c_ + (0.04, -0.04), c_ + (0.04, 0.04), c_ + (-0.04, 0.04)]), l["ground_z"] - 0.05, l["top_z"] - 0.1))
# a laid layout's wall bays (recording2sim_layout) where a doorway is: the bay is taken out (--scene, layout_cut) and
# what of it is not the doorway goes back as solids of its finish and tint (the parts left and right of the doorway,
# and over it), so a door panel set into its opening stands in a hole in the brick, not behind it
bay_cuts = []
_scene_text = args.scene.read_text() if args.scene and args.scene.exists() else ""
if "layout/layout.usda" in _scene_text and (MODEL / "layout" / "pieces.json").exists():
    import layout_kit

    BW, BH, BD = layout_kit.W, layout_kit.H, layout_kit.D
    from shapely.geometry import LineString, Polygon

    WALK = LineString(np.load(SB / "traj.npz")["T_map_cam"][:, :2, 3])
    FIN_LOOK = {"brick": "brick", "concrete": "concrete", "stucco": "stucco", "rollup": "rollup"}
    holes = [(np.array(dw["u"]), np.array(dw["n"]), np.array(dw["base"][:2]), dw["s"], dw["sill"], dw["sill"] + dw["opening"]) for dw in doorways
             if dw["build"] != "garage_door"] + recess_holes  # a roll-up keeps its wall: it stands closed in front of it
    for i, p in enumerate(json.loads((MODEL / "layout" / "pieces.json").read_text())["pieces"]):
        if p.get("part") != "walls" or p["kind"] == "wall_corner":
            continue
        R_ = np.array(p["rot"])
        ax, ay = R_[:, 0][:2], R_[:, 1][:2]
        sx, sz = p["scale"][0], p["scale"][2]
        A = np.array(p["anchor"])
        # every doorway or recess in this bay, as one opening (their union): a door inside a recess left the bay
        # refilled around the door and over the recess's steps (obj0144 under obj0063)
        spans = []
        for u, n, c, (s0, s1), z0, z1 in holes:
            if abs(ax @ u) < 0.98 or abs((A[:2] - c) @ n) > 0.8:
                continue
            x_c = (c - A[:2]) @ ax
            half_d = (s1 - s0) / 2
            lo_x, hi_x = max(x_c - half_d, -BW / 2 * sx), min(x_c + half_d, BW / 2 * sx)
            if hi_x > lo_x and z1 > A[2] and z0 < A[2] + BH * sz:
                spans.append((lo_x, hi_x, z1))
        if not spans:
            continue
        # overlapping openings merge (a door inside a recess is one opening); the wall between two apart stays
        merged = []
        for lo_, hi_, z_ in sorted(spans):
            if merged and lo_ <= merged[-1][1]:
                merged[-1] = [merged[-1][0], max(merged[-1][1], hi_), max(merged[-1][2], z_)]
            else:
                merged.append([lo_, hi_, z_])
        rgb = [int(v) for v in p.get("tint", (150, 140, 130))]
        q = lambda x0, x1: np.array([A[:2] + ax * x0, A[:2] + ax * x1, A[:2] + ax * x1 + ay * BD, A[:2] + ax * x0 + ay * BD])
        top_bay = A[2] + BH * sz
        edges = [-BW / 2 * sx] + [e for lo_, hi_, _ in merged for e in (lo_, hi_)] + [BW / 2 * sx]
        parts = [(q(edges[2 * j], edges[2 * j + 1]), A[2], top_bay) for j in range(len(merged) + 1)]
        parts += [(q(lo_, hi_), min(z_, top_bay), top_bay) for lo_, hi_, z_ in merged]
        for k_, (cr_, za, zb) in enumerate(parts):
            # the recorded walk passing through a wall part (not a lintel) proves it open: no refill there (f017's bay at (63.8, 0.5))
            if k_ <= len(merged) and WALK.intersects(Polygon(cr_)):
                continue
            if zb - za > 0.02 and np.linalg.norm(cr_[1] - cr_[0]) > 0.02:
                # the kit's own wall piece, cut to the part (same texture, finish and tint as the bay around it)
                bay_cuts.append(("fill", f"bayfill_p{i:05d}_{k_}", cr_, za, zb, ax, ay, p.get("finish") or "brick", rgb))
        bay_cuts.append(("cut", i, A, ax, ay, sx, sz))
    print(f"layout wall bays at doorways: {sum(1 for b_ in bay_cuts if b_[0] == 'cut')} taken out, the rest of each refilled")

for dw in doorways:
    if dw["floor"] is None:
        continue
    # a ledge under a roll-up takes its face's color from the camera-colored map (vf20's and vf08's are dark)
    rgb_ = (150, 150, 148)
    if dw["floor_z"][1] - dw["floor_z"][0] > 0.45:
        rgb_ = color_in(np.array(dw["floor"]), dw["floor_z"][0] + 0.2, dw["floor_z"][1] - 0.05, rgb_)
    fl = np.array(dw["floor"])
    top_ = dw["floor_z"][1] + (fl - np.array(dw["base"][:2])) @ np.array(dw["grad"])  # level in the local frame
    solids.append((f"doorfloor_{dw['object']}", "concrete", rgb_, fl, dw["floor_z"][0], top_))
for k, b in enumerate(beams):
    p0, p1, n = np.array(b["p0"]), np.array(b["p1"]), np.array(b["n"])
    rgb = next((c["rgb"] for c in ceilings if c["id"] == b["ceiling"]), (190, 190, 185))
    solids.append((f"beam{k}", "concrete", rgb, np.array([p0 + n * 0.05, p1 + n * 0.05, p1 - n * 0.35, p0 - n * 0.35]), np.array(b["z0"])[[0, 1, 1, 0]], b["z1"]))

OUT.mkdir(parents=True, exist_ok=True)
for old in OUT.glob("*.png"):  # tinted texture copies from before the shared detail maps
    if old.name != "overview.png":
        old.unlink()
fmt = lambda p: f"({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f})"
QUADS = [(0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]  # bottom, top, sides


def box_mesh(cr, z0, z1, tile):
    """24 vertices (a quad per face, outward), st in texture repeats (each face mapped on its own plane, metres/tile)."""
    cr = np.asarray(cr, float)
    z0, z1 = np.broadcast_to(z0, 4).astype(float), np.broadcast_to(z1, 4).astype(float)
    if np.cross(cr[1] - cr[0], cr[2] - cr[0]) < 0:  # counter-clockwise from above
        cr, z0, z1 = cr[::-1], z0[::-1], z1[::-1]
    P = [(*c, z) for c, z in zip(cr, z0)] + [(*c, z) for c, z in zip(cr, z1)]
    # outward: bottom faces down (clockwise from above), top up, sides out
    quads = [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    verts, st = [], []
    for q in quads:
        V = np.array([P[i] for i in q])
        nrm = np.cross(V[1] - V[0], V[2] - V[0])
        ax = int(np.argmax(np.abs(nrm)))
        if ax == 2:
            uv = V[:, :2]
        else:
            h = (V[1] - V[0])[:2]
            h = h / max(np.linalg.norm(h), 1e-9)
            uv = np.c_[V[:, :2] @ h, V[:, 2]]
        verts += [tuple(v) for v in V]
        st += [tuple(t / tile) for t in uv]
    return verts, st


# one material per look, its texture shared (materials.tinted_material: the asset cache's detail set, referenced,
# never copied); each solid's color is its primvars:tint, multiplied in through the texture's scale. A tinted copy
# of the texture per color made dock.v7 153 MB (98 PNGs of 1.5-2 MB); this layer is now geometry only.
looks = {}
for _, look, rgb, *_ in solids:
    looks.setdefault(look, f"m_{look}")
meshes, colliders, mats, bindings = [], [], [], []
for look, mname in looks.items():
    mats.append(tinted_material("/dock/Looks", mname, look, beside=OUT))
for name, look, rgb, cr, z0, z1 in solids:
    mname = looks[look]
    tile = material(look)["tile_m"]
    tile = float(tile[0] if isinstance(tile, (list, tuple)) else tile)
    verts, st = box_mesh(cr, z0, z1, tile)
    meshes.append(f"""        def Mesh "{name}" (
            prepend apiSchemas = ["MaterialBindingAPI"]
        )
        {{
            int[] faceVertexCounts = [{", ".join(["4"] * 6)}]
            int[] faceVertexIndices = [{", ".join(map(str, range(24)))}]
            point3f[] points = [{", ".join(map(fmt, verts))}]
            texCoord2f[] primvars:st = [{", ".join(f"({a:.4f}, {b:.4f})" for a, b in st)}] (interpolation = "vertex")
            color3f[] primvars:displayColor = [({rgb[0] / 255:.3f}, {rgb[1] / 255:.3f}, {rgb[2] / 255:.3f})]
            color3f primvars:tint = ({", ".join(f"{c:.4f}" for c in srgb_to_linear(rgb))})
            int mjc:contype = 0
            int mjc:conaffinity = 0
        }}
""")
    bindings.append((f"visuals/{name}", f"/dock/Looks/{mname}", f"/dock/Looks/{mname}_flat"))
    P8 = verts[:4][::-1] + verts[4:8]  # bottom (from the downward face, put back counter-clockwise) and top
    colliders.append(f"""        def Mesh "{name}" (
            apiSchemas = ["PhysicsCollisionAPI", "MjcCollisionAPI"]
        )
        {{
            int[] faceVertexCounts = [{", ".join(["4"] * 6)}]
            int[] faceVertexIndices = [{", ".join(str(v) for q in QUADS for v in q)}]
            point3f[] points = [{", ".join(map(fmt, P8))}]
            color3f[] primvars:displayColor = [(0.5, 0.5, 0.5)]
            float[] primvars:displayOpacity = [0]
        }}
""")
# the refills are the layout's walls, laid with the bays they replace (layout_cut.usda, below): a move of the dock
# alone left every doorway's bay switched off and its refill lifted away with the dock
fill_walls, fill_colliders = [], []
for bc in bay_cuts:
    if bc[0] != "fill":
        continue
    _, name, cr, za, zb, ax, ay, finish, rgb = bc
    width = float(np.linalg.norm(cr[1] - cr[0]))
    mid = (cr[0] + cr[1]) / 2
    lin = srgb_to_linear(rgb)
    m = [[*(ax * width / layout_kit.W), 0], [*ay, 0], [0, 0, (zb - za) / layout_kit.H], [mid[0], mid[1], za]]
    fill_walls.append(f"""        def Xform "{name}" (
            instanceable = true
            prepend references = @../library/kit_wall_solid/model.usda@
            variants = {{
                string finish = "{finish}"
                string lod = "high"
            }}
        )
        {{
            matrix4d xformOp:transform = ( {", ".join("(" + ", ".join(f"{float(x):.6f}" for x in (*r, 0.0 if k < 3 else 1.0)) + ")" for k, r in enumerate(m))} )
            uniform token[] xformOpOrder = ["xformOp:transform"]
            color3f primvars:tint = ({lin[0]:.4f}, {lin[1]:.4f}, {lin[2]:.4f})
        }}
""")
    P8 = [(*c, za) for c in cr] + [(*c, zb) for c in cr]
    if np.cross(np.r_[cr[1] - cr[0], 0], np.r_[cr[2] - cr[0], 0])[2] < 0:
        P8 = [(*c, za) for c in cr[::-1]] + [(*c, zb) for c in cr[::-1]]
    fill_colliders.append(f"""        def Mesh "{name}" (
            apiSchemas = ["PhysicsCollisionAPI", "MjcCollisionAPI"]
        )
        {{
            int[] faceVertexCounts = [{", ".join(["4"] * 6)}]
            int[] faceVertexIndices = [{", ".join(str(v) for q in QUADS for v in q)}]
            point3f[] points = [{", ".join(map(fmt, P8))}]
            color3f[] primvars:displayColor = [(0.5, 0.5, 0.5)]
            float[] primvars:displayOpacity = [0]
        }}
""")
lod_meta, lod_block = lod_variants("/dock", bindings) if bindings else ("", "")
usd = f"""#usda 1.0
(
    defaultPrim = "dock"
    doc = "Raised platforms, ceilings over open ground floors, their pillars and beams (dock.py): {len(platforms)} platforms, {len(ceilings)} ceilings, {len(pillars)} pillars, {len(beams)} beams, each a solid box fitted to the map"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "dock" (
{lod_meta})
{{
{lod_block}
    def Scope "visuals"
    {{
{"".join(meshes)}    }}

    def Scope "collision"
    {{
{"".join(colliders)}    }}

    def Scope "Looks"
    {{
{"".join(mats)}    }}
}}
"""
(OUT / "dock.usda").write_text(usd)


def jrect(r):
    return {"corners": [[round(float(x), 3) for x in c] for c in corners(r)], "u": [round(float(x), 4) for x in r["u"]],
            "size": [round(float(np.ptp(r["a"])), 3), round(float(np.ptp(r["b"])), 3)], "fill": round(r["fill"], 3), "snapped": r.get("snapped", [])}


(OUT / "docks.json").write_text(json.dumps({
    "platforms": [{**{k: v for k, v in d.items() if k != "rect"}, **jrect(d["rect"])} for d in platforms],
    "ceilings": [{**{k: v for k, v in c.items() if k not in ("rect", "_cells")}, **jrect(c["rect"])} for c in ceilings],
    "pillars": [{**{k: v for k, v in p.items() if k != "rect"}, **jrect(p["rect"])} for p in pillars],
    "beams": beams, "open": opened, "stairs": stairs_report, "landings": landings, "doorways": doorways, "doorway_spans": doorway_spans,
    "note": "open: {facade: [[s0, s1, m over the facade's bottom]]} like facades_open.json; platforms' corners are where the ground is cut",
}, indent=1))

# ---------------------------------------------------------------- overview: top-down floor height, solids outlined
if platforms or ceilings:
    allc = np.concatenate([corners(x["rect"]) for x in platforms + ceilings])
    b0, b1 = allc.min(0) - 6, allc.max(0) + 6
    S = 20
    i0, j0 = np.floor(to_px(b0)).astype(int).clip(0)
    i1, j1 = np.ceil(to_px(b1)).astype(int)
    sub = F[i0:i1, j0:j1]
    zlo, zhi = np.nanpercentile(sub, [2, 98])
    img = cv2.applyColorMap((np.clip((np.nan_to_num(sub, nan=zlo) - zlo) / max(zhi - zlo, 0.1), 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    img[np.isnan(sub)] = 0
    img = np.ascontiguousarray(np.flipud(img.transpose(1, 0, 2)))
    img = cv2.resize(img, None, fx=S * R, fy=S * R, interpolation=cv2.INTER_NEAREST)
    H = img.shape[0]
    P = lambda q: np.array([[(x - (lo[0] + i0 * R)) * S, H - (y - (lo[1] + j0 * R)) * S] for x, y in q]).astype(np.int32)
    for w in walls:
        cv2.line(img, *[tuple(int(v) for v in P([q])[0]) for q in (w["p0"], w["p1"])], (255, 255, 255), 1)
    for x, col in [(d, (255, 255, 255)) for d in platforms] + [(c, (255, 0, 255)) for c in ceilings] + [(p, (0, 255, 255)) for p in pillars]:
        cv2.polylines(img, [P(corners(x["rect"]))], True, col, 2)
    cv2.imwrite(str(OUT / "overview.png"), img)
print(f"wrote {OUT / 'dock.usda'}: {len(solids)} solids; {OUT / 'docks.json'}; open walls {sorted(opened)}")

# ---------------------------------------------------------------- into an assembled scene
if args.scene:
    from pxr import Sdf

    scene_dir = args.scene.parent
    if (scene_dir / "dock").exists():
        shutil.rmtree(scene_dir / "dock")
    shutil.copytree(OUT, scene_dir / "dock", ignore=lambda d, names: [n for n in names if n in ("docks.json", "overview.png", "layout_cut.usda")])
    layer = Sdf.Layer.FindOrOpen(str(args.scene))
    root = layer.defaultPrim
    ground = layer.GetPrimAtPath(f"/{root}/ground")
    parent = ground if ground else layer.GetPrimAtPath(f"/{root}")
    if parent.nameChildren.get("dock") is None:
        prim = Sdf.PrimSpec(parent, "dock", Sdf.SpecifierDef, "Xform")
        prim.referenceList.Prepend(Sdf.Reference("dock/dock.usda"))
    # door panels: set into their opening, stretched to it
    from pxr import Gf
    moved = 0
    for dw in doorways:
        # the object's prim: things/<kind>_<id>, found by the id its zone definition records (object_names)
        spec = next((find(layer.GetPrimAtPath(f"/{root}/{grp}"), dw["object"]) for grp in ("things", "objects")
                     if find(layer.GetPrimAtPath(f"/{root}/{grp}"), dw["object"])), None)
        if spec is None:
            continue
        # base: where the panel now stands (slid along its wall into a recess: "slid"), turned about where it was built
        slid = Gf.Vec3d(*dw.get("slid", (0.0, 0.0)), 0)
        base, rec = Gf.Vec3d(*dw["base"]) - slid, Gf.Vec3d(dw["recess"][0], dw["recess"][1], 0) + slid
        # its bottom along the local frame's level (the dock top it stands on), turned about the wall's normal
        u_, n_ = np.array(dw["u"]), np.array(dw["n"])
        slope = float(np.array(dw["grad"]) @ u_)
        axis = n_ if np.cross(np.r_[n_, 0], np.r_[u_, 0])[2] > 0 else -n_
        rot_ = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(axis[0], axis[1], 0), float(np.degrees(np.arctan(slope)))))
        m_ = Gf.Matrix4d().SetTranslate(-base) * Gf.Matrix4d().SetScale(Gf.Vec3d(1, 1, dw["scale_z"])) * rot_ * Gf.Matrix4d().SetTranslate(base + rec)
        op = spec.attributes.get("xformOp:transform") or Sdf.AttributeSpec(spec, "xformOp:transform", Sdf.ValueTypeNames.Matrix4d)
        op.default = m_
        order = spec.attributes.get("xformOpOrder") or Sdf.AttributeSpec(spec, "xformOpOrder", Sdf.ValueTypeNames.TokenArray, variability=Sdf.VariabilityUniform)
        order.default = ["xformOp:transform"]
        moved += 1
    layer.Save()
    print(f"added {parent.path}/dock (dock/dock.usda) to {args.scene}; {moved} door panels set into their openings")

    # ---- a laid layout (recording2sim_layout) under the platforms and in the opened walls: its ground pieces, leftover
    # faces and colliders inside a platform, and its wall bays below the beam in an opened stretch, are taken out by
    # overs in dock/layout_cut.usda (a sublayer of the scene), so the layout's own files stay as laid
    laid = next((c for c in parent.nameChildren if any(r.assetPath.endswith("layout/layout.usda") for r in c.referenceList.GetAddedOrExplicitItems())), None)
    pieces_json = MODEL / "layout" / "pieces.json"
    if laid is not None and pieces_json.exists():
        from pxr import Vt

        src = Sdf.Layer.FindOrOpen(str(scene_dir / "layout" / "layout.usda"))
        plat = [(d["rect"]["u"], corners(d["rect"]).mean(0), np.array([np.ptp(d["rect"]["a"]), np.ptp(d["rect"]["b"])]) / 2, np.array(d["plane"]))
                for d in platforms]

        def raised_on_platform(xyz):
            """Ground the layout laid at a platform's height (its top, or a lip over its edge): within 0.6 m of its
            footprint and nearer its top than the street (over top - 0.5 m). The layout's street-level ground stays:
            it runs on under the block, whose own face is the edge (no stepped outline)."""
            xyz = np.atleast_2d(xyz)
            hit = np.zeros(len(xyz), bool)
            for u, c_, half, pl in plat:
                v = np.array([-u[1], u[0]])
                xy = xyz[:, :2]
                near = (np.abs((xy - c_) @ u) <= half[0] + 0.6) & (np.abs((xy - c_) @ v) <= half[1] + 0.6)
                hit |= near & (xyz[:, 2] > xy @ pl[:2] + pl[2] - 0.5)
            return hit

        walls_by_id = {(f"f{w['id']:03d}" if isinstance(w["id"], int) else str(w["id"])): w for w in walls}
        opened_lines = [(walls_by_id[k], a0, a1, walls_by_id[k]["bottom"] + h) for k, spans in opened.items() for a0, a1, h in spans]

        def in_opening(xy, z):
            for w, a0, a1, top_open in opened_lines:
                s_ = (xy - w["p0"]) @ w["u"]
                d_ = (xy - w["p0"]) @ w["n"]
                if a0 - 0.5 <= s_ <= a1 + 0.5 and abs(d_) < 0.6 and z < top_open - 1.0:
                    return True
            return False

        # always a fresh cut: one left from an earlier run names another layout's pieces (piece numbers change with
        # every layout), and reopening it kept those overs (sim_live v94 lost 60 wall bays to a stale one)
        (scene_dir / "dock" / "layout_cut.usda").unlink(missing_ok=True)
        cut = Sdf.Layer.CreateNew(str(scene_dir / "dock" / "layout_cut.usda"))
        base = laid.path
        off = {"pieces": 0, "walls": 0, "colliders": 0, "faces": 0}

        def deactivate(path):
            spec = Sdf.CreatePrimInLayer(cut, path)
            spec.specifier = Sdf.SpecifierOver
            spec.active = False

        cut_bays = {b_[1]: b_ for b_ in bay_cuts if b_[0] == "cut"}

        def in_cut_bay(ctr):
            for _, _, A, ax, ay, sx, sz in cut_bays.values():
                r_ = ctr[:2] - A[:2]
                if abs(r_ @ ax) <= layout_kit.W / 2 * sx and -0.05 <= r_ @ ay <= layout_kit.D + 0.05 and A[2] - 0.05 <= ctr[2] <= A[2] + layout_kit.H * sz:
                    return True
            return False

        for i, p in enumerate(json.loads(pieces_json.read_text())["pieces"]):
            a = np.array(p["anchor"])
            group = "walls" if p.get("part") == "walls" else "ground"
            prim_name = p.get("name") or f"p{i:05d}"  # layout.py names a piece by a hash of what and where it is (older builds: its number)
            if group == "ground" and raised_on_platform(a)[0]:
                deactivate(base.AppendPath(f"ground/{prim_name}"))
                off["pieces"] += 1
            elif group == "walls":
                # the bay's middle, half a bay deep behind its anchor on the face
                if i in cut_bays or in_opening(a[:2], a[2]):
                    deactivate(base.AppendPath(f"walls/{prim_name}"))
                    off["walls"] += 1
        coll = src.GetPrimAtPath("/layout/collision")
        for c_ in (coll.nameChildren if coll else []):
            xf = c_.attributes.get("xformOp:transform") or c_.attributes.get("xformOp:translate")
            if xf is None:
                continue
            t = np.array(xf.default)
            ctr = t[3, :3] if t.ndim == 2 else t
            if raised_on_platform(ctr)[0] or in_opening(ctr[:2], ctr[2]) or in_cut_bay(ctr):
                deactivate(base.AppendPath(f"collision/{c_.name}"))
                off["colliders"] += 1
        lefts = src.GetPrimAtPath("/layout/leftovers")
        for m in (lefts.nameChildren if lefts else []):
            pts_ = np.array(m.attributes["points"].default)
            counts = np.array(m.attributes["faceVertexCounts"].default)
            idx = np.array(m.attributes["faceVertexIndices"].default)
            starts = np.r_[0, np.cumsum(counts)[:-1]]
            ctr = np.array([pts_[idx[s_:s_ + n_]].mean(0) for s_, n_ in zip(starts, counts)])
            drop = raised_on_platform(ctr)
            # the layout's own canopy over a dock, where a ceiling here is
            for c_ in ceilings:
                u, cc = c_["rect"]["u"], corners(c_["rect"]).mean(0)
                v = np.array([-u[1], u[0]])
                drop |= ((np.abs((ctr[:, :2] - cc) @ u) <= np.ptp(c_["rect"]["a"]) / 2) & (np.abs((ctr[:, :2] - cc) @ v) <= np.ptp(c_["rect"]["b"]) / 2)
                         & (ctr[:, 2] > c_["z"] - 1.5))
            if drop.any():
                keep_idx = np.concatenate([idx[s_:s_ + n_] for s_, n_, d_ in zip(starts, counts, drop) if not d_])
                spec = Sdf.CreatePrimInLayer(cut, base.AppendPath(f"leftovers/{m.name}"))
                spec.specifier = Sdf.SpecifierOver
                for name, typ, val in (("faceVertexCounts", Sdf.ValueTypeNames.IntArray, Vt.IntArray([int(x) for x in counts[~drop]])),
                                       ("faceVertexIndices", Sdf.ValueTypeNames.IntArray, Vt.IntArray([int(x) for x in keep_idx]))):
                    attr = spec.attributes.get(name) or Sdf.AttributeSpec(spec, name, typ)
                    attr.default = val
                off["faces"] += int(drop.sum())
        # the doorway bays' refills, beside the bays they replace in the laid layout's walls and colliders
        if fill_walls:
            fills = Sdf.Layer.CreateAnonymous(".usda")
            fills.ImportFromString("#usda 1.0\n" + "".join(f'over "{s}"\n{{\n' for s in base.pathString.strip("/").split("/"))
                                   + 'over "walls"\n{\n' + "".join(fill_walls) + '}\nover "collision"\n{\n' + "".join(fill_colliders) + "}\n"
                                   + "}\n" * len(base.pathString.strip("/").split("/")))
            for scope in ("walls", "collision"):
                Sdf.CreatePrimInLayer(cut, base.AppendPath(scope)).specifier = Sdf.SpecifierOver
                for c_ in fills.GetPrimAtPath(base.AppendPath(scope)).nameChildren:
                    Sdf.CopySpec(fills, c_.path, cut, c_.path)
        cut.Save()
        if "dock/layout_cut.usda" not in list(layer.subLayerPaths):
            layer.subLayerPaths.append("dock/layout_cut.usda")
            layer.Save()
        print(f"layout cut (dock/layout_cut.usda): {off['pieces']} ground pieces, {off['faces']} leftover faces and "
              f"{off['colliders']} colliders at the platforms' height or in the openings, {off['walls']} wall bays opened, {len(fill_walls)} refills laid with them")
