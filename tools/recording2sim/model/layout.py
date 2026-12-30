"""The ground and the walls laid piece by piece from the modular kit (layout_kit.py), like train track: polylines are
fitted to the map (the curbs from model/ground/curbs.json, the building faces from model/facades/index.json), and solid
kit pieces are laid along them, each at its own orientation and tilted to the ground under it:
- curbs: 1 m curb pieces along each curb line, painted where ground_labels.py found paint;
- sidewalk: 1.5 m slabs in rows behind the curb, out to the building line (or a step, or the end of the seen ground);
- road: 3 m asphalt slabs in lanes in front of the curb, out to the far curb (a step), a wall or --road-reach, over
  unseen ground too, so the street ends in straight strip ends, not a ragged traced edge;
- model/ground_materials.json: regions decided by looking at the photos (a concrete driveway, a sidewalk strip the
  curbs got wrong) override what the pieces and leftovers inside them are made of;
- road paint: each marking a thin block on the road (decals with a volume); manhole covers set into the piece under
  them (model/decisions.jsonl build=manhole);
- leftovers (driveways, crossings, corners, the street past the far curb): a few extruded polygon slabs, road or
  sidewalk by their height against the nearest curb (the sidewalk is the curb's top, the road its foot), cut at
  steps; one that steps up from the ground around it is a dock (concrete, level at the top of stairs built against
  it), with a canopy where flat points hang 2-5 m over it;
- walls: 3 m bays along each facade's street face, a storey tall, solid, window, storefront, door, garage or open
  (parking under the building) chosen per bay from the lidar (gaps in the wall's points, what lies behind it) and the
  facade's decision; a facade's `bands` in model/facade_materials.json give stretches of height their own finish
  (a cream stucco base under a brick panel); wall ends near each other joined at one point (with a return wall for a
  sideways step) and a corner column over each joint.
Pieces butt and never overlap (a 0.1 m footprint raster refuses or trims a piece that would cover another's), so no
two coplanar faces fight. Every piece is a solid with a box collider (world-space Cubes in the layer's collision
scope); the kit pieces are referenced instanceably from model/library/kit_* (copied from the asset cache), with their
tint as primvars:tint. The layer's own `lod` variant set picks every piece's level (low = flat colors).

Writes <out>/layout/{layout.usda, pieces.json, walls.json, meta.json, overview.png, textures/} and
<out>/library/kit_*.

usage: python layout.py <sim_build> <out> [--only ground|walls] [--region x0 y0 x1 y1]
"""

import argparse
import json
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).parent))
import layout_kit  # noqa: E402
from scene_assets import relative_maps  # noqa: E402
import vehicle_space  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("sim_build", type=Path)
parser.add_argument("out", type=Path, help="the model folder (sim_build/model)")
parser.add_argument("--only", choices=["ground", "walls"], help="lay only this part (the other is left out)")
parser.add_argument("--region", type=float, nargs=4, help="x0 y0 x1 y1: lay only inside this box (quick looks)")
parser.add_argument("--road-reach", type=float, default=25.0, help="m of road laid out from a curb at most (strips end in a straight line there)")
parser.add_argument("--sidewalk-reach", type=float, default=8.0, help="m of sidewalk laid in from a curb at most")
parser.add_argument("--extend", type=float, default=20.0, help="m the ground reaches past the lidar's ground (farther only along OSM streets)")
parser.add_argument("--geo", type=Path, help="the GPS fit and OSM data (gps_fit.json, osm_roads.json, osm_buildings.json); default <sim_build>/../geo")
args = parser.parse_args()

SB, OUT = args.sim_build, args.out / "layout"
OUT.mkdir(parents=True, exist_ok=True)
R = 0.1  # raster (m)
kit = layout_kit.build_kit()
for name, folder in kit.items():
    dst = args.out / "library" / f"kit_{name}"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(folder, dst)

# ---------------------------------------------------------------- heights: a 0.1 m raster of the ground points
g = np.load(SB / "ground.npz")
coarse, cell, origin = g["height"], float(g["cell"]), g["origin_xy"].astype(np.float64)
nx, ny = int(coarse.shape[0] * cell / R), int(coarse.shape[1] * cell / R)
points = np.load(SB / "map_points.npz")["xyz"]
ground_pts = points[np.unpackbits(g["is_ground"])[: len(points)].astype(bool)]
gi = np.clip(((ground_pts[:, 0] - origin[0]) / R).astype(int), 0, nx - 1)
gj = np.clip(((ground_pts[:, 1] - origin[1]) / R).astype(int), 0, ny - 1)
flat = gi * ny + gj
count = np.bincount(flat, minlength=nx * ny)
Z = (np.bincount(flat, ground_pts[:, 2], nx * ny) / np.maximum(count, 1)).reshape(nx, ny)
Z[count.reshape(nx, ny) == 0] = np.nan
seen = ~np.isnan(Z)
# bridge the gaps between ground points (up to 0.4 m) from the nearest, then a 3 px median
dist_f, (fi, fj) = ndimage.distance_transform_edt(~seen, return_indices=True)
Z = np.where(dist_f <= 4, Z[fi, fj], np.nan)
Z = np.where(np.isnan(Z), Z, ndimage.median_filter(np.nan_to_num(Z), 3))
print(f"ground points on {seen.mean():.0%} of the raster, {(~np.isnan(Z)).mean():.0%} after bridging 0.4 m gaps")
seen = ~np.isnan(Z)
# the coarse grid, extended past what the lidar saw (smoothed heights of the nearest seen ground)
cvalid = ~np.isnan(coarse)
dist_c, (ci_, cj_) = ndimage.distance_transform_edt(~cvalid, return_indices=True)
w_ = cv2.GaussianBlur(cvalid.astype(np.float32), (0, 0), 4)
smooth_c = cv2.GaussianBlur(np.nan_to_num(coarse).astype(np.float32), (0, 0), 4) / np.maximum(w_, 1e-3)
coarse_ext = np.where(cvalid, coarse, np.where(w_ > 0.05, smooth_c, coarse[ci_, cj_]))
domain_c = cvalid | (dist_c * cell <= args.extend)
# the coarse grid on the fine raster (cell / R is 2.5: index, don't repeat)
fine_to_coarse_i = np.minimum(((np.arange(nx) + 0.5) * R / cell).astype(int), coarse.shape[0] - 1)
fine_to_coarse_j = np.minimum(((np.arange(ny) + 0.5) * R / cell).astype(int), coarse.shape[1] - 1)
on_fine = lambda a: a[np.ix_(fine_to_coarse_i, fine_to_coarse_j)]
# what the lidar says the ground is (ground_surface.expected_ground: a measured curb's side near it, else the rays'
# clear votes): no road is laid or left on what it calls sidewalk (vf06: the far curb's height test made a sloped
# sidewalk asphalt; vf07, vf08: road reaching onto the sidewalk)
from ground_surface import expected_ground  # noqa: E402

_exp_c, _exp_o, _exp_cell = expected_ground(args.out)
assert np.allclose(_exp_o, origin) and abs(_exp_cell - cell) < 1e-9 and _exp_c.shape == coarse.shape
EXP = on_fine(_exp_c)
# where the coarse grid saw no ground (under parked cars, in a lot) its extension was a blur of whatever ground lay
# 1 m+ away: 0.85 m over the real ground under obj0220, and the car settled on that leftover. There the fallback is
# the fine raster's own seen heights (the ground points), blurred over 1 m
seen_f = ~np.isnan(Z)
wf = cv2.GaussianBlur(seen_f.astype(np.float32), (0, 0), 10)
zf_blur = cv2.GaussianBlur(np.nan_to_num(Z).astype(np.float32), (0, 0), 10) / np.maximum(wf, 1e-6)
# (only within ~2 m of seen points: farther, the nearest point's height made steps that read as 157 raised docks)
Zc = np.where(on_fine(cvalid) | (wf <= 0.02), on_fine(coarse_ext), np.where(seen_f, Z, zf_blur))
domain = on_fine(domain_c)
print(f"height raster {nx}x{ny} at {R} m, {seen.mean():.0%} seen")


def to_px(xy):
    xy = np.asarray(xy, float)
    return (xy - origin) / R


def z_at(xy, fine=True):
    """Ground height at points (the 0.1 m raster where seen, else the extended coarse grid)."""
    p = np.floor(to_px(xy)).astype(int)
    i, j = np.clip(p[..., 0], 0, nx - 1), np.clip(p[..., 1], 0, ny - 1)
    z = Z[i, j] if fine else np.full(i.shape, np.nan)
    return np.where(np.isnan(z), Zc[i, j], z)


def in_region(xy):
    if not args.region:
        return True
    x0, y0, x1, y1 = args.region
    return x0 <= xy[0] <= x1 and y0 <= xy[1] <= y1


# ---------------------------------------------------------------- the pieces and their footprints
occupied = np.zeros((nx, ny), bool)  # ground pieces' footprints
owner = np.full((nx, ny), -1, np.int32)
top = np.full((nx, ny), np.nan, np.float32)  # the top of whatever ground piece covers a pixel
wall_px = np.zeros((nx, ny), bool)  # the walls' footprints (a sidewalk or road stops there)
pieces = []


def rect_px(center, x_dir, half_x, half_y, shrink=0.0):
    """The corners of an oriented rectangle in raster coordinates (cv2 order: (col=j, row=i))."""
    y_dir = np.array([-x_dir[1], x_dir[0]])
    hx, hy = max(half_x - shrink, 0.01), max(half_y - shrink, 0.01)
    c = [center + sx * hx * x_dir + sy * hy * y_dir for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    p = to_px(np.array(c))
    return np.round(p[:, ::-1]).astype(np.int32)


def footprint_mask(poly):
    lo = np.maximum(poly.min(0) - 1, 0)
    hi = np.minimum(poly.max(0) + 2, [ny, nx])
    m = np.zeros((hi[1] - lo[1], hi[0] - lo[0]), np.uint8)
    if m.size == 0:
        return None, None
    cv2.fillPoly(m, [poly - lo], 1)
    return (slice(lo[1], hi[1]), slice(lo[0], hi[0])), m.astype(bool)


def on_sidewalk(center, x_dir, half_x, half_y):
    """The share of the rectangle the lidar calls sidewalk (EXP == 2): a road slab may not cover it."""
    sl, m = footprint_mask(rect_px(center, x_dir, half_x, half_y, shrink=0.06))
    if sl is None:
        return 1.0
    v = (EXP[sl] == 2)[m]
    return float(v.mean()) if len(v) else 0.0


def free(center, x_dir, half_x, half_y):
    """True when the rectangle (shrunk 6 cm: neighbours may touch) covers no other ground piece or wall."""
    sl, m = footprint_mask(rect_px(center, x_dir, half_x, half_y, shrink=0.06))
    if sl is None:
        return False
    taken = (occupied[sl] | wall_px[sl])[m]
    return taken.mean() <= 0.02 if len(taken) else False


def plane_fit(center, x_dir, half_x, half_y, fallback, field=None, count=False):
    """The ground plane under a rectangle: z at its center and the slope (dz/dx, dz/dy), from the heights inside it
    (the seen raster Z, or `field`; shrunk 0.2 m off a curb or wall), outliers off the median by 5 cm dropped; flat
    at `fallback` without data. count=True adds how many samples it fitted."""
    field = Z if field is None else field
    y_dir = np.array([-x_dir[1], x_dir[0]])
    u = np.linspace(-1, 1, 7)
    sx, sy = np.meshgrid(u * max(half_x - 0.2, 0.05), u * max(half_y - 0.2, 0.05))
    xy = center + sx.ravel()[:, None] * x_dir + sy.ravel()[:, None] * y_dir
    p = np.floor(to_px(xy)).astype(int)
    ok = (p[:, 0] >= 0) & (p[:, 0] < nx) & (p[:, 1] >= 0) & (p[:, 1] < ny)
    z = np.full(len(xy), np.nan)
    z[ok] = field[p[ok, 0], p[ok, 1]]
    good = ~np.isnan(z)
    if good.sum() >= 6:
        med = np.median(z[good])
        good &= np.abs(z - med) < 0.05
    if good.sum() < 6:
        zc = z_at(center[None], fine=False)[0] if fallback is None else fallback
        return (float(zc), 0.0, 0.0, 0) if count else (float(zc), 0.0, 0.0)
    A = np.c_[xy[good] - center, np.ones(good.sum())]
    a, b, c = np.linalg.lstsq(A, z[good], rcond=None)[0]
    slope = np.hypot(a, b)
    if slope > 0.08:  # steeper than 8%: a ramp at most, keep the direction
        a, b = a * 0.08 / slope, b * 0.08 / slope
    return (float(c), float(a), float(b), int(good.sum())) if count else (float(c), float(a), float(b))


def frame(x_dir, grad):
    """A rotation whose x runs along x_dir (2D) up the ground's slope, z the ground's normal."""
    gx, gy = grad
    x = np.array([x_dir[0], x_dir[1], gx * x_dir[0] + gy * x_dir[1]])
    y0 = np.array([-x_dir[1], x_dir[0], -gx * x_dir[1] + gy * x_dir[0]])
    x /= np.linalg.norm(x)
    z = np.cross(x, y0)
    z /= np.linalg.norm(z)
    y = np.cross(z, x)
    return np.stack([x, y, z], 1)  # columns: the piece's axes in the world


# recorded vehicles (vehicle_space.py): a wall piece through one was not there (its bay was an opening the car stood in)
VEHICLES = vehicle_space.load_for(SB, args.out / "objects")
VEHICLE_CLEARED = []
BAY_H = layout_kit.H


def vehicle_hits(kind, anchor, rot, scale):
    """The vehicles a placed kit piece's solid passes through (its parts' corners: xy hull and height range)."""
    c = np.concatenate([np.concatenate(m).reshape(-1, 3) for _, m, _ in layout_kit.PIECES[kind]["parts"] if len(m)])
    w = (c * np.asarray(scale)) @ np.asarray(rot).T + np.asarray(anchor)
    from shapely.geometry import MultiPoint
    return vehicle_space.footprint_hits(np.asarray(MultiPoint(w[:, :2]).convex_hull.buffer(0).exterior.coords), w[:, 2].min(), w[:, 2].max(), VEHICLES)


def parked_against(anchor, rot, hit):
    """Every vehicle in this wall piece stands mostly in front of its street face (less than half its own length past
    it): the car is parked against the wall, its model reaching into the slab, not standing in an opening
    (aic_loop1's parking-floor back wall f099 was laid open over three cars parked nose-in against it)."""
    into = np.asarray(rot)[:2, 1] / np.linalg.norm(np.asarray(rot)[:2, 1])  # the kit's +y: from the street face in
    for v in VEHICLES:
        if v["id"] not in hit:
            continue
        hull = np.asarray(v["hull"])
        length = float(np.max(np.linalg.norm(hull[:, None] - hull[None], axis=2)))
        if float(np.max((hull - np.asarray(anchor[:2])) @ into)) >= 0.5 * length:
            return False
    return True


def add_piece(kind, anchor, rot, scale, tint, mark=None, primvars=None, finish=None, collider=True, part="ground"):
    """One placed kit piece: anchor = where its local origin goes, rot = 3x3 (columns = its axes), scale (sx, sy, sz).
    mark = (center, x_dir, half_x, half_y) marks its footprint as taken (ground pieces). A wall piece through a
    recorded vehicle becomes an open bay whose beam starts over the vehicle's top (the opening was at least that tall),
    or is not laid when no beam fits under the bay's top."""
    if part == "walls" and VEHICLES and (hit := vehicle_hits(kind, anchor, rot, scale)) and not parked_against(anchor, rot, hit):
        if not kind.startswith("wall_") or kind == "wall_corner":
            VEHICLE_CLEARED.append((kind, hit))
            return
        # the open bay's beam spans [beam_lo, H] of the kit's height: keep its top, start it over the vehicles' top
        beam_lo = min(float(np.concatenate(m).reshape(-1, 3)[:, 2].min()) for _, m, _ in layout_kit.PIECES["wall_open"]["parts"])
        top_z = anchor[2] + BAY_H * scale[2]
        under = max(v["zhi"] + 2 * v["tol"] for v in VEHICLES if v["id"] in hit)
        sz = min(scale[2], (top_z - under) / (BAY_H - beam_lo))
        anchor, scale = (*anchor[:2], top_z - BAY_H * sz), (*scale[:2], sz)
        if sz <= 0 or vehicle_hits("wall_open", anchor, rot, scale):
            VEHICLE_CLEARED.append((kind, hit))
            return
        VEHICLE_CLEARED.append((f"{kind} opened", hit))
        kind, collider, primvars = "wall_open", False, {}
    pieces.append({"kind": kind, "anchor": [float(v) for v in anchor], "rot": rot.tolist(), "scale": [float(v) for v in scale],
                   "tint": [float(v) for v in tint], "primvars": primvars or {}, "finish": finish, "part": part,
                   "collider": collider})
    if mark is not None:
        center, x_dir, hx, hy = mark
        sl, m = footprint_mask(rect_px(center, x_dir, hx, hy))
        if sl is not None:
            occupied[sl] |= m
            owner[sl][m] = len(pieces) - 1
            # the top's height over the footprint, for what sits on it (paint) and what fills next to it
            ii, jj = np.nonzero(m)
            xy = origin + (np.c_[ii + sl[0].start, jj + sl[1].start] + 0.5) * R
            n = rot[:, 2]
            zt = anchor[2] - ((xy[:, 0] - anchor[0]) * n[0] + (xy[:, 1] - anchor[1]) * n[1]) / n[2] if kind != "curb" else np.full(len(xy), anchor[2])
            top[ii + sl[0].start, jj + sl[1].start] = zt


# ---------------------------------------------------------------- the walls' lines (built first: ground stops at them)
walls = []
index_path = args.out / "facades" / "index.json"
decisions_path = args.out / "facade_materials.json"
decisions = json.loads(decisions_path.read_text())["facades"] if decisions_path.exists() else {}
if index_path.exists():
    for e in json.loads(index_path.read_text()):
        b = e["box"]
        f0, f1, n = np.array(b["front0"]), np.array(b["front1"]), np.array(b["normal"], float)
        walls.append({"id": e["id"], "f0": f0, "f1": f1, "f0_orig": f0.copy(), "normal": n / np.linalg.norm(n), "bottom": e["bottom"], "top": e["top"],
                      "open": e.get("open", []), "material": e.get("material", "concrete"), "tint": e.get("tint"),
                      "parts": e.get("parts", []), "decided": e.get("decided", False)})
        # the wall's footprint: its face back 0.3 m (pieces are laid against the face)
        poly = np.array([f0, f1, f1 - 0.3 * n, f0 - 0.3 * n])
        cv2.fillPoly(wall_px.view(np.uint8), [np.round(to_px(poly)[:, ::-1]).astype(np.int32)], 1)


def face_hits(w, s0, s1, band=0.1):
    """Lidar points on the wall's face (within `band` m of its line, 0.5-3 m over its foot) between s0 and s1 along it."""
    f0, f1 = w["f0"], w["f1"]
    L = float(np.linalg.norm(f1 - f0))
    along = (f1 - f0) / L
    lo, hi = np.minimum(f0, f1) - 2, np.maximum(f0, f1) + 2
    p = points[np.all((points[:, :2] >= lo) & (points[:, :2] <= hi), axis=1)]
    rel = p[:, :2] - f0
    sa, d, zr = rel @ along, rel @ w["normal"], p[:, 2] - w["bottom"]
    return int(np.sum((sa >= s0) & (sa <= s1) & (np.abs(d) < band) & (zr > 0.5) & (zr < 3.0)))


def dec_s(w, xy):
    """A point's s in the wall's decision coordinates (from its original front0)."""
    u = (w["f1"] - w["f0"]) / np.linalg.norm(w["f1"] - w["f0"])
    return float((np.asarray(xy) - w["f0_orig"]) @ u)


CARRIED = []  # (kept id, dropped id, what was carried)


def carry_decision(keep, cut, p0, p1):
    """The overlap's look follows both decisions, whichever line keeps the geometry: the shorter line (the finder's
    segment, the more local look) sets the material there, and every part and band either decided (a roll-up door,
    a base band) is kept, mapped onto the kept line (vf13: f017's stucco took f061's brick; f055 dropped f017's
    roll-up)."""
    dk, dc = dict(decisions.get(keep["id"], {})), decisions.get(cut["id"], {})
    k0, k1 = sorted((dec_s(keep, p0), dec_s(keep, p1)))
    Lk, Lc = np.linalg.norm(keep["f1"] - keep["f0"]), np.linalg.norm(cut["f1"] - cut["f0"])
    c0, c1 = sorted((dec_s(cut, p0), dec_s(cut, p1)))
    uc = (cut["f1"] - cut["f0"]) / Lc

    def mapped(span):
        a_, b_ = max(span[0], c0), min(span[1], c1)
        if b_ <= a_:
            return None
        return sorted((dec_s(keep, cut["f0_orig"] + uc * a_), dec_s(keep, cut["f0_orig"] + uc * b_)))

    parts = []
    # a material only from a decision made by looking (not an auto colour guess), over a bay's width or more
    if Lc < Lk and dc.get("material") and k1 - k0 >= 1.5:
        parts.append({"s": [k0, k1], "material": dc["material"], "tint": dc.get("tint") or cut.get("tint"), "from": cut["id"]})
    own = list(dk.get("parts", []))
    parts += own
    for q in dc.get("parts", []):
        m_ = mapped(q["s"])
        if m_:
            parts.append(dict(q, s=m_, **{"from": cut["id"]}))
    bands = list(dk.get("bands", []))
    for q in dc.get("bands", []):
        m_ = mapped(q["s"]) if q.get("s") is not None else [k0, k1]
        if m_:
            bands.append(dict(q, s=m_, **{"from": cut["id"]}))
    if Lc >= Lk and dk.get("material") is None and dc.get("material"):
        dk["material"], dk["tint"] = dc["material"], dc.get("tint")
    dk["parts"], dk["bands"] = parts, bands
    decisions[keep["id"]] = dk
    uk = (keep["f1"] - keep["f0"]) / Lk
    at = lambda q: (keep["f0_orig"] + uk * (q["s"][0] + q["s"][1]) / 2).round(2).tolist()
    # what the laid bays must show there (facade_decision_check.py reads it): the overlap's material at its middle
    # (unless a part of the kept line's own says otherwise there) and each carried part at its middle
    expect = []
    for q in parts:
        mid_ = (q["s"][0] + q["s"][1]) / 2
        if q["s"][1] - q["s"][0] < 1.5 or any(o["s"][0] <= mid_ < o["s"][1] for o in own if q["s"] == [k0, k1]):
            continue  # under a bay's width, or the kept line's own part says what is there
        if q.get("from") == cut["id"]:
            expect.append({"at": at(q), "z": None if q.get("top") is None else q["top"] / 2, "material": q["material"], "what": f"{cut['id']} part" if q["s"] != [k0, k1] else f"{cut['id']} material"})
    for q in bands:
        if q.get("from") == cut["id"] and q["s"][1] - q["s"][0] >= 1.5:
            expect.append({"at": at(q), "z": (q["z"][0] + q["z"][1]) / 2, "material": q["material"], "what": f"{cut['id']} band"})
    CARRIED.append({"kept": keep["id"], "dropped": cut["id"], "span": [round(k0, 2), round(k1, 2)], "expect": expect})


def drop_duplicate_walls(walls, gap=1.0, min_overlap=1.0):
    """Two facade lines on one wall (the finder gives a long fit and the segments it covers: f008/f014 4-12 cm apart,
    both laying bays, fought on screen): where two near-parallel lines within `gap` m overlap along by more than
    `min_overlap` m, the one on the lidar face (more points within 10 cm of its line there) keeps the span and the
    other is cut back to what lies outside it (split in two when it reaches past both ends, dropped when nothing over
    0.8 m is left). Returns the walls and [(kept, cut, overlap m)]."""
    out, cuts = list(walls), []
    changed = True
    while changed:
        changed = False
        for i in range(len(out)):
            for j in range(len(out)):
                if i == j:
                    continue
                A, B = out[i], out[j]
                La, Lb = np.linalg.norm(A["f1"] - A["f0"]), np.linalg.norm(B["f1"] - B["f0"])
                if La < 0.8 or Lb < 0.8 or La < Lb:
                    continue
                ua, ub = (A["f1"] - A["f0"]) / La, (B["f1"] - B["f0"]) / Lb
                if abs(ua @ ub) < np.cos(np.radians(10)):
                    continue
                n = np.array([-ua[1], ua[0]])
                if max(abs((B["f0"] - A["f0"]) @ n), abs((B["f1"] - A["f0"]) @ n)) > gap:
                    continue
                tb = sorted(((B["f0"] - A["f0"]) @ ua, (B["f1"] - A["f0"]) @ ua))
                o0, o1 = max(0.0, tb[0]), min(La, tb[1])
                if o1 - o0 < min_overlap:
                    continue
                # B's own s of the overlap
                sb = sorted(((A["f0"] + ua * o0 - B["f0"]) @ ub, (A["f0"] + ua * o1 - B["f0"]) @ ub))
                ha, hb = face_hits(A, o0, o1), face_hits(B, max(0.0, sb[0]), min(Lb, sb[1]))
                keep, cut = (A, B) if ha >= hb else (B, A)
                carry_decision(keep, cut, A["f0"] + ua * o0, A["f0"] + ua * o1)
                Lc = np.linalg.norm(cut["f1"] - cut["f0"])
                uc = (cut["f1"] - cut["f0"]) / Lc
                k0, k1 = sorted(((A["f0"] + ua * o0 - cut["f0"]) @ uc, (A["f0"] + ua * o1 - cut["f0"]) @ uc))
                pieces_ = []
                if k0 > 0.8:
                    pieces_.append((0.0, k0))
                if Lc - k1 > 0.8:
                    pieces_.append((k1, Lc))
                rest = []
                for a_, b_ in pieces_:
                    w2 = dict(cut)
                    w2["f0"], w2["f1"] = cut["f0"] + uc * a_, cut["f0"] + uc * b_
                    rest.append(w2)
                cuts.append((keep["id"], cut["id"], round(float(o1 - o0), 1)))
                out = [w for w in out if w is not cut] + rest
                changed = True
                break
            if changed:
                break
    return out, cuts


walls, DUP_CUTS = drop_duplicate_walls(walls)
print(f"duplicate wall lines: {len(DUP_CUTS)} spans cut off the line not on the lidar face ({sum(c[2] for c in DUP_CUTS):.0f} m)")
wall_px[:] = False
for w in walls:
    poly = np.array([w["f0"], w["f1"], w["f1"] - 0.3 * w["normal"], w["f0"] - 0.3 * w["normal"]])
    cv2.fillPoly(wall_px.view(np.uint8), [np.round(to_px(poly)[:, ::-1]).astype(np.int32)], 1)


def wall_between(a, b, bottom, band=0.15, slot=0.25):
    """The lidar saw a face along the whole segment a-b: most of its slots hold points within `band` m of it, 0.5-3 m
    over `bottom`."""
    L = float(np.linalg.norm(b - a))
    along = (b - a) / L
    lo, hi = np.minimum(a, b) - 1, np.maximum(a, b) + 1
    p = points[np.all((points[:, :2] >= lo) & (points[:, :2] <= hi), axis=1)]
    rel = p[:, :2] - a
    s, d, zr = rel @ along, np.abs(rel @ np.array([-along[1], along[0]])), p[:, 2] - bottom
    on = (s >= 0) & (s <= L) & (d < band) & (zr > 0.5) & (zr < 3.0)
    slots = np.unique(np.floor(s[on] / slot)).size
    return slots >= 0.5 * max(1, int(np.ceil(L / slot)))


def join_corners(walls, reach=2.0):
    """Walls joined where they meet, never a gap. Wall ends within `reach` m of each other (chained) are one joint;
    the joint's point is where the walls' lines meet best (least squares over the lines ending there; the ends' mean
    when they are all parallel). Each end moves along its own line to the point nearest it, and where that still
    misses the joint's point (walls side by side, a setback) a short return wall closes the rest. Returns the joints
    made: (wall ids and ends, what, largest gap m)."""
    ends = [(i, e) for i in range(len(walls)) for e in ("f0", "f1")]
    xy = np.array([walls[i][e] for i, e in ends])
    parent = list(range(len(ends)))

    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for a, b in cKDTree(xy).query_pairs(reach):
        if ends[a][0] != ends[b][0]:
            parent[root(a)] = root(b)
    # farther apart (up to two kit bays) at a setback: two parallel walls, one's end mostly across from the other's
    # (a step back in the frontage, not a gap along it), with the lidar's wall all along the line between the ends (its
    # side wall; nothing stands across an alley or a driveway)
    def unit(w):
        return (w["f1"] - w["f0"]) / np.linalg.norm(w["f1"] - w["f0"])

    for a, b in cKDTree(xy).query_pairs(2 * layout_kit.W):
        wa, wb = walls[ends[a][0]], walls[ends[b][0]]
        if ends[a][0] == ends[b][0] or root(a) == root(b) or np.linalg.norm(xy[a] - xy[b]) <= reach:
            continue
        ua, step = unit(wa), xy[b] - xy[a]
        if abs(ua @ unit(wb)) < np.cos(np.deg2rad(15)) or abs(step @ ua) >= abs(step @ np.array([-ua[1], ua[0]])):
            continue
        if wall_between(xy[a], xy[b], min(wa["bottom"], wb["bottom"])):
            parent[root(a)] = root(b)
    groups = {}
    for k in range(len(ends)):
        groups.setdefault(root(k), []).append(k)
    joins, returns = [], []
    for members in groups.values():
        if len({ends[k][0] for k in members}) < 2:
            continue
        # least-squares meeting point of the lines (each line: n . x = n . p)
        A, rhs = [], []
        for k in members:
            w = walls[ends[k][0]]
            d = w["f1"] - w["f0"]
            n = np.array([-d[1], d[0]]) / np.linalg.norm(d)
            A.append(n)
            rhs.append(n @ w[ends[k][1]])
        A, rhs = np.array(A), np.array(rhs)
        mean = xy[members].mean(0)
        sv = np.linalg.svd(A, compute_uv=False)
        point = np.linalg.lstsq(A, rhs, rcond=None)[0] if len(sv) > 1 and sv[-1] > 0.3 else mean
        if np.linalg.norm(point - mean) > reach:
            point = mean
        gap = float(max(np.linalg.norm(xy[k] - point) for k in members))
        for k in members:
            i, e = ends[k]
            w = walls[i]
            d = (w["f1"] - w["f0"]) / np.linalg.norm(w["f1"] - w["f0"])
            other = w["f1" if e == "f0" else "f0"]
            on_line = w["f0"] + d * ((point - w["f0"]) @ d)
            if np.linalg.norm(on_line - other) < 0.5:
                continue  # would shrink the wall to nothing
            w[e] = on_line
            if np.linalg.norm(point - on_line) > 0.02:
                dd = (point - on_line) / np.linalg.norm(point - on_line)
                n = np.array([-dd[1], dd[0]])
                if n @ w["normal"] < 0:
                    n = -n
                returns.append({"id": f"{w['id']}_r{len(returns)}", "f0": on_line.copy(), "f1": point.copy(), "f0_orig": on_line.copy(),
                                "normal": n, "bottom": w["bottom"], "top": w["top"], "open": [], "material": w["material"],
                                "tint": w["tint"], "parts": [], "decided": False, "of": w["id"]})
        joins.append(([f"{walls[ends[k][0]]['id']}.{ends[k][1]}" for k in members], "corner" if len(sv) > 1 and sv[-1] > 0.3 else "collinear", round(gap, 2)))
    walls += returns
    return joins


# docks from dock.py (model/dock/docks.json): its platforms and pillars are its solids, so nothing is laid under
# them; the walls it opened (a covered dock, an arcade) run open below its beam; its ceilings replace our canopies
docks_path = args.out / "dock" / "docks.json"
DOCKS = json.loads(docks_path.read_text()) if docks_path.exists() else {}
for w in walls:
    w["open"] = list(w["open"]) + [list(sp) for sp in DOCKS.get("open", {}).get(w["id"], [])]
joins = join_corners(walls)
wall_px[:] = False
for w in walls:
    poly = np.array([w["f0"], w["f1"], w["f1"] - 0.3 * w["normal"], w["f0"] - 0.3 * w["normal"]])
    cv2.fillPoly(wall_px.view(np.uint8), [np.round(to_px(poly)[:, ::-1]).astype(np.int32)], 1)
dock_px = np.zeros((nx, ny), np.uint8)
for item in DOCKS.get("platforms", []) + DOCKS.get("pillars", []):
    cv2.fillPoly(dock_px, [np.round(to_px(np.array(item["corners"]))[:, ::-1]).astype(np.int32)], 1)
dock_px = dock_px.astype(bool)
occupied |= dock_px
if DOCKS:
    print(f"docks.json: {len(DOCKS.get('platforms', []))} platforms, {len(DOCKS.get('pillars', []))} pillars left to dock.py, "
          f"walls opened {sorted(DOCKS.get('open', {}))}")
print(f"walls: {len(walls)} wall lines ({sum('of' in w for w in walls)} returns), {sum(j[1] == 'corner' for j in joins)} corners and {sum(j[1] == 'collinear' for j in joins)} side-by-side ends joined")

# ---------------------------------------------------------------- curb polylines
data = json.loads((args.out / "ground" / "curbs.json").read_text())
runs = [np.array(r, float) for r in data["curbs"]]
paint_names = data["paint_names"]


# coloured paint the lidar and the photos see along a curb (ground_paint.py's lines within 0.75 m of it, parallel to
# it): the curb's own paint, where ground_labels.py's per-run vote missed a stretch (vf18's near yellow curb)
_CURB_PAINT = []
if (SB / "model" / "ground" / "intensity.npz").exists() or (args.out / "ground" / "intensity.npz").exists():
    try:
        from ground_paint import paint_components

        _walk = np.load(SB / "traj.npz")["T_map_cam"][::20, :2, 3]
        _CURB_PAINT = [c_ for c_ in paint_components(SB, near=_walk)[0] if c_["shape"] == "line" and c_["color"] in ("yellow", "red", "blue")]
    except FileNotFoundError:
        _CURB_PAINT = []


def curb_paint_seen(mid, d):
    """The colour of a painted line running along this curb stretch (its axis within 25 degrees, the stretch's middle
    within 0.75 m across and inside its length), or None."""
    for c_ in _CURB_PAINT:
        c0, ax, L, w = c_["rect"]
        off = mid - c0
        if abs(ax @ d) >= 0.9 and abs(off @ np.array([-ax[1], ax[0]])) <= 0.75 and abs(off @ ax) <= L / 2 + 0.3:
            return c_["color"]
    return None


def chain(runs):
    """Runs that continue each other (an end within 2.5 m of a start, heading and sidewalk side agreeing) as one line."""
    runs = [r for r in runs if len(r) >= 2]
    merged = True
    while merged:
        merged = False
        for a in range(len(runs)):
            for b in range(len(runs)):
                if a == b:
                    continue
                ra, rb = runs[a], runs[b]
                gap = rb[0, :2] - ra[-1, :2]
                da = ra[-1, :2] - ra[max(0, len(ra) - 4), :2]
                db = rb[min(len(rb) - 1, 3), :2] - rb[0, :2]
                if np.linalg.norm(gap) > 2.5 or np.linalg.norm(da) < 1e-6 or np.linalg.norm(db) < 1e-6:
                    continue
                cos = da @ db / np.linalg.norm(da) / np.linalg.norm(db)
                if cos > 0.87 and ra[-1, 4:6] @ rb[0, 4:6] > 0.7 and (np.linalg.norm(gap) < 0.6 or gap @ da / np.linalg.norm(da) > 0.5 * np.linalg.norm(gap)):
                    runs[a] = np.vstack([ra, rb])
                    runs.pop(b)
                    merged = True
                    break
            if merged:
                break
    return runs


def simplify(xy, tol):
    """Douglas-Peucker: the indices kept."""
    keep = [0, len(xy) - 1]
    stack = [(0, len(xy) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        d = xy[b] - xy[a]
        L = np.linalg.norm(d)
        seg = xy[a + 1 : b] - xy[a]
        dist = np.abs(seg[:, 0] * d[1] - seg[:, 1] * d[0]) / L if L > 1e-9 else np.linalg.norm(seg, axis=1)
        k = int(np.argmax(dist))
        if dist[k] > tol:
            keep.append(a + 1 + k)
            stack += [(a, a + 1 + k), (a + 1 + k, b)]
    return sorted(set(keep))


def dedupe(runs, near=0.5):
    """The walk passes some curbs twice and the rays find the same curb from both: points within `near` of a longer
    run's are dropped, and a run is split where that leaves a gap."""
    runs = sorted(runs, key=len, reverse=True)
    kept, pts = [], np.zeros((0, 2))
    for run in runs:
        drop = cKDTree(pts).query(run[:, :2])[0] < near if len(pts) else np.zeros(len(run), bool)
        cut = np.split(np.arange(len(run)), np.nonzero(np.diff(drop.astype(int)))[0] + 1)
        for idx in cut:
            if not drop[idx[0]] and len(idx) >= 4:
                kept.append(run[idx])
                pts = np.vstack([pts, run[idx, :2]])
    return kept


def near_wall(run, gap=1.0):
    """Share of a run's points within `gap` m of a facade's street face: a step there is the building's (a dock, an
    entrance), not the street's curb."""
    if not walls:
        return 0.0
    hit = np.zeros(len(run), bool)
    for w in walls:
        d = w["f1"] - w["f0"]
        L = np.linalg.norm(d)
        t = np.clip((run[:, :2] - w["f0"]) @ d / L**2, 0, 1)
        hit |= np.linalg.norm(run[:, :2] - (w["f0"] + t[:, None] * d), axis=1) < gap
    return hit.mean()


building_steps = []
lines = []
for run in dedupe(chain(runs)):
    if near_wall(run) > 0.5:
        building_steps.append(run)
        continue
    # resample every 0.25 m along the run, smooth over ~2 m (the points are 0.5 m apart on a 0.1 m raster)
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(run[:, :2], axis=0), axis=1))]
    if along[-1] < 1.5:
        continue
    s = np.arange(0, along[-1] + 1e-6, 0.25)
    res = np.stack([np.interp(s, along, run[:, k]) for k in range(6)], 1)
    k = max(1, int(round(2.0 / 0.25)))  # +-2 m
    pad = np.pad(res, ((k, k), (0, 0)), mode="edge")
    kern = np.ones(2 * k + 1) / (2 * k + 1)
    sm = np.stack([np.convolve(pad[:, c], kern, mode="valid") for c in range(6)], 1)
    sm[0], sm[-1] = res[0], res[-1]
    paint = np.round(np.interp(s, along, run[:, 6])).astype(int)
    keep = simplify(sm[:, :2], 0.15)
    lines.append({"xy": sm[keep, :2], "top": sm[keep, 2], "bot": sm[keep, 3], "inward": sm[keep, 4:6], "s": s[keep],
                  "paint_s": s, "paint": paint, "length": float(s[-1])})
print(f"curb lines: {len(runs)} runs -> {len(lines)} lines ({len(building_steps)} runs along a building's face left out: its steps), {sum(l['length'] for l in lines):.0f} m, "
      f"{sum(len(l['xy']) - 1 for l in lines)} straight segments")

# colors the camera saw: each surface's median voxel color (tints toward it)
cvox = np.load(SB / "colored_voxels.npz")
vxyz, vrgb = cvox["xyz"], cvox["rgb"]
labels = np.load(args.out / "ground" / "labels.npz")["labels"]
vi = np.clip(np.floor((vxyz[:, 0] - origin[0]) / cell).astype(int), 0, coarse.shape[0] - 1)
vj = np.clip(np.floor((vxyz[:, 1] - origin[1]) / cell).astype(int), 0, coarse.shape[1] - 1)
on_ground = np.abs(vxyz[:, 2] - np.nan_to_num(coarse[vi, vj], nan=-99)) < 0.08
photo = {k: np.median(vrgb[on_ground & (labels[vi, vj] == lab)], 0) for k, lab in (("road", 1), ("sidewalk", 2))}


def toward(mean, target, strength):
    return np.asarray(mean, float) + (np.asarray(target, float) - np.asarray(mean, float)) * strength


# the concrete a stop darker than its photographed median: through the scene's AgX tone curve (ambient 1.3) the
# sidewalk rendered ~15% over the real frames' ground (r14: sim/real medians 128/110, 179/162, 167/133)
TINT = {
    "slab": toward((150, 148, 144), photo["sidewalk"], 0.85) * 0.87,
    "asphalt": toward((95, 95, 92), photo["road"], 0.55),
    "curb": toward((150, 148, 144), photo["sidewalk"], 0.85) * 0.87,
}
# colour factors measured against the real frames (material_match.json), kept with the decisions so a regenerated
# layout keeps them: ground_materials.json "factors" {look: k or [kr, kg, kb]}
_gm = args.out / "ground_materials.json"
for look_, k_ in (json.loads(_gm.read_text()).get("factors", {}) if _gm.exists() else {}).items():
    if look_ in TINT:
        TINT[look_] = np.clip(np.asarray(TINT[look_], float) * np.asarray(k_, float), 0, 255)
PAINT = {"yellow": (225, 185, 40), "red": (175, 40, 35), "white": (225, 225, 220), "blue": (40, 80, 170)}
print("tints " + ", ".join(f"{k} {[round(v) for v in t]}" for k, t in TINT.items()))


def segments(line):
    """(start xy, end xy, unit direction, inward normal, s0, s1, top0, top1, bot0, bot1) per straight segment."""
    out = []
    for k in range(len(line["xy"]) - 1):
        a, b = line["xy"][k], line["xy"][k + 1]
        d = b - a
        L = np.linalg.norm(d)
        if L < 0.05:
            continue
        d /= L
        n = np.array([-d[1], d[0]])
        if n @ (line["inward"][k] + line["inward"][k + 1]) < 0:
            n = -n
        out.append((a, b, d, n, line["s"][k], line["s"][k + 1], line["top"][k], line["top"][k + 1], line["bot"][k], line["bot"][k + 1]))
    return out


def march(start, direction, reach, step=0.06, stop_unknown=0.5, stop_sidewalk=False):
    """How far from `start` along `direction` the ground goes on without a step (a rise or drop of `step` m within
    0.3 m: the far curb, a dock, a building's entrance), a wall, or `stop_unknown` m of unseen ground."""
    s = np.arange(0, reach, R)
    xy = start + s[:, None] * direction
    p = np.floor(to_px(xy)).astype(int)
    inside = (p[:, 0] >= 0) & (p[:, 0] < nx) & (p[:, 1] >= 0) & (p[:, 1] < ny)
    end = int(np.argmin(inside)) if not inside.all() else len(s)
    p, s = p[:end], s[:end]
    if len(s) < 4:
        return 0.0
    z = Z[p[:, 0], p[:, 1]]
    unknown = np.isnan(z)
    zs = ndimage.median_filter(pd_fill(z), 5)
    dz = np.zeros(len(s))
    dz[:-3] = np.abs(zs[3:] - zs[:-3])
    run_unknown = (ndimage.uniform_filter1d(unknown.astype(float), max(1, int(stop_unknown / R)), origin=-(int(stop_unknown / R) // 2)) > 0.99
                   if stop_unknown else np.zeros(len(s), bool))
    stop = wall_px[p[:, 0], p[:, 1]] | ~ALLOWED[p[:, 0], p[:, 1]] | (dz > step) | run_unknown
    if stop_sidewalk:  # the road ends where the lidar says sidewalk
        stop |= EXP[p[:, 0], p[:, 1]] == 2
    return float(s[int(np.argmax(stop))]) if stop.any() else float(s[-1] + R)


def pd_fill(z):
    """NaNs along a profile take the last known value (the first known one before any)."""
    z = z.copy()
    ok = ~np.isnan(z)
    if not ok.any():
        return np.zeros_like(z)
    idx = np.where(ok, np.arange(len(z)), 0)
    np.maximum.accumulate(idx, out=idx)
    z = z[idx]
    z[: np.argmax(ok)] = z[np.argmax(ok)]
    return z


# where ground may be drawn at all: within --extend m of the lidar's ground, or on an OSM street (its carriageway,
# lanes x 3.5 m, plus 2 m a side), never inside an OSM building footprint the lidar saw no ground in (the buildings
# layer stands there). 5,008 m2 of ground lay more than 20 m from any lidar ground point (topdown_check)
ALLOWED = domain.copy()
_geo = args.geo or (SB.resolve().parent / "geo")
try:
    from shapely.geometry import LineString as _LS, Polygon as _PG
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sky"))
    if (_geo / "osm_roads.json").exists() and (_geo / "gps_fit.json").exists():
        from osm_roads import Streets
        for way in Streets(_geo).ways:
            lanes = float(way.get("lanes") or 2)
            band = _LS(way["xy"]).buffer(lanes * 3.5 / 2 + 2.0)  # round ends: an intersection's corners and its crosswalks are covered
            for g_ in getattr(band, "geoms", [band]):
                cv2.fillPoly(ALLOWED.view(np.uint8), [np.round(to_px(np.array(g_.exterior.coords))[:, ::-1]).astype(np.int32)], 1)
    if (_geo / "osm_buildings.json").exists() and (_geo / "gps_fit.json").exists():
        from far_buildings import footprints_in_map
        foot = np.zeros((nx, ny), np.uint8)
        for _, xy_ in footprints_in_map(_geo):
            cv2.fillPoly(foot, [np.round(to_px(xy_)[:, ::-1]).astype(np.int32)], 1)
        ALLOWED &= ~(foot.astype(bool) & ~on_fine(cvalid))
    print(f"ground allowed on {ALLOWED.mean() * nx * ny * R * R:,.0f} m2 (within {args.extend:g} m of lidar ground, OSM streets, no unseen footprint)")
except Exception as e:  # noqa: BLE001 - no OSM: the lidar distance alone
    print(f"OSM clip skipped ({e}); ground within {args.extend:g} m of lidar ground")
# the sidewalk as one smooth surface from the points (a robust 0.9 m median, then a 0.3 m blur over the seen ground):
# a slab takes its plane from it, so neighbours meet flush, unless the points show the slab itself stepped or tilted
# off it by 1.5 cm or more at an edge (heaved by a root, sunk, cracked): then its own fit (HEAVE, heave.json)
_seen = ~np.isnan(Z)
_, (_si, _sj) = ndimage.distance_transform_edt(~_seen, return_indices=True)
_med = ndimage.median_filter(Z[_si, _sj].astype(np.float32), 9)
_w = cv2.GaussianBlur(_seen.astype(np.float32), (0, 0), 3)
S_SW = np.where(_seen, cv2.GaussianBlur(np.where(_seen, _med, 0).astype(np.float32), (0, 0), 3) / np.maximum(_w, 1e-6), np.nan)
HEAVE_STEP = 0.015
HEAVED = []
CURB_W, SLAB, LANE = 0.15, 1.5, 3.0
sidewalk_zone = np.zeros((nx, ny), bool)  # from each curb back to the building, where a wall is in reach
leftovers = []
DEBUG, REJ = [], []
counts = {}

if args.only != "walls":
    # ---- curbs: 1 m pieces along each straight segment, trimmed at a bend so neighbours don't overlap. Each piece's
    # top and the road's foot are the medians of the curb's own measured cross-sections within 0.6 m (curbs.json, not
    # the 2 m-smoothed line: a 1.5 m curb cut vanished in it), and its height decides its kind: under 4 cm flush (a
    # ramp where vertical curb flanks it on the line within 6 m), 4-10 cm rolled (mountable), 10-22 cm vertical,
    # over 22 cm high (a ledge a cart cannot climb); flush and rolled are laid as kit_curb_rolled
    RP = np.array([p_[:4] for r_ in runs for p_ in r_], float)
    rp_tree = cKDTree(RP[:, :2])
    CURB_STRETCHES = []

    def curb_class(h):
        return "flush" if h < 0.04 else "rolled" if h < 0.10 else "vertical" if h < 0.22 else "high"

    for line in lines:
        segs = segments(line)
        for si, (a, b, d, n, s0, s1, t0, t1, b0, b1) in enumerate(segs):
            L = np.linalg.norm(b - a)
            # trim at each end by the bend there (the inner corner of two curb pieces would overlap)
            trims = []
            for other, at_start in ((segs[si - 1] if si > 0 else None, True), (segs[si + 1] if si + 1 < len(segs) else None, False)):
                if other is None:
                    trims.append(0.0)
                    continue
                ang = abs(np.arctan2(d[0] * other[2][1] - d[1] * other[2][0], d @ other[2]))
                trims.append(min(CURB_W * np.tan(ang / 2), 0.3))
            usable = L - sum(trims)
            if usable < 0.1:
                continue
            m = max(1, int(np.ceil(usable / 1.0)))
            pitch = usable / m
            for k in range(m):
                c0 = trims[0] + k * pitch
                mid = a + d * (c0 + pitch / 2)
                if not in_region(mid):
                    continue
                f = (c0 + pitch / 2) / L
                z_top = t0 + (t1 - t0) * f
                near_ = rp_tree.query_ball_point(mid, 0.6)
                foot_ = b0 + (b1 - b0) * f
                if len(near_) >= 1:
                    z_top, foot_ = float(np.median(RP[near_, 2])), float(np.median(RP[near_, 3]))
                height_ = max(0.0, z_top - foot_)
                slope = (t1 - t0) / L
                rot = frame(d, (slope * d[0], slope * d[1]))
                # the local y axis must point to the sidewalk
                if rot[:2, 1] @ n < 0:
                    rot = frame(-d, (slope * d[0], slope * d[1]))
                at = s0 + (c0 + pitch / 2)
                paint = paint_names[int(line["paint"][np.argmin(np.abs(line["paint_s"] - at))])]
                if paint == "plain":
                    paint = curb_paint_seen(mid, d) or paint
                tint = PAINT.get(paint, TINT["curb"])
                cls_ = curb_class(height_)
                add_piece("curb" if cls_ in ("vertical", "high") else "curb_rolled", (*mid, z_top), rot, (pitch, 1, 1), tint,
                          mark=(mid + n * CURB_W / 2, d, pitch / 2, CURB_W / 2))
                CURB_STRETCHES.append({"at": [round(float(mid[0]), 2), round(float(mid[1]), 2)], "toward_sidewalk": [round(float(n[0]), 3), round(float(n[1]), 3)],
                                       "top": round(z_top, 3), "foot": round(foot_, 3), "height": round(height_, 3), "class": cls_,
                                       "measured": len(near_) >= 1, "line_s": round(float(at), 2), "line": id(line)})
                counts["curb"] = counts.get("curb", 0) + 1
    # a flush stretch with vertical curb on its line within 6 m each side is a ramp (a curb cut at a crossing)
    by_line = {}
    for st_ in CURB_STRETCHES:
        by_line.setdefault(st_["line"], []).append(st_)
    for sts in by_line.values():
        for st_ in sts:
            if st_["class"] == "flush":
                lo_ = [o for o in sts if o["class"] in ("vertical", "high") and 0 < st_["line_s"] - o["line_s"] <= 6]
                hi_ = [o for o in sts if o["class"] in ("vertical", "high") and 0 < o["line_s"] - st_["line_s"] <= 6]
                if lo_ and hi_:
                    st_["class"] = "ramp"
    for st_ in CURB_STRETCHES:
        st_.pop("line")
    import collections as _co
    print("curb stretches: " + ", ".join(f"{k} {v}" for k, v in _co.Counter(st_["class"] for st_ in CURB_STRETCHES).items()))

    # ---- the flow: a smooth direction field over the ground from the curb lines and the building lines, so the slabs'
    # joints turn gradually where curb and wall disagree (never two tilings meeting at an angle). Each line sample
    # votes its direction as (cos 4a, sin 4a) (a square slab looks the same turned 90 degrees), weighted by
    # 1 / (distance + 0.5)^2 over its 8 nearest samples, on a 0.5 m grid, smoothed over 1.5 m
    FG = 0.5
    samples, angles = [], []
    for line in lines:
        for a_, b_, d_, *_ in segments(line):
            for t_ in np.arange(0, np.linalg.norm(b_ - a_), 0.5):
                samples.append(a_ + d_ * t_)
                angles.append(np.arctan2(d_[1], d_[0]))
    for w in walls:
        dw = w["f1"] - w["f0"]
        Lw = np.linalg.norm(dw)
        for t_ in np.arange(0, Lw, 0.5):
            samples.append(w["f0"] + dw * t_ / max(Lw, 1e-6))
            angles.append(np.arctan2(dw[1], dw[0]))
    fnx, fny = int(np.ceil(nx * R / FG)), int(np.ceil(ny * R / FG))
    gx, gy = np.meshgrid(origin[0] + (np.arange(fnx) + 0.5) * FG, origin[1] + (np.arange(fny) + 0.5) * FG, indexing="ij")
    dist_s, idx_s = cKDTree(np.array(samples)).query(np.c_[gx.ravel(), gy.ravel()], k=8)
    w_s = 1 / (dist_s + 0.5) ** 2
    ang = np.array(angles)[idx_s]
    fc = cv2.GaussianBlur(((w_s * np.cos(4 * ang)).sum(1) / w_s.sum(1)).reshape(fnx, fny).astype(np.float32), (0, 0), 3)
    fs = cv2.GaussianBlur(((w_s * np.sin(4 * ang)).sum(1) / w_s.sum(1)).reshape(fnx, fny).astype(np.float32), (0, 0), 3)
    FLOW = np.arctan2(fs, fc) / 4  # the field's angle, modulo 90 degrees

    def flow_dir(xy, near):
        """The field's direction at xy, the one of its four (90 degrees apart) closest to `near`."""
        i_ = int(np.clip((xy[0] - origin[0]) / FG, 0, fnx - 1))
        j_ = int(np.clip((xy[1] - origin[1]) / FG, 0, fny - 1))
        a0 = FLOW[i_, j_]
        an = np.arctan2(near[1], near[0])
        a0 += np.round((an - a0) / (np.pi / 2)) * (np.pi / 2)
        return np.array([np.cos(a0), np.sin(a0)])

    # ---- sidewalk slabs in rows behind each curb, out to the building line, a step, or unseen ground
    def lay_rows(line, side, unit, reach, kind, tint, start_off):
        """Rows of `unit` m slabs on one side of the line (side +1 = sidewalk/inward, -1 = street)."""
        segs = segments(line)
        for a, b, d, n, s0, s1, t0, t1, b0, b1 in segs:
            L = np.linalg.norm(b - a)
            m = max(1, int(round(L / unit)))
            pitch = L / m
            for k in range(m):
                c = a + d * (k + 0.5) * pitch
                if not in_region(c):
                    continue
                # how far the surface goes here: the least of three marches across this column
                # (from 0.3 m on: the first 0.3 m is the curb's own step in the 0.1 m raster)
                widths = [0.3 + march(a + d * (k + q) * pitch + side * n * (start_off + 0.3), side * n, reach,
                                      stop_unknown=0.5 if side > 0 else 0, stop_sidewalk=side < 0) for q in (0.1, 0.5, 0.9)]
                width = min(widths)
                if side > 0:
                    # a sidewalk runs to the building: when the wall is within 2 m past where the march stopped (a
                    # planter, a ragged patch of unseen ground at the foot), the slabs go on to it
                    to_wall = min(0.3 + march(a + d * (k + q) * pitch + side * n * (start_off + 0.3), side * n, reach, step=99, stop_unknown=0) for q in (0.05, 0.5, 0.95)) - 0.05
                    # ...but never over a step (a dock, an entrance): only unseen ground is bridged
                    no_step = min(0.3 + march(a + d * (k + q) * pitch + side * n * (start_off + 0.3), side * n, reach, stop_unknown=0) for q in (0.05, 0.5, 0.95))
                    # (any distance within reach: the rows, not a traced leftover, fill the sidewalk to the wall: vf21)
                    if to_wall < reach and no_step >= to_wall - 0.1:
                        width = to_wall
                    if to_wall < reach:
                        # between the curb and the wall is sidewalk, whatever fills it (a slab, a leftover strip)
                        zc = c + side * n * (start_off + to_wall / 2)
                        cv2.fillPoly(sidewalk_zone.view(np.uint8), [rect_px(zc, d, pitch / 2 + 0.1, to_wall / 2 + 0.15)], 1)
                DEBUG.append((kind, width, widths))
                row = 0
                # the road's first row is a 0.6 m gutter strip along the curb, fitted on its own: a 3 m slab's plane
                # over the crowned road sat 3 cm over the gutter and cut the curbs short (surface_check)
                edges = [0.0] + ([0.6] if side < 0 else []) + list(np.arange((0.6 + unit) if side < 0 else unit, width + unit, unit))
                while row + 1 < len(edges) and edges[row] + 0.35 <= width:
                    depth = min(edges[row + 1], width) - edges[row]
                    if depth < 0.1:
                        break
                    center = c + side * n * (start_off + edges[row] + depth / 2)
                    hx, hy = pitch / 2, depth / 2
                    # trim along the line when a neighbour (a bend's inner side, another line) took part of it
                    placed = False
                    for frac in (1.0, 0.85, 0.7, 0.55):
                        for shift in ((0.0,) if frac == 1.0 else (-1, 1)):
                            cc = center + d * shift * pitch * (1 - frac) / 2
                            # a sidewalk slab turns with the flow (its joints follow the curb near the curb, the
                            # wall near the wall); a road strip keeps its line's direction (asphalt shows no joints)
                            dd = flow_dir(cc, d) if kind == "sidewalk_slab" else d
                            if free(cc, dd, hx * frac, hy) and (kind != "road_slab" or on_sidewalk(cc, dd, hx * frac, hy) <= 0.02):
                                z, ga, gb, nraw = plane_fit(cc, dd, hx * frac, hy, None, count=True)
                                raw = (z, ga, gb)
                                if kind == "sidewalk_slab":
                                    zs, sa, sb_ = plane_fit(cc, dd, hx * frac, hy, None, field=S_SW)
                                    ed = [cc + dd * hx * frac, cc - dd * hx * frac, cc + np.array([-dd[1], dd[0]]) * hy, cc - np.array([-dd[1], dd[0]]) * hy]
                                    off = max(abs((z - zs) + (ga - sa) * (e[0] - cc[0]) + (gb - sb_) * (e[1] - cc[1])) for e in ed)
                                    if nraw >= 20 and off >= HEAVE_STEP:
                                        HEAVED.append({"at": [round(float(cc[0]), 2), round(float(cc[1]), 2)], "edge_offset_cm": round(off * 100, 1)})
                                    else:
                                        z, ga, gb = zs, sa, sb_
                                rot = frame(dd, (ga, gb))
                                add_piece(kind, (*cc, z), rot, (pitch * frac / unit, depth / unit, 1), tint, mark=(cc, dd, hx * frac, hy))
                                pieces[-1]["raw_plane"] = [round(v, 5) for v in raw] + [round(float(cc[0]), 3), round(float(cc[1]), 3)]
                                pieces[-1]["nraw"] = int(nraw)
                                pieces[-1]["plane"] = [round(v, 5) for v in (z, ga, gb)]
                                counts[kind] = counts.get(kind, 0) + 1
                                placed = True
                                break
                        if placed:
                            break
                    if not placed:
                        sl, mm = footprint_mask(rect_px(center, d, hx, hy, shrink=0.06))
                        REJ.append((kind, center.tolist(), float(occupied[sl][mm].mean()), float(wall_px[sl][mm].mean()), np.unique(owner[sl][mm]).tolist()))
                    row += 1

    for line in lines:
        lay_rows(line, +1, SLAB, args.sidewalk_reach, "sidewalk_slab", TINT["slab"], CURB_W)
    for line in lines:
        lay_rows(line, -1, LANE, args.road_reach, "road_slab", TINT["asphalt"], 0.0)

    # a step between two slabs the points show (their own planes 1.5 cm or more apart where they meet) is modelled:
    # both slabs take their own fits, though neither is 1.5 cm off the smooth surface alone (74 of 157 such joints
    # were missed when only a slab far off the surface was heaved)
    _sw_ids = [i_ for i_, p_ in enumerate(pieces) if p_["kind"] == "sidewalk_slab" and "raw_plane" in p_ and p_.get("nraw", 0) >= 20]
    if _sw_ids:
        _ctr = np.array([pieces[i_]["raw_plane"][3:5] for i_ in _sw_ids])
        ev = lambda pl, c_, m_: pl[0] + pl[1] * (m_[0] - c_[0]) + pl[2] * (m_[1] - c_[1])
        stepped = set()
        for a_, b_ in cKDTree(_ctr).query_pairs(1.7):
            m_ = (_ctr[a_] + _ctr[b_]) / 2
            if abs(ev(pieces[_sw_ids[a_]]["raw_plane"], _ctr[a_], m_) - ev(pieces[_sw_ids[b_]]["raw_plane"], _ctr[b_], m_)) >= HEAVE_STEP:
                stepped |= {a_, b_}
        for k_ in stepped:
            p_ = pieces[_sw_ids[k_]]
            z_, ga_, gb_ = p_["raw_plane"][:3]
            if p_["plane"] == [round(v, 5) for v in (z_, ga_, gb_)]:
                continue
            rot_old = np.array(p_["rot"])
            dd_ = rot_old[:2, 0] / np.linalg.norm(rot_old[:2, 0])
            p_["rot"] = frame(dd_, (ga_, gb_)).tolist()
            p_["anchor"] = [p_["anchor"][0], p_["anchor"][1], float(z_)]
            p_["plane"] = [round(v, 5) for v in (z_, ga_, gb_)]
            HEAVED.append({"at": [round(float(_ctr[k_][0]), 2), round(float(_ctr[k_][1]), 2)], "why": "a stepped joint"})
        print(f"heaved or stepped sidewalk slabs: {len(HEAVED)} ({len(stepped)} at joints the points show stepped)")

    def lay_paint(road_mask):
        """Road paint: each marking (brighter than the road around it, white-grey or saturated yellow, stripe-shaped:
        lane lines, stop bars, a crossing's zebra or ladder stripes) a thin block on the road under it (a road slab, or a
        leftover road slab), never photo pixels."""
        vi_ = np.floor(to_px(vxyz[:, :2])).astype(int)
        ins = (vi_[:, 0] >= 0) & (vi_[:, 0] < nx) & (vi_[:, 1] >= 0) & (vi_[:, 1] < ny)
        vx_, vrgb_, vi_ = vxyz[ins], vrgb[ins], vi_[ins]
        surf = np.where(np.isnan(top), zfull, top)[vi_[:, 0], vi_[:, 1]]
        keep = road_mask[vi_[:, 0], vi_[:, 1]] & (EXP[vi_[:, 0], vi_[:, 1]] != 2) & (np.abs(vx_[:, 2] - surf) < 0.1)
        flat_ = vi_[keep, 0] * ny + vi_[keep, 1]
        cnt = np.bincount(flat_, minlength=nx * ny).astype(np.float32)
        img_ = np.stack([np.bincount(flat_, vrgb_[keep, ch].astype(float), nx * ny) for ch in range(3)], -1).astype(np.float32)
        seen_px = cnt > 0
        img_[seen_px] /= cnt[seen_px, None]
        img_, seen_px = img_.reshape(nx, ny, 3), seen_px.reshape(nx, ny)
        hsv_ = cv2.cvtColor(img_.clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
        wsum = cv2.GaussianBlur(seen_px.astype(np.float32), (0, 0), 15)
        bg_v = cv2.GaussianBlur(hsv_[..., 2] * seen_px, (0, 0), 15) / np.maximum(wsum, 1e-3)
        bg_s = cv2.GaussianBlur(hsv_[..., 1] * seen_px, (0, 0), 15) / np.maximum(wsum, 1e-3)
        marks = {"white": seen_px & (hsv_[..., 2] - bg_v > 40) & (hsv_[..., 1] < 60),
                 "yellow": seen_px & (hsv_[..., 0] >= 14) & (hsv_[..., 0] <= 35) & (hsv_[..., 1] > 90) & (hsv_[..., 1] - bg_s > 40)}
        for color, mask in marks.items():
            mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
            n_, lab_, st_, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            for k_ in range(1, n_):
                if st_[k_, cv2.CC_STAT_AREA] < 15:
                    continue
                ii, jj = np.nonzero(lab_ == k_)
                (ci, cj), (w0, h0), ang = cv2.minAreaRect(np.c_[ii, jj].astype(np.float32))
                short, long_ = sorted((w0 * R, h0 * R))
                if len(ii) / max(w0 * h0, 1) < 0.5 or short < 0.08 or short > 1.0 or long_ < 0.6 or long_ > 25 or long_ / short < 2:
                    continue
                center = origin + (np.array([ci, cj]) + 0.5) * R
                if not in_region(center):
                    continue
                th = np.radians(ang)
                axis = np.array([np.cos(th), np.sin(th)]) if w0 >= h0 else np.array([-np.sin(th), np.cos(th)])
                under = owner[int(ci), int(cj)]
                if under >= 0 and pieces[under]["kind"] == "road_slab":
                    base = pieces[under]
                    n_up = np.array(base["rot"])[:, 2]
                    z = base["anchor"][2] - ((center[0] - base["anchor"][0]) * n_up[0] + (center[1] - base["anchor"][1]) * n_up[1]) / n_up[2]
                    rot = frame(axis, (-n_up[0] / n_up[2], -n_up[1] / n_up[2]))
                else:
                    # on a leftover road slab (a crossing's zebra or ladder stripes): its top is the ground 2 cm down
                    _, ga, gb = plane_fit(center, axis, long_ / 2, short / 2, None)
                    z = float(z_at(center[None])[0]) - 0.02
                    rot = frame(axis, (ga, gb))
                add_piece("paint", (*center, z), rot, (long_, short, 1), PAINT[color], collider=False)
                counts["paint"] = counts.get("paint", 0) + 1

    # ---- covers (manholes, utility lids): set into the piece they sit in, tilted with it, top 4 mm over its top
    objects = json.loads((SB / "detect" / "objects.json").read_text())
    objects = {o["id"]: o for o in (objects["objects"] if isinstance(objects, dict) else objects)}
    for name in ("decisions.jsonl", "decisions_extra.jsonl"):
        path = args.out / name
        for line_ in (path.read_text().splitlines() if path.exists() else []):
            dcs = json.loads(line_) if line_.strip() else {}
            if dcs.get("build") != "manhole" or dcs["id"] not in objects:
                continue
            box_ = objects[dcs["id"]]["box"]
            center = np.array(box_["center"][:2])
            if not in_region(center):
                continue
            px_ = np.floor(to_px(center)).astype(int)
            under = owner[px_[0], px_[1]] if 0 <= px_[0] < nx and 0 <= px_[1] < ny else -1
            dia = float(np.clip(min(box_["size"][:2]), 0.5, 0.9))
            if under >= 0 and pieces[under]["kind"] != "curb":
                base = pieces[under]
                n_up = np.array(base["rot"])[:, 2]
                z = base["anchor"][2] - ((center[0] - base["anchor"][0]) * n_up[0] + (center[1] - base["anchor"][1]) * n_up[1]) / n_up[2]
                grad = (-n_up[0] / n_up[2], -n_up[1] / n_up[2])
            else:
                z, ga, gb = plane_fit(center, np.array([1.0, 0]), dia / 2, dia / 2, None)
                grad = (ga, gb)
            rot = frame(np.array([np.cos(box_.get("yaw", 0)), np.sin(box_.get("yaw", 0))]), grad)
            add_piece("cover", (*center, z), rot, (dia, dia, 1), dcs.get("rgb", (70, 65, 60)), collider=False)
            counts["cover"] = counts.get("cover", 0) + 1

    # ---- raised platforms against a wall (loading docks) and the ceiling over them: the lowest surface the lidar saw
    # 0.4-1.6 m over the ground, flat, 3 m2 or more, within 1.5 m of a wall and not on a vehicle, is a dock top; it is
    # an extruded polygon of concrete from under the ground to that top. Points 2-5 m over a dock (within 1.5 m of
    # it) are its canopy: a 0.3 m slab at their lowest level.
    import shapely
    from shapely.geometry import Polygon

    def mask_polygons(mask, simplify=0.08, min_area=0.5):
        contours, hier = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        out_ = []
        if hier is None:
            return out_
        ring = lambda cc: origin + (cc[:, 0, ::-1].astype(float) + 0.5) * R
        for c_i, c in enumerate(contours):
            if hier[0][c_i][3] != -1 or len(c) < 3:
                continue
            holes_ = [ring(contours[h]) for h in range(len(contours)) if hier[0][h][3] == c_i and len(contours[h]) >= 3]
            poly = Polygon(ring(c), holes_).buffer(0.051, join_style=2).simplify(simplify)
            for part_ in getattr(poly, "geoms", [poly]):
                if not part_.is_empty and part_.area >= min_area:
                    part_ = shapely.segmentize(part_, 2.0)
                    out_.append((part_, list(shapely.constrained_delaunay_triangles(part_).geoms)))
        return out_

    def canopy_over(comp, top_z):
        """The ceiling over a raised platform: points 2-5 m over it (within 1.5 m of it), a 0.3 m slab at their low."""
        around = cv2.dilate(comp.astype(np.uint8), np.ones((31, 31), np.uint8)).astype(bool)
        upz = (pz > top_z + 2.0) & (pz < top_z + 5.0) & around[pp[:, 0], pp[:, 1]]
        if upz.sum() <= 200:
            return
        ceil_low = np.full((nx, ny), np.inf, np.float32)
        np.minimum.at(ceil_low, (pp[upz, 0], pp[upz, 1]), pz[upz])
        ceil_high = np.full((nx, ny), -np.inf, np.float32)
        np.maximum.at(ceil_high, (pp[upz, 0], pp[upz, 1]), pz[upz])
        # a ceiling is flat: its points span little height in a pixel (a wall's span the whole band); not on a wall
        cm = np.isfinite(ceil_low) & (ceil_high - ceil_low < 0.4) & ~wall_px
        cm = cv2.morphologyEx(cv2.morphologyEx(cm.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)).astype(bool)
        cm &= around
        cm = cv2.morphologyEx(cm.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)).astype(bool)
        cm = ndimage.binary_fill_holes(cm)
        flat_ = cm & np.isfinite(ceil_low)
        if flat_.sum() < 100:
            return
        h_ = float(np.percentile(ceil_low[flat_], 20))
        for poly, tris in mask_polygons(cm, simplify=0.15, min_area=3.0):
            leftovers.append(("concrete", poly, tris, h_ + 0.3, 0.3))
            counts["canopy"] = counts.get("canopy", 0) + 1

    vehicle = np.zeros((nx, ny), np.uint8)
    for o in objects.values():
        if o.get("family") in ("car", "suv", "van", "truck", "pickup", "bus", "box_truck", "vehicle") or o.get("label") in ("car", "suv", "van", "truck", "pickup truck", "bus", "box truck"):
            b = o["box"]
            yaw = b.get("yaw", 0.0)
            dvec = np.array([np.cos(yaw), np.sin(yaw)])
            cv2.fillPoly(vehicle, [rect_px(np.array(b["center"][:2]), dvec, b["size"][0] / 2 + 0.3, b["size"][1] / 2 + 0.3)], 1)
    pp = np.floor(to_px(points[:, :2])).astype(int)
    inb = (pp[:, 0] >= 0) & (pp[:, 0] < nx) & (pp[:, 1] >= 0) & (pp[:, 1] < ny)
    pp, pz = pp[inb], points[inb, 2]
    rel = pz - Zc[pp[:, 0], pp[:, 1]]
    band = (rel > 0.4) & (rel < 1.6)
    low = np.full((nx, ny), np.inf, np.float32)
    np.minimum.at(low, (pp[band, 0], pp[band, 1]), pz[band])
    has = np.isfinite(low)
    lowf = np.where(has, low, 0).astype(np.float32)
    wsum_ = cv2.boxFilter(has.astype(np.float32), -1, (7, 7), normalize=False)
    mean_ = cv2.boxFilter(lowf, -1, (7, 7), normalize=False) / np.maximum(wsum_, 1)
    sq_ = cv2.boxFilter(lowf**2, -1, (7, 7), normalize=False) / np.maximum(wsum_, 1)
    flat_top = has & (wsum_ >= 12) & (np.sqrt(np.maximum(sq_ - mean_**2, 0)) < 0.04)
    near_wall_ = cv2.dilate(wall_px.astype(np.uint8), np.ones((31, 31), np.uint8)).astype(bool)
    cand = cv2.morphologyEx((flat_top & near_wall_ & ~vehicle.astype(bool)).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n_c, lab_c, st_c, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    TINT["concrete"] = toward((150, 150, 150), (120, 124, 130), 0.85)
    docks = 0
    for k_ in range(1, n_c):
        if st_c[k_, cv2.CC_STAT_AREA] * R * R < 3.0:
            continue
        comp = lab_c == k_
        ci_, cj_ = np.nonzero(comp & has)
        cxy_ = origin + (np.c_[ci_, cj_] + 0.5) * R
        if not in_region(cxy_.mean(0)):
            continue
        top_z = float(np.median(low[ci_, cj_]))
        comp = ndimage.binary_fill_holes(comp)
        for poly, tris in mask_polygons(comp, min_area=3.0):
            leftovers.append(("concrete", poly, tris, top_z, top_z - float(np.min(Zc[comp])) + 0.15))
            docks += 1
        sl_ = comp
        occupied[sl_] = True
        top[sl_] = top_z
        if not DOCKS:
            canopy_over(comp, top_z)
    counts["dock"] = docks
    print(f"docks: {docks} raised platforms, {counts.get('canopy', 0)} canopies over them")

    # ---- leftovers: the ground no piece covers (driveways, crossings, corners, the street past the far curb) as a few
    # extruded polygon slabs, 1 cm under the pieces' tops; road or sidewalk by height against the nearest curb (the
    # sidewalk is at the curb's top, the road at its foot; the walk crosses the street at vf12, so the walk's own path
    # decides nothing)
    import shapely
    from shapely.geometry import Polygon

    path_xy = np.load(SB / "traj.npz")["T_map_cam"][:, :2, 3]
    loop = np.zeros((nx, ny), np.uint8)
    cv2.fillPoly(loop, [np.round(to_px(path_xy)[:, ::-1]).astype(np.int32)], 1)
    seen_c = on_fine(cvalid)
    # past the seen ground only outward (the street), never into the block the walk goes round (its buildings)
    region = (seen_c | (domain & ~loop.astype(bool))) & ~wall_px & ALLOWED
    # smoothed over 1 m (a traced 0.1 m raster edge is ragged: vf07's far road edge), then what the pieces took removed
    region = cv2.morphologyEx(cv2.morphologyEx(region.astype(np.uint8), cv2.MORPH_OPEN, np.ones((11, 11), np.uint8)),
                              cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8)).astype(bool) & ~wall_px & ~occupied & ALLOWED
    if args.region:
        ii, jj = np.mgrid[0:nx, 0:ny]
        x_, y_ = origin[0] + (ii + 0.5) * R, origin[1] + (jj + 0.5) * R
        x0, y0, x1, y1 = args.region
        region &= (x_ >= x0) & (x_ <= x1) & (y_ >= y0) & (y_ <= y1)
    stations = np.array([[*xy, t, b, *n] for l in lines for xy, t, b, n in zip(l["xy"], l["top"], l["bot"], l["inward"])])
    ri, rj = np.nonzero(region)
    cxy = origin + (np.c_[ri, rj] + 0.5) * R
    zz = z_at(cxy)
    kind_px = np.ones(len(ri), np.uint8)  # 1 road, 2 sidewalk, 3 raised (a dock: 35 cm or more over the curb's top)
    if len(stations):
        dist, near = cKDTree(stations[:, :2]).query(cxy)
        st = stations[near]
        inward_side = ((cxy - st[:, :2]) * st[:, 4:6]).sum(1) > 0
        # the sidewalk side of a curb is sidewalk unless it is down at the curb's foot (a driveway apron, a crossing)
        high = zz > st[:, 3] + 0.05
        close = dist < 15
        kind_px[close & inward_side & high] = 2
        far = ~close
        li = np.clip((cxy[far, 0] - origin[0]) / cell, 0, labels.shape[0] - 1).astype(int)
        lj = np.clip((cxy[far, 1] - origin[1]) / cell, 0, labels.shape[1] - 1).astype(int)
        kind_px[far] = np.where(labels[li, lj] == 2, 2, 1)
    # stairs built by build_objects (info.stairs: top_z, top_edge): a raised area they climb onto is at their top
    stair_tops = []
    for f in (args.out / "objects").glob("obj*.json"):
        info = json.loads(f.read_text()).get("info", {}).get("stairs") or {}
        if "top_z" in info and "top_edge" in info:
            stair_tops.append((float(info["top_z"]), np.array(info["top_edge"], float)))
    raised_found = 0
    # cut the leftovers at steps (a curb, a dock's edge: 8 cm within 0.3 m), so a raised area is its own polygon and
    # a sidewalk patch is never one piece with the street through a gap in the curb line
    zfull = np.where(np.isnan(Z), Zc, Z).astype(np.float32)
    step_px = (ndimage.maximum_filter(zfull, 3) - ndimage.minimum_filter(zfull, 3)) > 0.08
    # then each patch (cut at steps) takes the look of the laid pieces around it (within 1.5 m) whose top it is level
    # with: a patch at the sidewalk slabs' height beside them is sidewalk, whatever the nearest curb said
    kind_of = {i: (2 if p["kind"] == "sidewalk_slab" else 1) for i, p in enumerate(pieces) if p["kind"] in ("sidewalk_slab", "road_slab")}
    owner_kind = np.zeros((nx, ny), np.uint8)
    if kind_of:
        ids = np.array(list(kind_of))
        owner_kind[np.isin(owner, ids[[kind_of[i] == 2 for i in ids]])] = 2
        owner_kind[np.isin(owner, ids[[kind_of[i] == 1 for i in ids]])] = 1
    patch = np.zeros((nx, ny), np.uint8)
    patch[ri, rj] = 1
    patch[step_px] = 0
    # vf21: strips by the wall inside the street's asphalt patch. Between the curb and the wall is sidewalk, and so is
    # ground within 1.5 m of a wall that has sidewalk slabs within 3 m of it
    sw_ids = [i_ for i_, p_ in enumerate(pieces) if p_["kind"] == "sidewalk_slab"]
    near_sw = cv2.dilate(np.isin(owner, sw_ids or [-2]).astype(np.uint8), np.ones((61, 61), np.uint8)).astype(bool)
    near_wall = cv2.dilate(wall_px.astype(np.uint8), np.ones((31, 31), np.uint8)).astype(bool)
    forced_sw = (sidewalk_zone | (near_wall & near_sw))[ri, rj]
    kind_px[forced_sw] = 2
    kgrid = np.zeros((nx, ny), np.uint8)
    kgrid[ri, rj] = kind_px
    # a patch is one connected stretch of one kind (as the curbs said): a giant street patch must not swallow the
    # sidewalk bits it touches
    patch_id = np.zeros((nx, ny), np.int32)
    n_patch = 1
    for kk in (1, 2):
        n_k, lab_k = cv2.connectedComponents((patch & (kgrid == kk)).astype(np.uint8), connectivity=8)
        patch_id[lab_k > 0] = lab_k[lab_k > 0] + n_patch - 1
        n_patch += n_k - 1
    relabelled = 0
    for k_, sl in enumerate(ndimage.find_objects(patch_id), start=1):
        if sl is None:
            continue
        sl = tuple(slice(max(0, a.start - 15), b_) for a, b_ in zip(sl, (min(nx, sl[0].stop + 15), min(ny, sl[1].stop + 15))))
        inside = patch_id[sl] == k_
        ring = cv2.dilate(inside.astype(np.uint8), np.ones((31, 31), np.uint8)).astype(bool) & ~inside
        tops = top[sl]
        sw, rd = tops[ring & (owner_kind[sl] == 2)], tops[ring & (owner_kind[sl] == 1)]
        sw, rd = sw[~np.isnan(sw)], rd[~np.isnan(rd)]
        if not len(sw) and not len(rd):
            continue
        zmed = float(np.median(zfull[sl][inside]))
        d_sw = abs(zmed - np.median(sw)) if len(sw) else 9.0
        d_rd = abs(zmed - np.median(rd)) if len(rd) else 9.0
        cls = 2 if d_sw < d_rd else 1
        if not len(rd) and len(sw) and d_sw < 0.3:
            # only sidewalk slabs around it (a strip between the slabs and a wall, behind a planter): sidewalk, so the
            # sidewalk is one surface out to the wall (vf21's dark patches by the wall were such strips made asphalt)
            cls, d_sw = 2, 0.0
        if min(d_sw, d_rd) < 0.1:
            relabelled += int(np.any(kgrid[sl][inside] != cls))
            kgrid[sl][inside] = cls
    kind_px = kgrid[ri, rj]
    kind_px[forced_sw] = 2  # the level test never undoes curb-to-wall sidewalk (vf21 r18: it made it asphalt again)
    # the lidar has the last word where it is clear: a measured curb's side, else the rays' votes (the guesses above,
    # from the nearest curb's height and the neighbours' levels, decide only where it is not)
    exp_px = EXP[ri, rj]
    kind_px[(exp_px == 2) & (kind_px != 3)] = 2
    kind_px[(exp_px == 1) & (kind_px != 3)] = 1
    # ground the lidar saw but cannot call (no curb near, the rays split) is paved, not street: concrete, never a
    # guessed road (vf08's dock forecourt, vf19's apron were asphalt)
    # ground the lidar cannot call, joined to its sidewalk with no step between (vf06: a wide sidewalk sloping up to
    # its curb, past where the rays could tell; within 4 m) is that sidewalk; the rest it saw is paved, not street: concrete, never
    # a guessed road (vf08's dock forecourt, vf19's apron were asphalt)
    seen_lab = on_fine(labels > 0)[ri, rj]
    open_ = np.zeros((nx, ny), np.uint8)
    open_[ri, rj] = (exp_px != 1)
    open_[step_px] = 0
    n_o, lab_o = cv2.connectedComponents(open_, connectivity=4)
    touches_sw = np.zeros(n_o, bool)
    touches_sw[np.unique(lab_o[(EXP == 2) & (lab_o > 0)])] = True
    near_sw_ = ndimage.distance_transform_edt(EXP != 2)[ri, rj] * R < 4.0  # a sidewalk's width past what the rays called
    joined = touches_sw[lab_o[ri, rj]] & (exp_px == 0) & near_sw_
    kind_px[joined & (kind_px != 3)] = 2
    # the rest it cannot call goes by what the camera saw there (1 m around): as dark as the road -> road, as light
    # as the sidewalk -> concrete (vf07's crossing stays street, vf08's dock forecourt concrete)
    unclear = (exp_px == 0) & ~joined & seen_lab & (kind_px == 1)
    if unclear.any():
        luma_c = np.zeros(coarse.shape, np.float32)
        cnt_c = np.zeros(coarse.shape, np.float32)
        ok_v = on_ground & (vi >= 0) & (vj >= 0)
        np.add.at(luma_c, (vi[ok_v], vj[ok_v]), vrgb[ok_v].astype(np.float32).mean(1))
        np.add.at(cnt_c, (vi[ok_v], vj[ok_v]), 1)
        luma_c = ndimage.uniform_filter(luma_c, 5) / np.maximum(ndimage.uniform_filter(cnt_c, 5), 1e-6)
        luma_px = on_fine(luma_c)[ri, rj]
        road_l, side_l = float(np.mean(photo["road"])), float(np.mean(photo["sidewalk"]))
        light = luma_px > (road_l + side_l) / 2
        kind_px[unclear & light] = 4
    kgrid[ri, rj] = kind_px
    KGRID = kgrid
    print(f"leftover patches: {n_patch - 1}, {relabelled} relabelled by the pieces around them")
    # the lidar's sidewalk as polygons (a road leftover is cut back off it)
    _swm = (EXP == 2).astype(np.uint8)
    _cs, _hi = cv2.findContours(_swm, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    _ring = lambda cc: origin + (cc[:, 0, ::-1].astype(float) + 0.5) * R
    _sw_parts = [Polygon(_ring(cc), [_ring(_cs[h]) for h in range(len(_cs)) if _hi[0][h][3] == k and len(_cs[h]) >= 3]).buffer(0.05)
                 for k, cc in enumerate(_cs) if _hi is not None and _hi[0][k][3] == -1 and len(cc) >= 3]
    _rdm = (EXP == 1).astype(np.uint8)
    _cr, _hr = cv2.findContours(_rdm, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    _rd_parts = [Polygon(_ring(cc), [_ring(_cr[h]) for h in range(len(_cr)) if _hr[0][h][3] == k and len(_cr[h]) >= 3])
                 for k, cc in enumerate(_cr) if _hr is not None and _hr[0][k][3] == -1 and len(cc) >= 3]
    ROAD_POLY = shapely.make_valid(shapely.union_all([shapely.make_valid(q) for q in _rd_parts])) if _rd_parts else None
    SW_POLY = shapely.make_valid(shapely.union_all([shapely.make_valid(q) for q in _sw_parts])) if _sw_parts else None
    for kind_id, look in ((1, "asphalt"), (2, "slab"), (4, "concrete")):
        mask = np.zeros((nx, ny), np.uint8)
        mask[ri[kind_px == kind_id], rj[kind_px == kind_id]] = 1
        mask[step_px] = 0
        contours, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hier is None:
            continue
        for c_i, c in enumerate(contours):
            if hier[0][c_i][3] != -1 or len(c) < 3:
                continue
            ring = lambda cc: origin + (cc[:, 0, ::-1].astype(float) + 0.5) * R
            holes_ = [ring(contours[h]) for h in range(len(contours)) if hier[0][h][3] == c_i and len(contours[h]) >= 3]
            # grown 25 cm: over the cut at a step and under its neighbours (their tops are above it), never a slot
            poly = Polygon(ring(c), [h for h in holes_ if len(h) >= 3]).buffer(0.25, join_style=2).simplify(0.2)
            if look == "asphalt" and SW_POLY is not None:
                poly = shapely.make_valid(poly).difference(SW_POLY)  # the 25 cm growth never over what the lidar calls sidewalk
                poly = shapely.MultiPolygon([g_ for g_ in shapely.get_parts(shapely.get_parts(poly)) if g_.geom_type == "Polygon"])
            for part_ in getattr(poly, "geoms", [poly]):
                if part_.is_empty or part_.area < 0.05:
                    continue
                part_ = shapely.segmentize(part_, 2.0)
                tris = [t for t in shapely.constrained_delaunay_triangles(part_).geoms]
                # deep enough to reach the lowest ground around it (a dock's face down to the sidewalk)
                ring_xy = np.array(part_.buffer(0.3).exterior.coords)
                inner = z_at(np.array(part_.representative_point().coords))
                depth = float(np.clip(np.max(z_at(np.array(part_.exterior.coords))) - np.min(z_at(ring_xy)) + 0.15, 0.15, 2.5))
                top_z = None
                # raised (a loading dock): its inside stands 40 cm or more over the ground just around it (a step,
                # not a hill: the street climbs 8 m around this block)
                raised = False
                if 1.0 <= part_.area <= 400:
                    # across its edge, every 0.5 m: the ground 0.3 m inside against 0.4 m outside
                    ext = part_.exterior
                    at = [ext.interpolate(t) for t in np.arange(0, ext.length, 0.5)]
                    inner_ring, outer_ring = part_.buffer(-0.3).boundary, part_.buffer(0.4).exterior
                    if not inner_ring.is_empty and len(at) >= 4:
                        zin = z_at(np.array([inner_ring.interpolate(inner_ring.project(q)).coords[0] for q in at]))
                        zout = z_at(np.array([outer_ring.interpolate(outer_ring.project(q)).coords[0] for q in at]))
                        raised = np.median(zin - zout) > 0.4
                if raised:
                    look_here = "concrete"
                    raised_found += 1
                    for tz, edge in stair_tops:
                        if part_.distance(shapely.geometry.LineString(edge)) < 1.0:
                            top_z = tz  # level, at the stairs' top step
                            depth = float(np.clip(tz - np.min(z_at(ring_xy)) + 0.15, 0.15, 2.5))
                    if part_.area >= 3.0:
                        cm_ = np.zeros((nx, ny), np.uint8)
                        cv2.fillPoly(cm_, [np.round(to_px(np.array(part_.exterior.coords))[:, ::-1]).astype(np.int32)], 1)
                        if not DOCKS:
                            canopy_over(cm_.astype(bool), top_z if top_z is not None else float(inner[0]))
                leftovers.append((look_here if raised else look, part_, tris, top_z, depth))
    counts["leftover"] = len(leftovers)
    # under the laid slabs and curbs, a bed 4 cm below their tops (8 cm deep, no collider): where two pieces meet at
    # an angle or a trimmed piece leaves a sliver, the gap shows concrete or asphalt, never the void under the ground
    piece_look = {i: ("asphalt" if p["kind"] == "road_slab" else "slab") for i, p in enumerate(pieces) if p["kind"] in ("sidewalk_slab", "road_slab", "curb")}
    for look in ("slab", "asphalt"):
        ids = [i for i, l_ in piece_look.items() if l_ == look]
        if not ids:
            continue
        bed = cv2.dilate(np.isin(owner, ids).astype(np.uint8), np.ones((3, 3), np.uint8))
        bed[wall_px] = 0
        contours, hier = cv2.findContours(bed, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        for c_i, c in enumerate(contours if hier is not None else []):
            if hier[0][c_i][3] != -1 or len(c) < 3:
                continue
            ring = lambda cc: origin + (cc[:, 0, ::-1].astype(float) + 0.5) * R
            holes_ = [ring(contours[h]) for h in range(len(contours)) if hier[0][h][3] == c_i and len(contours[h]) >= 3]
            poly = Polygon(ring(c), holes_).buffer(0).simplify(0.08)
            for part_ in getattr(poly, "geoms", [poly]):
                if not part_.is_empty and part_.area >= 0.05:
                    part_ = shapely.segmentize(part_, 2.0)
                    leftovers.append((look, part_, list(shapely.constrained_delaunay_triangles(part_).geoms), "under", 0.08))
    counts["raised"] = raised_found
    road_mask = np.isin(owner, [i_ for i_, p_ in enumerate(pieces) if p_["kind"] == "road_slab"] or [-2])
    for e in leftovers:
        if e[0] == "asphalt":
            cv2.fillPoly(road_mask.view(np.uint8), [np.round(to_px(np.array(e[1].exterior.coords))[:, ::-1]).astype(np.int32)], 1)
    lay_paint(road_mask)
    print(f"leftovers: {len(leftovers)} polygon slabs, {sum(e[1].area for e in leftovers):.0f} m2 "
          f"(road {sum(e[1].area for e in leftovers if e[0] == 'asphalt'):.0f}, sidewalk {sum(e[1].area for e in leftovers if e[0] == 'slab'):.0f})")
# ---------------------------------------------------------------- ground materials decided by looking
# model/ground_materials.json: {"regions": [{"id", "circle": [x, y, r]} or {"polygon": [[x, y], ...]}, "material":
# "asphalt" | "sidewalk" | "concrete", "kind": "road" | "sidewalk" | "driveway" | "plaza", "reason"}]: what the photos
# show there, over what the curbs and heights said (vf12: the near ground is a concrete driveway apron at sidewalk height)
gm_path = args.out / "ground_materials.json"
if gm_path.exists() and args.only != "walls":
    from shapely.geometry import Point as _Pt, Polygon as _Poly
    LOOK_OF = {"asphalt": "asphalt", "sidewalk": "slab", "concrete": "curb"}
    TINT.setdefault("curb", TINT["slab"])
    for reg in json.loads(gm_path.read_text()).get("regions", []):
        shape = _Pt(*reg["circle"][:2]).buffer(reg["circle"][2]) if "circle" in reg else _Poly(reg["polygon"])
        look = LOOK_OF[reg["material"]]
        if look != "asphalt" and ROAD_POLY is not None:
            # a paved region never takes the street the lidar measured (vf19: the dock apron's polygon reached over
            # the road once the road was laid out to its real edge)
            shape = shapely.make_valid(shape).difference(ROAD_POLY)
        swapped = 0
        for p in pieces:
            if p["kind"] in ("road_slab", "road_slab_concrete") and shape.contains(_Pt(*p["anchor"][:2])):
                p["kind"] = "road_slab" if look == "asphalt" else "road_slab_concrete"
                p["tint"] = [float(v) for v in TINT["asphalt" if look == "asphalt" else "curb"]]
                swapped += 1
        split = []
        for e in leftovers:
            if e[0] in ("asphalt", "slab", "curb") and e[0] != look and e[1].intersects(shape):
                for part, lk in ((e[1].intersection(shape), look), (e[1].difference(shape), e[0])):
                    for g_ in getattr(part, "geoms", [part]):
                        if g_.geom_type == "Polygon" and g_.area >= 0.05:
                            split.append((lk, g_, list(shapely.constrained_delaunay_triangles(g_).geoms), e[3], e[4]))
            else:
                split.append(e)
        leftovers[:] = split
        print(f"ground material {reg.get('id', '?')}: {reg['material']} ({reg.get('kind', '')}), {swapped} road slabs swapped")

for kk in ("sidewalk_slab", "road_slab"):
    w = np.array([d[1] for d in DEBUG if d[0] == kk])
    if len(w):
        print(kk, "widths p10/50/90", np.percentile(w, [10, 50, 90]).round(2), len(w))
for kk in ("sidewalk_slab", "road_slab"):
    r = [x for x in REJ if x[0] == kk]
    print(kk, "rejected", len(r), "by pieces", sum(x[2] > 0.01 for x in r), "by walls", sum(x[3] > 0.01 for x in r))
print("pieces: " + ", ".join(f"{k} {v}" for k, v in counts.items()))

# ---------------------------------------------------------------- walls: bays along each facade's street face
BAY_W, STOREY = layout_kit.W, layout_kit.H
FIN = set(layout_kit.FINISHES)


def wall_points(w, L, behind=8.0):
    """Map points in the wall's box: (s along the face, d out from it toward the street, z)."""
    along = (w["f1"] - w["f0"]) / L
    lo = np.minimum(w["f0"], w["f1"]) - behind - 1
    hi = np.maximum(w["f0"], w["f1"]) + behind + 1
    sel = np.all((points[:, :2] >= lo) & (points[:, :2] <= hi), axis=1)
    p = points[sel]
    rel = p[:, :2] - w["f0"]
    s, d = rel @ along, rel @ w["normal"]
    keep = (s >= 0) & (s <= L) & (d > -behind) & (d < 0.6)
    return s[keep], d[keep], p[keep, 2]


def part_cuts(dec, s_dec, za, zb, margin=0.02):
    """The heights inside (za, zb) where a part or band covering s_dec starts or stops: where a bay from za to zb must
    be split so each piece has one look (vf21: a white base to 3.5 m in a 3.7 m storey is two pieces, not one white).
    `margin` only keeps a piece from being thinner than a sliver."""
    zs = set()
    for q in dec.get("parts", []):
        if q["s"][0] <= s_dec < q["s"][1] and q.get("top") is not None:
            zs.add(float(q["top"]))
    for q in dec.get("bands", []):
        if q.get("s") is None or q["s"][0] <= s_dec < q["s"][1]:
            zs.update(float(v) for v in q["z"])
    return sorted(z for z in zs if za + margin < z < zb - margin)


def look_at(w, dec, s_mid, z_mid):
    """(finish, tint) of the wall at s along it, z above its foot: a band's, else a part's, else the facade's."""
    fin, tint = dec.get("material", w["material"]), dec.get("tint") or w["tint"]
    for part in dec.get("parts", []):
        if part["s"][0] <= s_mid < part["s"][1] and (part.get("top") is None or z_mid < part["top"]):
            fin, tint = part["material"], part.get("tint") or tint
    for band in dec.get("bands", []):
        if band["z"][0] <= z_mid < band["z"][1] and (band.get("s") is None or band["s"][0] <= s_mid < band["s"][1]):
            fin, tint = band["material"], band.get("tint") or tint
    fin = fin if fin in FIN else "concrete"
    tint = tint if tint is not None else w.get("tint") or (180, 175, 165)
    if fin in HUE_OF:
        # brick's colour is the brick's: the photographed tint (washed grey by the night camera: brick rendered grey,
        # vf04, vf23) keeps only its brightness, the hue is the brick material's own albedo
        t_, h_ = np.asarray(tint, float), np.asarray(HUE_OF[fin], float)
        tint = tuple(np.clip(h_ * (t_ @ [0.2126, 0.7152, 0.0722]) / (h_ @ [0.2126, 0.7152, 0.0722]), 0, 255))
    k_ = MAT_FACTORS.get(fin)
    return fin, (tuple(np.clip(np.asarray(tint, float) * np.asarray(k_, float), 0, 255)) if k_ is not None else tint)


# finishes whose hue is the material's, not the photo's: the material's mean albedo (surface_sets meta)
import surface_sets  # noqa: E402

HUE_OF = {f: surface_sets.get(f)["mean_rgb"] for f in ("brick",)}
# ...or the hue the photos show for that finish over every viewframe (facade_materials.json "finish_hue", from
# material_match.py's real medians), when measured
HUE_OF.update((json.loads(decisions_path.read_text()).get("finish_hue", {}) if decisions_path.exists() else {}))
HUE_OF.pop("how", None)
# facade_materials.json "material_factors" {finish: k or [kr, kg, kb]}: a finish's measured colour correction
MAT_FACTORS = json.loads(decisions_path.read_text()).get("material_factors", {}) if decisions_path.exists() else {}
_oi = args.out / "objects" / "index.json"
COLUMNS_XY = np.array([m["pose"][:2] for m in json.loads(_oi.read_text()) if m.get("build") in ("column", "pole")] if _oi.exists() else [], float).reshape(-1, 2)
STEP_XY = np.array([m["pose"][:2] for m in json.loads(_oi.read_text()) if m.get("build") in ("stairs", "door")] if _oi.exists() else [], float).reshape(-1, 2)
wall_counts = {}
if args.only != "ground" and walls:
    for w in walls:
        L = float(np.linalg.norm(w["f1"] - w["f0"]))
        mid = (w["f0"] + w["f1"]) / 2
        if L < 0.8 or not any(in_region(w["f0"] + (w["f1"] - w["f0"]) * t) for t in np.linspace(0, 1, 50)):
            continue
        dec = decisions.get(w["id"], {})
        along = (w["f1"] - w["f0"]) / L
        shift = float((w["f0_orig"] - w["f0"]) @ along)  # the decision's s (from the original front0) = s - shift
        inward = -w["normal"]
        x_axis = along if along[0] * inward[1] - along[1] * inward[0] > 0 else -along
        rot = np.array([[x_axis[0], inward[0], 0], [x_axis[1], inward[1], 0], [0, 0, 1.0]])
        height = w["top"] - w["bottom"]
        s, d, z = wall_points(w, L)
        zr = z - w["bottom"]
        # gaps in the wall's own points (within 0.5 m of the face): the lidar went through glass or an opening
        on = np.abs(d) < 0.5
        ns, nz = int(np.ceil(L / R)) + 1, int(np.ceil(height / R)) + 1
        occ = np.zeros((ns, nz), bool)
        si, zi = (s[on] / R).astype(int), (zr[on] / R).astype(int)
        ok = (zi >= 0) & (zi < nz)
        occ[si[ok], zi[ok]] = True
        occ = ndimage.binary_dilation(occ, iterations=1)
        holes = ndimage.binary_fill_holes(occ) & ~occ
        # behind the face (0.6-8 m in): a parking level when the ground goes on there at street height
        behind = d < -0.6
        # a floor behind it: the street's ground going on (parking under the building), or a dock's floor up to 1.6 m
        # (vf08: the loading dock is recessed 2-4 m behind f001's face)
        ground_behind = behind & (zr > -0.3) & (zr < 1.6)
        stuff_behind = behind & (zr > 0.3) & (zr < 3.0)
        open_spans = [(a + shift, b + shift, h) for a, b, h in w["open"]]
        n_bays = max(1, int(round(L / BAY_W)))
        pitch = L / n_bays
        ground_h = max([h for _, _, h in open_spans], default=min(3.6, height))
        ground_h = min(ground_h, height)
        rest = height - ground_h
        n_up = int(round(rest / STOREY)) if rest > 1.0 else 0
        up_h = rest / n_up if n_up else 0.0
        if n_up == 0:
            ground_h = height
        sink = 0.15  # the foot goes this far under the ground (no gap at the sidewalk)
        open_runs = []
        for k in range(n_bays):
            s0, s1 = k * pitch, (k + 1) * pitch
            sm = (s0 + s1) / 2
            center = w["f0"] + along * sm
            in_bay = (s >= s0) & (s < s1)
            # the ground storey: open (parking under the building), garage, storefront, door or solid
            opened = next((h for a, b, h in open_spans if a <= sm < b), None)
            kind = "solid"
            if opened is not None:
                kind = "open"
            elif look_at(w, dec, sm - shift, 1.0)[0] == "rollup":
                # a roll-up decided from the photos: the lidar reads a grille or slatted door as open (floor behind it)
                kind = "garage"
            else:
                g_area = np.unique(((s[in_bay & ground_behind] - s0) / 0.5).astype(int) * 100 + (-d[in_bay & ground_behind] / 0.5).astype(int)).size
                g_cells = max(1, int(pitch / 0.5) * int(5.0 / 0.5))
                foot = holes[int(s0 / R) : int(s1 / R), : int(min(2.4, ground_h) / R)]
                foot_share = foot.mean() if foot.size else 0.0
                # open only where the face is mostly gone at its foot: glass doors and windows let the lidar see the
                # floor behind a wall that is mostly there (f008's brick front at (-67,-108) was laid as two open bays)
                if g_area / g_cells > 0.45 and np.sum(in_bay & stuff_behind) > 50 and foot_share > 0.5:
                    kind = "open"
                elif foot_share > 0.2:
                    fin_here, _ = look_at(w, dec, sm - shift, 1.0)
                    kind = "garage" if fin_here == "rollup" else "storefront" if dec.get("ground_floor") == "glass" else "door" if foot_share < 0.45 else "storefront"
            # a storefront decided by looking (facade_materials.json "storefront": [[s0, s1], ...]): dark glass the lidar
            # barely went through (vf05's window over a white base read as solid brick)
            # (over a bay the lidar read open too: glass it saw through; never over an opening a dock or arcade made)
            if opened is None and any(a_ <= sm - shift < b_ for a_, b_ in dec.get("storefront", [])):
                kind = "storefront"
            # a door decided by looking (facade_materials.json "doors": [[s0, s1], ...]): a glass or panel door the
            # lidar saw through, to the ground (a base band runs on either side of it, not under it)
            # (over an opening the walk went through too: that was the door, open)
            decided_door = any(a_ <= sm - shift < b_ for a_, b_ in dec.get("doors", []))
            if decided_door:
                kind, opened = "door", None
            g_top = opened if opened is not None else ground_h
            # sealed (Jeff 12-20: the robot must not wander from the street into a block's centre): an open ground
            # storey (parking under a building, an arcade, a drive-in) is closed by a shut roll-up door, solid to the robot
            # (a vehicle standing in an opening still opens its bay: add_piece)
            if kind == "open":
                kind = "garage"
            fin, tint = look_at(w, dec, sm - shift, g_top / 2)
            if kind == "garage":
                fin, tint = look_at(w, dec, sm - shift, g_top + 0.5) if g_top + 0.5 < height else (dec.get("material", w["material"]), dec.get("tint") or w["tint"])
                fin = fin if fin != "rollup" else "concrete"
            pv = {"panel_color": (75, 78, 80)} if kind == "garage" else {}
            if kind == "door":
                # the door's own colour, as the camera saw it in the bay's opening (the kit's pale fallback panel read
                # as an empty doorway: f054's dark gate, Jeff 12-20): the camera-coloured map within the door's width
                # and height, at the face or up to the door's recess behind it
                rel_ = vxyz[:, :2] - center
                at_ = (np.abs(rel_ @ along) < 0.5) & (rel_ @ w["normal"] < 0.15) & (rel_ @ w["normal"] > -0.6) \
                      & (vxyz[:, 2] > w["bottom"] + 0.3) & (vxyz[:, 2] < w["bottom"] + 2.0)
                if at_.sum() >= 10:
                    pv = {"panel_color": tuple(int(c) for c in np.median(vrgb[at_], 0))}
            # bands low on the wall (a base, a panel at window height: a decision's "bands" under 2 m) are their own
            # solid pieces; the bay's kind (window, storefront...) starts above them
            foot = -sink
            # the foot reaches the ground in front of the bay wherever that is lower than the facade's bottom (vf16:
            # f017's bottom stood 17 cm over the sidewalk, a gap under the whole wall): the lowest of the lidar
            # ground and the laid ground's top 0.1-0.6 m out from the face along the bay, then `sink` under it
            fxy = np.array([w["f0"] + along * (s0 + t * pitch) + w["normal"] * o for t in np.linspace(0.05, 0.95, 7) for o in (0.1, 0.3, 0.6)])
            fpx = np.clip(np.floor(to_px(fxy)).astype(int), 0, [nx - 1, ny - 1])
            g_here = np.concatenate([z_at(fxy), top[fpx[:, 0], fpx[:, 1]]])
            if np.isfinite(g_here).any():
                foot = min(foot, float(np.nanmin(g_here)) - w["bottom"] - sink)
            if kind in ("solid", "window", "storefront", "door") and not decided_door:
                for band in sorted(dec.get("bands", []), key=lambda b: b["z"][0]):
                    b0, b1 = band["z"]
                    if b1 > 2.0 or b1 <= foot + 0.05 or (band.get("s") and not band["s"][0] <= sm - shift < band["s"][1]):
                        continue
                    bfin, btint = look_at(w, dec, sm - shift, (max(b0, foot) + b1) / 2)
                    add_piece("wall_solid", (*center, w["bottom"] + foot), rot, (pitch / BAY_W, 1, (b1 - foot) / STOREY), btint, finish=bfin, part="walls")
                    wall_counts["wall_solid"] = wall_counts.get("wall_solid", 0) + 1
                    foot = b1
                if foot > 0:
                    fin, tint = look_at(w, dec, sm - shift, (foot + g_top) / 2)
                if foot > 0 and kind in ("storefront", "door"):
                    kind = "window" if g_top - foot > 1.2 else "solid"
            # a part that stops inside the storey (a roll-up 2.5 m tall in a 3.6 m ground storey) bounds the bay: the
            # bay stops at the part's top and the wall above it to the storey's top is its own solid piece
            # (a decided door runs through the base band: no band splits it)
            cuts = part_cuts({k: v for k, v in dec.items() if k != "bands"} if decided_door else dec, sm - shift, foot, g_top) if kind != "open" else []
            g_bay = cuts[0] if cuts else g_top
            if cuts:
                fin, tint = look_at(w, dec, sm - shift, (foot + g_bay) / 2)
                if kind == "garage" and fin == "rollup":
                    fin = "concrete"
            add_piece(f"wall_{kind}", (*center, w["bottom"] + foot), rot, (pitch / BAY_W, 1, (g_bay - foot) / STOREY), tint,
                      primvars=pv, finish=fin, part="walls", collider=kind != "open")
            wall_counts[f"wall_{kind}"] = wall_counts.get(f"wall_{kind}", 0) + 1
            for za, zb in zip(cuts, cuts[1:] + [g_top]):
                cfin, ctint = look_at(w, dec, sm - shift, (za + zb) / 2)
                add_piece("wall_solid", (*center, w["bottom"] + za), rot, (pitch / BAY_W, 1, (zb - za) / STOREY), ctint, finish=cfin, part="walls")
                wall_counts["wall_solid"] = wall_counts.get("wall_solid", 0) + 1
            if kind == "open":
                open_runs.append((s0, s1, g_top))
            # the storeys above (a storey that reaches the open level's height starts above it)
            z0 = g_top
            heights = [up_h] * n_up if opened is None else ([height - g_top] if height - g_top > 0.3 else [])
            if opened is not None and height - g_top > 1.0:
                m = max(1, int(round((height - g_top) / STOREY)))
                heights = [(height - g_top) / m] * m
            for h in heights:
                if h < 0.3:
                    continue
                win = holes[int(s0 / R) : int(s1 / R), int((z0 + 0.25 * h) / R) : int((z0 + 0.8 * h) / R)]
                # mostly gaps (a glass curtain, an open floor): one wide pane, not a window between two piers
                k2 = ("storefront" if win.mean() > 0.5 else "window") if win.size and win.mean() > 0.15 else "solid"
                edges_ = [z0] + part_cuts(dec, sm - shift, z0, z0 + h) + [z0 + h]
                for i_, (za, zb) in enumerate(zip(edges_[:-1], edges_[1:])):
                    fin, tint = look_at(w, dec, sm - shift, (za + zb) / 2)
                    kk = k2 if len(edges_) == 2 else "solid"
                    add_piece(f"wall_{kk}", (*center, w["bottom"] + za), rot, (pitch / BAY_W, 1, (zb - za) / STOREY), tint, finish=fin, part="walls")
                    wall_counts[f"wall_{kk}"] = wall_counts.get(f"wall_{kk}", 0) + 1
                z0 += h
        # pillars in the wall's open stretches, only where the points show one: along the whole wall (a pillar spans
        # two bays as often as not), per 0.2 m the 0.25 m height bins from 0.3 to 2.5 m holding points within 1.5 m
        # behind the face; a run of stretches half filled or more, 0.6-1.6 m wide, is a pillar (f006 and f037: every
        # 7.3 m, 1.2 m wide; a post at each 3 m bay's ends made a colonnade there, vf11)
        if open_runs:
            band_ = (np.abs(d + 0.6) < 0.9) & (zr > 0.3) & (zr < 2.55)
            nb_s = int(np.ceil(L / 0.2)) + 1
            occ_ = np.zeros((nb_s, 9), bool)
            occ_[np.clip((s[band_] / 0.2).astype(int), 0, nb_s - 1), np.clip(((zr[band_] - 0.3) / 0.25).astype(int), 0, 8)] = True
            lab_, n_runs = ndimage.label(occ_.mean(1) >= 0.5)
            for r_ in range(1, n_runs + 1):
                idx_ = np.nonzero(lab_ == r_)[0]
                wid = (idx_[-1] - idx_[0] + 1) * 0.2
                sp = (idx_[0] + idx_[-1] + 1) / 2 * 0.2
                run_ = next((r for r in open_runs if r[0] <= sp < r[1]), None)
                if run_ is None or not 0.6 <= wid <= 1.6:
                    continue
                at = w["f0"] + along * sp - w["normal"] * 0.15
                if len(COLUMNS_XY) and np.min(np.linalg.norm(COLUMNS_XY - at, axis=1)) < 0.8:
                    continue  # build_objects.py already stands a column there
                pfin, ptint = look_at(w, dec, sp - shift, 1.0)
                add_piece("wall_corner", (*at, w["bottom"] - sink), rot, (wid / 0.3, 1, run_[2] - 0.5 + sink), ptint, finish=pfin, part="walls")
                wall_counts["pillar"] = wall_counts.get("pillar", 0) + 1
    # corners: where two walls' ends meet at an angle, a column over the joint
    ends = [(i, e) for i, w in enumerate(walls) for e in (w["f0"], w["f1"])]
    done = set()
    for a in range(len(ends)):
        for b in range(a + 1, len(ends)):
            (i, p), (j, q) = ends[a], ends[b]
            if i == j or np.linalg.norm(p - q) > 0.05 or (i, j) in done:
                continue
            da, db = walls[i]["f1"] - walls[i]["f0"], walls[j]["f1"] - walls[j]["f0"]
            cos = abs(da @ db) / np.linalg.norm(da) / np.linalg.norm(db)
            if cos > 0.5 or not in_region(p):
                continue
            done.add((i, j))
            # over the joint, set back into the building (both walls' inward sides), so it never sticks out
            at = (p + q) / 2 - 0.15 * (walls[i]["normal"] + walls[j]["normal"])
            lo, hi = min(walls[i]["bottom"], walls[j]["bottom"]) - 0.15, min(walls[i]["top"], walls[j]["top"])
            fin, tint = look_at(walls[i], decisions.get(walls[i]["id"], {}), 0.0, (hi - lo) / 2)
            yaw = np.arctan2(da[1], da[0])
            r = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1.0]])
            if len(STEP_XY) and np.min(np.linalg.norm(STEP_XY - at, axis=1)) < 2.0:
                continue  # a corner column would stand in a flight's or a doorway's way (obj0144 at the vf20 dock)
            add_piece("wall_corner", (*at, lo), r, (1, 1, hi - lo), tint, finish=fin, part="walls")
            wall_counts["wall_corner"] = wall_counts.get("wall_corner", 0) + 1
    counts["wall"] = sum(wall_counts.values())
    print("walls laid: " + ", ".join(f"{k} {v}" for k, v in sorted(wall_counts.items())))
    print(f"walls cleared of recorded vehicles: {len(VEHICLE_CLEARED)} pieces " + ", ".join(f"{k} ({'/'.join(h)})" for k, h in VEHICLE_CLEARED))


# ---------------------------------------------------------------- write
LOD_DEFAULT = "high"
# prim names: a piece "<PFX><hash>", the leftover slabs' scope FILL. Before names were hashes they were numbered per build, so anything that
# overrides them from outside by number (dock.py's old layout_cut deactivated pieces and rewrote the leftovers mesh
# of an older layout: on a new one it made holes, spikes and misaligned faces: vf11, vf21, vf09 v344) must be
# regenerated with the layout; layout.py itself reads docks.json and lays nothing under a dock
PFX, FILL = "k", "fill"
# a piece's name is a hash of what it is and where (kind, finish, anchor, axes, size), not its number: an unchanged
# piece keeps its name from one build to the next, so per-name overrides made for an older build (the looks layer, a
# scratch screening scene reusing the live looks) still land on the same piece, and a changed one gets a new name
import hashlib  # noqa: E402

_seen_names = {}
for _p in pieces:
    _key = "|".join([_p["kind"], str(_p.get("finish")), *(f"{v:.2f}" for v in _p["anchor"]), *(f"{v:.3f}" for r in _p["rot"] for v in r), *(f"{v:.3f}" for v in _p["scale"])])
    _n = PFX + hashlib.sha1(_key.encode()).hexdigest()[:10]
    _seen_names[_n] = _seen_names.get(_n, 0) + 1
    _p["name"] = _n if _seen_names[_n] == 1 else f"{_n}_{_seen_names[_n]}"
fmt3 = lambda v: f"({v[0]:.4f}, {v[1]:.4f}, {v[2]:.4f})"


def linear(rgb):
    """A photographed color (sRGB 0-255) as the linear value a shader multiplies by (the renderer takes primvar
    colors as linear: given as sRGB fractions, the slabs rendered near white)."""
    c = np.asarray(rgb, float) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def semantic_class(kind):
    """What a kit piece (by kind) or a fill slab (by look) is, as a camera's segmentation names it (UsdSemantics class)."""
    if kind.startswith("wall"):
        return "building"
    if kind.startswith("road") or kind == "asphalt":
        return "road"
    if kind.startswith("sidewalk") or kind == "slab":
        return "sidewalk"
    if kind.startswith("curb"):
        return "curb"
    return {"paint": "road_marking", "cover": "manhole"}.get(kind, "ground")


def piece_text(i, p):
    rot, s, a = np.array(p["rot"]), np.array(p["scale"]), np.array(p["anchor"])
    M = np.eye(4)
    M[:3, :3] = (rot * s[None, :]).T  # rows = the scaled local axes (USD row vectors)
    M[3, :3] = a
    rows = ", ".join("(" + ", ".join(f"{v:.6f}" for v in r) + ")" for r in M)
    pv = "".join(f"            color3f primvars:{k} = {fmt3(linear(v))}\n" for k, v in p["primvars"].items())
    return f"""        def Xform "{p["name"]}" (
            instanceable = true
            prepend apiSchemas = ["SemanticsLabelsAPI:class"]
            prepend references = @../library/kit_{p["kind"]}/model.usda@
        )
        {{
            token[] semantics:labels:class = ["{semantic_class(p["kind"])}"]
            matrix4d xformOp:transform = ( {rows} )
            uniform token[] xformOpOrder = ["xformOp:transform"]
            color3f primvars:tint = {fmt3(linear(p["tint"]))}
{pv}        }}
"""


def collider_text(i, p):
    lo, hi = (np.array(v) for v in layout_kit.PIECES[p["kind"]]["collider"])
    rot, s, a = np.array(p["rot"]), np.array(p["scale"]), np.array(p["anchor"])
    c = a + rot @ (s * (lo + hi) / 2)
    q = Rotation.from_matrix(rot).as_quat()  # x, y, z, w
    size = s * (hi - lo)
    return f"""        def Cube "c{i:05d}" (
            apiSchemas = ["PhysicsCollisionAPI", "MjcCollisionAPI"]
        )
        {{
            double size = 1
            color3f[] primvars:displayColor = [(0.5, 0.5, 0.5)]
            float[] primvars:displayOpacity = [0]
            double3 xformOp:translate = {fmt3(c)}
            quatf xformOp:orient = ({q[3]:.6f}, {q[0]:.6f}, {q[1]:.6f}, {q[2]:.6f})
            float3 xformOp:scale = {fmt3(size)}
            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient", "xformOp:scale"]
        }}
"""


groups = {"ground": [], "walls": []}
for i, p in enumerate(pieces):
    groups[p["part"]].append(i)


def lod_over(level):
    text = ""
    for part, ids in groups.items():
        if not ids:
            continue
        text += f'            over "{part}"\n            {{\n'
        for i in ids:
            fin = pieces[i]["finish"]
            sel = f'string lod = "{level}"' + (f'\n                    string finish = "{fin}"' if fin else "")
            text += f'                over "{pieces[i]["name"]}" (\n                    variants = {{\n                    {sel}\n                    }}\n                )\n                {{\n                }}\n'
        text += "            }\n"
    return text


_zs = {}


def z_smooth(q, side="any"):
    """Ground height for the leftovers: a smooth surface from the points where they saw the ground, made per side of
    the curb (side "road" or "sidewalk": only that side's seen heights, a normalized 0.4 m blur, so the road fill does
    not climb toward the curb's top and the sidewalk's not sink toward its foot: one surface for both cut the curbs
    to half their height, surface_check), else the heights median-filtered over 2.1 m; never over a laid piece it
    runs under (its grown 25 cm: vf21's streaky wall)."""
    if side not in _zs:
        coarse_ = ndimage.median_filter(np.where(np.isnan(Z), Zc, Z).astype(np.float32), 21)
        surf = np.where(np.isnan(S_SW), coarse_, S_SW).astype(np.float32)
        if side != "any" and "KGRID" in globals():
            road_ids = [i_ for i_, p_ in enumerate(pieces) if p_["kind"] in ("road_slab", "road_slab_concrete")]
            sw_ids = [i_ for i_, p_ in enumerate(pieces) if p_["kind"] == "sidewalk_slab"]
            mask = (np.isin(owner, road_ids or [-2]) | (KGRID == 1)) if side == "road" else (np.isin(owner, sw_ids or [-2]) | (KGRID == 2))
            # only flat ground: a pixel within 0.2 m of a step (a curb's face, 4 cm or more in a 0.5 m window) holds
            # heights between top and foot, and blurred in it lifted the road fill 3.4 cm at the curbs
            zf_ = np.where(np.isnan(Z), Zc, Z).astype(np.float32)
            flat_ = (ndimage.maximum_filter(zf_, 5) - ndimage.minimum_filter(zf_, 5)) < 0.04
            m_ = (mask & ~np.isnan(Z) & flat_).astype(np.float32)
            # a 0.15 m blur: wider, the road's crown filled the gutter along the curb and the curbs came out 4-5 cm short
            wsum = cv2.GaussianBlur(m_, (0, 0), 1.5)
            mine = cv2.GaussianBlur(np.where(m_ > 0, Z, 0).astype(np.float32), (0, 0), 1.5) / np.maximum(wsum, 1e-6)
            surf = np.where(wsum > 0.02, mine, surf).astype(np.float32)
        _zs[side] = np.minimum(surf, np.where(np.isnan(top), np.inf, top).astype(np.float32))
    p = np.floor(to_px(q)).astype(int)
    return _zs[side][np.clip(p[:, 0], 0, nx - 1), np.clip(p[:, 1], 0, ny - 1)].astype(float)


def under_top(q):
    """The bed's top: 4 cm under the laid piece there (or the ground where none)."""
    p = np.floor(to_px(q)).astype(int)
    i, j = np.clip(p[:, 0], 0, nx - 1), np.clip(p[:, 1], 0, ny - 1)
    t = top[i, j]
    return np.where(np.isnan(t), z_smooth(q), np.minimum(t, z_smooth(q))) - 0.04


def boxes_of(poly, ztop, depth, n_coll, cell_m=0.5):
    """A polygon slab's collider as few boxes: a cell_m grid (0.5 m) of the cells whose centre is inside, merged along each row
    while the top stays within 8 cm; each box's top the mean top of its cells (one box per run, not a prism per
    triangle: 330 s of world compile became a few seconds)."""
    x0, y0, x1, y1 = poly.bounds
    xs = np.arange(x0 + cell_m / 2, x1, cell_m)
    out = ""
    for y in np.arange(y0 + cell_m / 2, y1, cell_m):
        if not len(xs):
            break
        inside = shapely.contains_xy(poly, xs, np.full(len(xs), y))
        zt = ztop(np.c_[xs, np.full(len(xs), y)])
        k = 0
        while k < len(xs):
            if not inside[k]:
                k += 1
                continue
            e = k
            while e + 1 < len(xs) and inside[e + 1] and np.ptp(zt[k : e + 2]) < 0.08:
                e += 1
            ztop_ = float(zt[k : e + 1].mean())
            cx, w = (xs[k] + xs[e]) / 2, (e - k + 1) * cell_m
            n_coll[0] += 1
            out += f"""        def Cube "l{n_coll[0]:05d}" (
            apiSchemas = ["PhysicsCollisionAPI", "MjcCollisionAPI"]
        )
        {{
            double size = 1
            color3f[] primvars:displayColor = [(0.5, 0.5, 0.5)]
            float[] primvars:displayOpacity = [0]
            double3 xformOp:translate = ({cx:.3f}, {y:.3f}, {ztop_ - depth / 2:.3f})
            float3 xformOp:scale = ({w:.3f}, {cell_m:.3f}, {depth:.3f})
            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
        }}
"""
            k = e + 1
    if not out and not poly.is_empty:
        # a slab narrower than the grid (a strip by a wall, a corner): one box over its bounds, so every walkable
        # piece collides (obj0140's and obj0142's feet stood on such strips with nothing under them)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        ztop_ = float(np.mean(ztop(np.array(poly.exterior.coords))))
        n_coll[0] += 1
        out += f"""        def Cube "l{n_coll[0]:05d}" (
            apiSchemas = ["PhysicsCollisionAPI", "MjcCollisionAPI"]
        )
        {{
            double size = 1
            color3f[] primvars:displayColor = [(0.5, 0.5, 0.5)]
            float[] primvars:displayOpacity = [0]
            double3 xformOp:translate = ({cx:.3f}, {cy:.3f}, {ztop_ - depth / 2:.3f})
            float3 xformOp:scale = ({max(x1 - x0, 0.05):.3f}, {max(y1 - y0, 0.05):.3f}, {depth:.3f})
            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
        }}
"""
    return out


_slabs = [p for p in pieces if p["kind"] == "sidewalk_slab"]
_slab_tree = cKDTree(np.array([p["anchor"][:2] for p in _slabs])) if _slabs else None


def slab_grid_st(face):
    """A sidewalk leftover face's st in the joint grid of the slab nearest its centre, continued past its edge: one
    tiling per stretch, its joints along the curb (the leftovers' own world-axis st put joints at another angle beside
    the rows: vf02 r10). st = the slab's own (local + 0.75) / 1.5, as the kit piece maps one slab to one repeat."""
    if _slab_tree is None:
        return layout_kit.st_of(face) / 1.5
    p = _slabs[_slab_tree.query(face[:, :2].mean(0))[1]]
    rot, sc, a = np.array(p["rot"]), np.array(p["scale"]), np.array(p["anchor"])
    # in metres along the slab's axes, 1.5 m a repeat, from its corner: divided by its scale too, a trimmed slab's
    # (35 cm) grid stretched the texture into streaks over the whole leftover (vf21, vf02 r14)
    local = (face - a) @ rot
    return (local[:, :2] + 0.75 * sc[:2]) / 1.5


def leftover_meshes():
    """The leftover polygon slabs as solid meshes (top on the ground 1 cm under the pieces' tops, 15 cm deep), one mesh
    per look (and the bed under the laid pieces), plus boxes for collision (boxes_of); their looks (the kit's slab and asphalt) under /layout/Looks,
    bound per lod in the variant set."""
    if not leftovers:
        return "", "", "", [], []
    tex_dir = OUT / "textures"
    if tex_dir.exists():
        shutil.rmtree(tex_dir)
    meshes, looks, coll, low, high = "", "", "", [], []
    n_coll = [0]
    for look in sorted({e[0] for e in leftovers}):
        mine = [(poly, tris, top_z, depth) for k, poly, tris, top_z, depth in leftovers if k == look]
        if not mine:
            continue
        # named relative to live/layout.vN (every published version sits there), from the scene library's copies
        maps = (relative_maps(layout_kit.shared_set(look), SB / "live" / "library", SB / "live" / "layout.vN")
                or layout_kit.detail_maps(look, OUT))
        tw, th = maps["tile_m"]
        per_cell = 1 / maps.get("grid", 1)  # a variation atlas: one repeat (a slab, a road tile) per cell
        polys = []
        grid_st = {}  # top faces of sidewalk leftovers: st in the joint grid of the nearest laid slab
        for poly, tris, top_z, depth in mine:
            if top_z is None:
                # road leftovers 1 cm under sidewalk ones: where two grown polygons overlap, neither flickers; the
                # ground smoothed over 1 m (raw heights tilted triangles by 45 degrees at a wall's foot: vf21 r15)
                ztop = lambda q, off=(0.02 if look == "asphalt" else 0.01), sd=("road" if look in ("asphalt", "curb") else "sidewalk" if look == "slab" else "any"): z_smooth(q, sd) - off
            elif top_z == "under":
                ztop = under_top
            else:
                ztop = lambda q, v=top_z: np.full(len(q), v)
            for t in tris:
                xy = np.array(t.exterior.coords)[:3]
                if np.cross(xy[1] - xy[0], xy[2] - xy[0]) < 0:
                    xy = xy[::-1]
                zt = ztop(xy)
                topf = np.c_[xy, zt]
                botf = np.c_[xy, zt - depth][::-1]
                polys += [topf, botf]
                if look == "slab":
                    grid_st[len(polys) - 2] = slab_grid_st(topf)
            if top_z != "under":
                coll += boxes_of(poly, ztop, depth, n_coll)
            for r_i, ring_ in enumerate([poly.exterior, *poly.interiors]):
                c = np.array(ring_.coords)
                c = c if ring_.is_ccw == (r_i == 0) else c[::-1]  # outer ring counter-clockwise, holes clockwise: sides face out
                zc = ztop(c)
                for a in range(len(c) - 1):
                    polys.append(np.array([(*c[a], zc[a] - depth), (*c[a + 1], zc[a + 1] - depth), (*c[a + 1], zc[a + 1]), (*c[a], zc[a])]))
        counts_, idx_, pts_, st_ = [], [], [], []
        for q in polys:
            base = len(pts_)
            nq = np.cross(q[1] - q[0], q[2] - q[0])
            if len(counts_) in grid_st:
                s_ = grid_st[len(counts_)]
            elif abs(nq[2]) > 0.3 * np.linalg.norm(nq):  # a top (or bottom) face: st from x, y however it tilts or is wound (a tilted top got wall st: streaks)
                s_ = q[:, :2] / np.array([tw, th])
            else:
                s_ = layout_kit.st_of(q) / np.array([tw, th])
            pts_ += list(q)
            st_ += list(np.asarray(s_) * per_cell)
            counts_.append(len(q))
            idx_ += list(range(base, base + len(q)))
        meshes += f"""        def Mesh "{look}" (
            prepend apiSchemas = ["MaterialBindingAPI", "SemanticsLabelsAPI:class"]
        )
        {{
            token[] semantics:labels:class = ["{semantic_class(look)}"]
            int[] faceVertexCounts = [{", ".join(map(str, counts_))}]
            int[] faceVertexIndices = [{", ".join(map(str, idx_))}]
            point3f[] points = [{", ".join(fmt3(v) for v in pts_)}]
            texCoord2f[] primvars:st = [{", ".join(f"({a:.4f}, {b:.4f})" for a, b in st_)}] (interpolation = "faceVarying")
            color3f primvars:tint = {fmt3(linear(TINT[look]))}
            int mjc:contype = 0
            int mjc:conaffinity = 0
        }}
"""
        looks += layout_kit.look_text(look, maps, "tint", linear(TINT[look]), root="/layout")
        low.append((look, f"/layout/Looks/{look}_flat"))
        high.append((look, f"/layout/Looks/{look}"))
    return meshes, looks, coll, low, high


left_meshes, left_looks, left_coll, left_low, left_high = leftover_meshes()


def left_over(bindings):
    if not bindings:
        return ""
    return (f'            over "{FILL}"\n            {{\n' + "".join(f'                over "{m}"\n                {{\n                    rel material:binding = <{b}>\n                }}\n' for m, b in bindings)
            + "            }\n")


body = ""
for part, ids in groups.items():
    body += f'    def Scope "{part}"\n    {{\n' + "".join(piece_text(i, pieces[i]) for i in ids) + "    }\n\n"
_coll = [(i, p) for i, p in enumerate(pieces) if p["collider"] and layout_kit.PIECES[p["kind"]]["collider"]]
# walls' boxes apart from the ground's: the street layer's low look turns the ground (and its boxes) off, walls stay
colliders = "".join(collider_text(i, p) for i, p in _coll if p["kind"].startswith("wall"))
colliders_ground = "".join(collider_text(i, p) for i, p in _coll if not p["kind"].startswith("wall"))
usd = f"""#usda 1.0
(
    defaultPrim = "layout"
    doc = "The ground and walls laid from the modular kit (layout.py): {', '.join(f'{v} {k}' for k, v in counts.items())}; every piece a solid, a box collider each"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "layout" (
    variants = {{
        string lod = "{LOD_DEFAULT}"
    }}
    prepend variantSets = "lod"
)
{{
    variantSet "lod" = {{
        "low" {{
{lod_over("low")}{left_over(left_low)}        }}
        "medium" {{
{lod_over("medium")}{left_over(left_high)}        }}
        "high" {{
{lod_over("high")}{left_over(left_high)}        }}
    }}

{body}    def Scope "{FILL}"
    {{
{left_meshes}    }}

    def Scope "Looks"
    {{
{left_looks}    }}

    def Scope "collision"
    {{
{colliders}    }}

    def Scope "collision_ground"
    {{
{colliders_ground}{left_coll}    }}
}}
"""
(OUT / "layout.usda").write_text(usd)
(OUT / "pieces.json").write_text(json.dumps({"how": "layout.py: each placed kit piece (anchor = where its local origin is, rot columns = its axes, scale)", "pieces": pieces, "rejected": REJ,
                                         "slabs": [{"look": e[0], "area_m2": round(e[1].area, 2), "top": e[3], "depth": round(e[4], 2),
                                                    "outline": np.array(e[1].exterior.coords).round(2).tolist()} for e in leftovers],
                                         "curb_lines": [l["xy"].round(3).tolist() for l in lines]}))
(OUT / "curbs_measured.json").write_text(json.dumps({"how": "layout.py: per curb piece, the curb's measured top and road foot (medians of ground_labels.py's cross-sections within 0.6 m), its height and class (flush < 4 cm, rolled < 10, vertical < 22, high; ramp = flush between vertical stretches within 6 m)",
                                                     "stretches": CURB_STRETCHES if args.only != "walls" else []}, indent=0))
_heave_joints = []
_sw = [p for p in pieces if p["kind"] == "sidewalk_slab" and "raw_plane" in p and p.get("nraw", 0) >= 20]  # a step needs points on both sides
if _sw:
    _ctr = np.array([p["raw_plane"][3:5] for p in _sw])
    for i_, j_ in cKDTree(_ctr).query_pairs(1.7):
        m_ = (_ctr[i_] + _ctr[j_]) / 2
        ev = lambda pl, c_: pl[0] + pl[1] * (m_[0] - c_[0]) + pl[2] * (m_[1] - c_[1])
        _heave_joints.append({"at": [round(float(m_[0]), 2), round(float(m_[1]), 2)],
                              "data_step": round(abs(ev(_sw[i_]["raw_plane"], _ctr[i_]) - ev(_sw[j_]["raw_plane"], _ctr[j_])), 4),
                              "model_step": round(abs(ev(_sw[i_]["plane"], _ctr[i_]) - ev(_sw[j_]["plane"], _ctr[j_])), 4)})
(OUT / "heave.json").write_text(json.dumps({"how": "layout.py: sidewalk slabs heaved or sunk off the smooth surface by 1.5 cm or more at an edge (their own plane kept), and every joint between two slabs: the step the points show (their own planes at the joint) and the modelled one",
                                            "heaved": HEAVED, "joints": _heave_joints}, indent=0))
(OUT / "walls.json").write_text(json.dumps({"how": "the wall lines layout.py laid bays along, after joining corners (street face f0-f1, normal toward the street, bottom/top z)",
                                            "duplicates_carried": CARRIED, "walls": [{"id": w["id"], "f0": w["f0"].round(3).tolist(), "f1": w["f1"].round(3).tolist(), "normal": w["normal"].round(4).tolist(),
                                                       "bottom": w["bottom"], "top": w["top"]} for w in walls], "joins": joins}, indent=1))
(OUT / "meta.json").write_text(json.dumps({"counts": counts, "wall_counts": wall_counts, "curb_lines": len(lines), "curb_m": round(sum(l["length"] for l in lines), 1),
                                           "walls": len(walls), "region": args.region}, indent=1))


def overview(path, S=4):
    """Top-down: leftover slabs (road grey, sidewalk light blue, raised and canopies orange), pieces outlined (curbs
    red, sidewalk slabs beige, road slabs dark grey, walls black, paint yellow), refused pieces as red dots."""
    xs = np.array([p["anchor"][:2] for p in pieces] or [[0, 0]])
    lo, hi = xs.min(0) - 5, xs.max(0) + 5
    W, H = int((hi[0] - lo[0]) * S), int((hi[1] - lo[1]) * S)
    img = np.full((H, W, 3), 255, np.uint8)
    P = lambda q: np.array([[(x - lo[0]) * S, H - (y - lo[1]) * S] for x, y in q]).astype(np.int32)
    look_bgr = {"asphalt": (150, 150, 150), "slab": (235, 220, 200), "concrete": (60, 140, 230)}
    for e in leftovers:
        cv2.fillPoly(img, [P(np.array(e[1].exterior.coords))], look_bgr.get(e[0], (200, 0, 200)))
    kind_bgr = {"curb": (0, 0, 220), "sidewalk_slab": (170, 210, 240), "road_slab": (90, 90, 90), "paint": (0, 220, 255), "cover": (40, 40, 40)}
    for p in pieces:
        spec = layout_kit.PIECES[p["kind"]]
        lo_, hi_ = (np.array(v) for v in (spec["collider"] or ((-0.5, -0.5, 0), (0.5, 0.5, 0))))
        rot, sc, a = np.array(p["rot"]), np.array(p["scale"]), np.array(p["anchor"])
        corners = [a + rot @ (sc * np.array([x, y, 0])) for x, y in ((lo_[0], lo_[1]), (hi_[0], lo_[1]), (hi_[0], hi_[1]), (lo_[0], hi_[1]))]
        poly = P([c[:2] for c in corners])
        color = (0, 0, 0) if p["part"] == "walls" else kind_bgr.get(p["kind"], (200, 120, 200))
        cv2.fillPoly(img, [poly], color)
        cv2.polylines(img, [poly], True, (40, 40, 40), 1)
    for r in REJ:
        cv2.circle(img, tuple(P([r[1]])[0]), 2, (0, 0, 255), -1)
    cv2.imwrite(str(path), img)


overview(OUT / "overview.png")
print(f"wrote {OUT / 'layout.usda'}: {len(pieces)} pieces; top-down {OUT / 'overview.png'}")
