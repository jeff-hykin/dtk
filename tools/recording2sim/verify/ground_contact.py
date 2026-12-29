"""Does every object stand on the ground, and does the ground stay under it? For each placed thing (<root>/things/*)
in a composed scene: its base (the lowest point of its visible geometry) against the top walkable surface under its
footprint (the highest ground triangle hit by a downward ray at each of a grid of points inside its oriented
footprint, the ground being every visible mesh under <root>/ground (the laid kit, leftovers, the dock, a terrain) but
a layout's walls, and only up to 1 m over the base: higher is a canopy or ceiling over it).

Per object: gap = base - the surface's median under it (+ floats, - sunk), and poke = how far the highest ground
triangle inside its footprint rises over its base (a curb, a leftover face or a terrain poking up through a tire or a
bin's bottom). Writes <out>.json (every object) and prints the worst ones and the counts.

usage: python ground_contact.py SCENE.usda [--out FILE] [--tol 0.05] [--things things] [--only obj0001 ...]
exit code 1 when any object floats, sinks or is poked through by more than --tol.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from pxr import Usd, UsdGeom

parser = argparse.ArgumentParser()
parser.add_argument("scene", type=Path)
parser.add_argument("--out", type=Path, help="default <scene dir>/ground_contact.json")
parser.add_argument("--tol", type=float, default=0.05, help="m of gap, sinking or poke that counts")
parser.add_argument("--only", nargs="*")
parser.add_argument("--grid", type=int, default=7, help="samples per side of a footprint")
parser.add_argument("--reach", type=float, default=1.0, help="ground more than this over a base is a roof, not ground")
args = parser.parse_args()
REACH = args.reach

stage = Usd.Stage.Open(str(args.scene))
root = stage.GetDefaultPrim()
cache = UsdGeom.XformCache()
PURPOSES = (UsdGeom.Tokens.default_, UsdGeom.Tokens.render)


def visible_meshes(prim):
    for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        if not p.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(p).ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        if UsdGeom.Imageable(p).ComputePurpose() not in PURPOSES:
            continue
        mesh = UsdGeom.Mesh(p)
        pts = np.asarray(mesh.GetPointsAttr().Get() or [], float)
        if not len(pts):
            continue
        M = np.asarray(cache.GetLocalToWorldTransform(p), float)
        yield p, pts @ M[:3, :3] + M[3, :3], mesh


# ---- the ground: upward faces of every visible mesh under <root>/ground but a layout's walls (ground_surface.py,
# the same surface build_objects.py settles things on)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
from object_names import oid_of  # noqa: E402
from ground_surface import GroundSurface, road_accept, sidewalk_accept, vehicle_contact  # noqa: E402

G = GroundSurface.from_prims([root.GetChild("ground")])
print(f"ground: {len(G):,} upward triangles")


def surface_z(xy):
    """Every ground face's z under each point (a downward ray's hits)."""
    return [list(G.hits(x, y)) for x, y in xy]


# ---- each thing (what stands on the ground: not doors, windows, ceilings or awnings hung off a wall or built high;
# vehicles stand on their four tyres, checked below, not on their footprint's median)
HUNG = ("window", "door", "garage_door", "ceiling", "awning", "manhole", "car")
index_path = args.scene.parent / "objects" / "index.json"
build_of = {m["id"]: m.get("build") for m in json.loads(index_path.read_text())} if index_path.exists() else {}
rows = []
things = root.GetChild("things")
for obj in things.GetChildren() if things else []:
    if (args.only and oid_of(obj) not in args.only) or build_of.get(oid_of(obj)) in HUNG:
        continue
    pts = [w for _, w, _ in visible_meshes(obj)]
    if not pts:
        continue
    P = np.concatenate(pts)
    base = float(P[:, 2].min())
    # oriented footprint: the points within 0.3 m of the base (wheels, a bin's bottom, a pole's foot), their xy hull's
    # principal axes; sampled on a grid shrunk 10% (the very edge of a tire is not under it)
    low = P[P[:, 2] < base + 0.3][:, :2]
    c = low.mean(0)
    _, _, vt = np.linalg.svd(low - c, full_matrices=False)
    loc = (low - c) @ vt.T
    a0, a1 = loc.min(0) * 0.9, loc.max(0) * 0.9
    u = np.linspace(0, 1, args.grid)
    gu, gv = np.meshgrid(a0[0] + u * (a1[0] - a0[0]), a0[1] + u * (a1[1] - a0[1]))
    samples = c + np.c_[gu.ravel(), gv.ravel()] @ vt
    hits = surface_z(samples)
    # the walkable surface under a point: its highest hit no more than 1 m over the base (anything higher is a
    # canopy, a ceiling or a roof over the thing, not ground it could sink into)
    tops = np.array([max([z for z in h if z < base + REACH], default=np.nan) for h in hits])
    if np.isnan(tops).all():
        rows.append({"id": oid_of(obj), "build": build_of.get(oid_of(obj)), "base": round(base, 3), "gap": None, "poke": None, "under": "no ground"})
        continue
    under = float(np.nanmedian(tops))
    # what build_objects.py's settling does: each of the base's own points (its lowest 15 cm) on the highest face under
    # it, the thing raised or lowered to the highest of them
    foot = P[P[:, 2] < base + 0.15][:, :2]
    foot = foot[:: max(1, len(foot) // 200)]
    ftops = np.array([max([z for z in h if z < base + REACH], default=np.nan) for h in surface_z(foot)])
    settle = round(float(np.nanmax(ftops)) - base, 3) if not np.isnan(ftops).all() else None
    rows.append({"id": oid_of(obj), "build": build_of.get(oid_of(obj)), "base": round(base, 3), "surface": round(under, 3), "gap": round(base - under, 3),
                 "poke": round(float(np.nanmax(tops)) - base, 3), "footprint_m": [round(float(x), 2) for x in (a1 - a0) / 0.9],
                 "covered": round(float(np.mean(~np.isnan(tops))), 2), "settle_dz": settle})

# ---- vehicles: each of the four wheels' gap to the road alone (target +-2 cm), and how far over the sidewalk it reaches
_pieces = args.scene.parent / "layout" / "pieces.json"
_pj = next(iter(sorted(args.scene.parent.glob("layout.v*/pieces.json"), key=lambda p: int(p.parent.name.split("v")[-1]))[-1:]), None) if not _pieces.exists() else _pieces
_lay = args.scene.parent / "layers" / "layout.usda"
if _lay.exists():  # the live layout version the scene references
    import re as _re
    _m = _re.search(r"@\.\./(layout\.v\d+)/layout\.usda@", _lay.read_text())
    if _m:
        _pj = args.scene.parent / _m.group(1) / "pieces.json"
ROAD, SIDE = road_accept(_pj or ""), sidewalk_accept(_pj or "")
vehicles = []
for obj in things.GetChildren() if things else []:
    if build_of.get(oid_of(obj)) != "car" or (args.only and oid_of(obj) not in args.only):
        continue
    pts = [w for _, w, _ in visible_meshes(obj)]
    if not pts:
        continue
    P = np.concatenate(pts)
    vc = vehicle_contact(G, P, ROAD, SIDE)
    gaps = [w["gap"] for w in vc["wheels"] if w["gap"] is not None]
    vehicles.append({"id": oid_of(obj), "wheel_gaps": [w["gap"] for w in vc["wheels"]], "overlap_m": vc["overlap_m"],
                     "push": vc["push"], "settle_dz": vc.get("settle_dz"),
                     "worst_gap": max(gaps, key=abs) if gaps else None})
wheels_bad = [v for v in vehicles if v["worst_gap"] is not None and abs(v["worst_gap"]) > 0.02]
over_curb = [v for v in vehicles if v["overlap_m"] > 0.02]
print(f"vehicles: {len(vehicles)}, a wheel off the road by more than 2 cm: {len(wheels_bad)}  "
      + ", ".join(f"{v['id']} {v['worst_gap']:+.2f}" for v in sorted(wheels_bad, key=lambda v: -abs(v['worst_gap']))[:8]))
print(f"vehicles over the sidewalk or curb: {len(over_curb)}  " + ", ".join(f"{v['id']} {v['overlap_m']:.2f} m" for v in sorted(over_curb, key=lambda v: -v['overlap_m'])[:8]))

bad_float = [r for r in rows if r["gap"] is not None and r["gap"] > args.tol]
bad_sink = [r for r in rows if r["gap"] is not None and r["gap"] < -args.tol]
bad_poke = [r for r in rows if r["poke"] is not None and r["poke"] > args.tol]
none = [r for r in rows if r["gap"] is None]
out = args.out or args.scene.parent / "ground_contact.json"
out.write_text(json.dumps({"scene": str(args.scene), "tol_m": args.tol, "objects": len(rows), "vehicles": vehicles,
                           "vehicle_wheel_off": len(wheels_bad), "vehicle_over_sidewalk": len(over_curb), "floating": len(bad_float),
                           "sunk": len(bad_sink), "poked": len(bad_poke), "no_ground": len(none), "rows": rows}, indent=1))
for name, lst, key in (("sunk", bad_sink, "gap"), ("floating", bad_float, "gap"), ("poked through", bad_poke, "poke")):
    worst = sorted(lst, key=lambda r: -abs(r[key]))[:8]
    print(f"{name}: {len(lst)}  " + ", ".join(f"{r['id']} {r[key]:+.2f}" for r in worst))
print(f"{len(rows)} objects, {len(none)} with no ground under them -> {out}")
sys.exit(1 if bad_float or bad_sink or bad_poke or wheels_bad or over_curb else 0)
