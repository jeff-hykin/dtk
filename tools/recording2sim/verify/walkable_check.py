"""Every placed staircase and door, checked at the mesh level against the scene's colliders: can you walk it?

The colliders are every prim with PhysicsCollisionAPI (instance proxies included: what the sim collides with). Each
is convex (a hull, a box, a slab), so a vertical line through it spans [lowest hit, highest hit]: that span is solid.
On a 0.1 m grid of vertical lines, per staircase (model/objects info.stairs: top_edge/top_z when build_objects
measured the treads, else its box on its pose z) and per door / roll-up door (on its facade, bottom at its pose z):

- clearance: nothing solid in the flight from 15 cm over each tread's line to 2.0 m over it (head room), and nothing
  in the doorway (across its width, 0.2 m either side of the face) from 10 cm over the sill to 2.0 m;
- a standable surface at both ends: the stairs' foot (0.6 m before it, at the bottom) and top (1 m beyond the top
  edge, at the top step), and both sides of a door (0.3-1.0 m out, at the sill), each within 12 cm (doors: one doorstep, 22 cm) on
  70% of the grid with 2 m of head room over the first 0.6 m.

Every check runs twice: on the colliders (what the sim walks on) and on what is drawn at the coarsest lod (every
"lod" variant set to low, as World Builder draws it; kind "<kind> (visible)"), each visible mesh a surface: a landing
that is collision-only, or a dock top drawn only at a finer lod, still looks like stairs to nowhere.
The flight or door itself is left out of its own checks. Each failure names what blocks it (prim paths). Then look at
the photo against it and decide: model what is there (dock.py's landings, a floor, an opened wall), or keep it with
a reason in that object's decisions.jsonl line: `"walkable_kept": {"door back": "the building's inside is not
modelled"}` (keys are the check kinds below), `"landing": "none", "why": ...` for a stairs top. A loading dock's
roll-up door at truck height is the typical real exception. Writes SIM_BUILD/verify/walkable.json; exit code 1
while any failure is undecided.

usage: python walkable_check.py SIM_BUILD SCENE.usda
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from pxr import Usd, UsdGeom

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
from object_names import find  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("sim_build", type=Path)
parser.add_argument("scene", type=Path)
parser.add_argument("--only", nargs="*", help="these object ids only (a quick recheck)")
args = parser.parse_args()
SB = args.sim_build
model = SB / "model"
HEAD = 2.0
STEP = 0.22  # a door may have one step at its threshold (a riser up to 22 cm); more is a stair to model

decisions = {}
for dp in (model / "decisions.jsonl", model / "decisions_extra.jsonl"):
    if dp.exists():
        for line in dp.read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                decisions[d.get("id")] = d
facades = {f["id"] if isinstance(f["id"], str) else f"f{f['id']:03d}": f for f in json.loads((model / "facades" / "index.json").read_text())}
boxes = {o["id"]: o["box"] for o in json.loads((SB / "detect" / "objects.json").read_text())["objects"]}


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


def grid(origin, ax_t, ts, ax_w, ws):
    return np.array([origin + ax_t * t + ax_w * w for t in ts for w in ws])


# ---------------------------------------------------------------- the checks: (xy grid, what is expected there)
# kind "surface": a standable surface at z (tol) with head room; kind "clear": nothing solid in [zlo(xy), zhi(xy)]
stage = Usd.Stage.Open(str(args.scene))
_xf = UsdGeom.XformCache()


def moved(oid):
    """What the scene does to an object as built (its file's points are world points): a door set into its opening
    or recess (dock layer), a flight seated on the street (settle layer), a hand placement; a row-vector 4x4."""
    obj = find(stage.GetPrimAtPath(f"/{stage.GetDefaultPrim().GetName()}/things"), oid)
    prim = obj.GetChild("visuals") if obj else None
    return np.asarray(_xf.GetLocalToWorldTransform(prim), float) if prim else np.eye(4)


def at(M, xy, z):
    q = np.r_[xy, z, 1.0] @ M
    return q[:2], float(q[2])


checks = []
for f in sorted((model / "objects").glob("obj*.json")):
    if args.only and f.stem not in args.only:
        continue
    o = json.loads(f.read_text())
    g = stairs_geometry(o)
    if g is not None:
        e0, e1, climb = g["e0"], g["e1"], g["climb"]
        mid, across = (e0 + e1) / 2, (e1 - e0) / max(np.linalg.norm(e1 - e0), 1e-6)
        # the flight as the scene has it: its top and foot through what the scene did to it
        M = moved(f.stem)
        (mid, top_z), (foot_xy, foot_z) = at(M, mid, g["top_z"]), at(M, mid - climb * g["run"], g["top_z"] - g["rise"])
        e0, e1 = at(M, e0, top_z)[0], at(M, e1, top_z)[0]
        g = {**g, "top_z": top_z, "rise": top_z - foot_z, "run": float(np.linalg.norm(mid - foot_xy))}
        hw = np.linalg.norm(e1 - e0) / 2
        ww = np.arange(-hw + 0.05, hw, 0.1)
        checks.append({"id": f.stem, "kind": "stairs top", "type": "surface", "z": g["top_z"], "tol": 0.12,
                       "xy": grid(mid, climb, np.arange(0.05, 1.0, 0.1), across, ww)})
        checks.append({"id": f.stem, "kind": "stairs foot", "type": "surface", "z": foot_z, "tol": 0.12,
                       "xy": grid(mid - climb * g["run"], -climb, np.arange(0.05, 0.6, 0.1), across, ww)})
        ts = np.arange(0.05, g["run"], 0.1)
        xy = grid(mid - climb * g["run"], climb, ts, across, ww)
        line_z = foot_z + g["rise"] * np.repeat(ts, len(ww)) / g["run"]
        checks.append({"id": f.stem, "kind": "stairs clearance", "type": "clear", "xy": xy, "zlo": line_z + 0.15, "zhi": line_z + HEAD})
    elif o.get("build") in ("door", "garage_door"):
        fac = facades.get(o.get("info", {}).get("facade"))
        if fac is None:
            continue
        n = np.array(fac["box"]["normal"], float)
        along = np.array([-n[1], n[0]])
        x, y, z, _ = o["pose"]
        p0 = np.array(fac["box"]["front0"]) + n * fac.get("offset", 0.0)
        c = np.array([x, y])
        c = c - n * ((c - p0) @ n)  # onto the face
        thick = 0.4  # the facade slab behind the face (facade_model --thickness)
        # where the scene put it: slid along its wall; set back behind the slab (a recess's back), its own plane is the face
        c_, z = at(moved(f.stem), c, z)
        c = c_ if (c_ - p0) @ n < -thick else c_ - n * ((c_ - p0) @ n)
        width = float(o.get("decision", {}).get("width") or (boxes.get(f.stem, {}).get("size", [1.0])[0] if o["build"] == "garage_door" else 1.0))
        hw = max(width, 0.6) / 2
        ww = np.arange(-hw + 0.1, hw - 0.05, 0.1)
        checks.append({"id": f.stem, "build": o["build"], "kind": "door front", "type": "surface", "z": z, "tol": STEP,
                       "xy": grid(c, n, np.arange(0.35, 1.0, 0.1), along, ww)})
        checks.append({"id": f.stem, "build": o["build"], "kind": "door back", "type": "surface", "z": z, "tol": STEP,
                       "xy": grid(c - n * thick, -n, np.arange(0.35, 1.0, 0.1), along, ww)})
        xy = grid(c, -n, np.arange(-0.2, thick + 0.2, 0.1), along, ww)
        checks.append({"id": f.stem, "build": o["build"], "kind": "doorway", "type": "clear", "xy": xy,
                       "zlo": np.full(len(xy), z + 0.1), "zhi": np.full(len(xy), z + HEAD)})

# ---------------------------------------------------------------- the scene's colliders (and visuals) near the checks, as triangles
allxy = np.concatenate([q["xy"] for q in checks])
lo, hi = allxy.min(0) - 2, allxy.max(0) + 2
CUBE = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float)
CUBE_F = np.array([(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)])


def in_box(T):
    return (T[:, :, 0].max(1) >= lo[0]) & (T[:, :, 0].min(1) <= hi[0]) & (T[:, :, 1].max(1) >= lo[1]) & (T[:, :, 1].min(1) <= hi[1])


def gather(collider):
    """The triangles near the checks: of every collider (each convex piece an owner), or of every visible mesh/cube that
    is not a collider (each prim an owner), as the stage composes now."""
    xcache = UsdGeom.XformCache()
    paths, tri_list, owner_list = [], [], []
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if ("PhysicsCollisionAPI" in prim.GetAppliedSchemas()) != collider:
            continue
        if not collider:
            img = UsdGeom.Imageable(prim)
            if not img or img.ComputeVisibility() == UsdGeom.Tokens.invisible or img.ComputePurpose() not in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render):
                continue
        M = np.array(xcache.GetLocalToWorldTransform(prim)).T  # column vectors
        if prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            P = np.array(mesh.GetPointsAttr().Get() or [], float)
            if not len(P):
                continue
            W = P @ M[:3, :3].T + M[:3, 3]
            if W[:, 0].max() < lo[0] or W[:, 0].min() > hi[0] or W[:, 1].max() < lo[1] or W[:, 1].min() > hi[1]:
                continue
            counts = np.array(mesh.GetFaceVertexCountsAttr().Get(), int)
            idx = np.array(mesh.GetFaceVertexIndicesAttr().Get(), int)
            starts = np.r_[0, np.cumsum(counts)[:-1]]
            F = np.array([(idx[s], idx[s + k], idx[s + k + 1]) for s, n_ in zip(starts, counts) for k in range(1, n_ - 1)])
            T = W[F]
            near = in_box(T)
            F, T = F[near], T[near]
            # a collider mesh of many convex pieces (the ground's slabs): each face's piece is its connected component
            comp = np.zeros(len(T), int)
            if collider and len(F) > 12:
                from scipy.sparse import coo_matrix
                from scipy.sparse.csgraph import connected_components
                rows = np.repeat(np.arange(len(F)), 3)
                A = coo_matrix((np.ones(len(rows)), (rows, F.ravel())), shape=(len(F), len(W))).tocsr()
                _, comp = connected_components((A @ A.T) > 0, directed=False)
        elif prim.IsA(UsdGeom.Cube):
            size = UsdGeom.Cube(prim).GetSizeAttr().Get() or 2.0
            T = ((CUBE * size / 2) @ M[:3, :3].T + M[:3, 3])[CUBE_F]
            comp = np.zeros(len(T), int)
        else:
            continue
        keep = in_box(T)
        if keep.any():
            base = len(paths)
            uniq, inv = np.unique(comp[keep], return_inverse=True)
            paths += [prim.GetPath().pathString] * len(uniq)
            tri_list.append(T[keep])
            owner_list.append(base + inv)
    TRI = np.concatenate(tri_list) if tri_list else np.zeros((0, 3, 3))
    return {"tri": TRI, "own": np.concatenate(owner_list) if owner_list else np.zeros(0, int), "paths": np.array(paths),
            "tlo": TRI[:, :, :2].min(1), "thi": TRI[:, :, :2].max(1), "convex": collider}


def coarsest_lods():
    """Every lod variant set switched to its coarsest look (low), what World Builder draws, in the session layer."""
    stage.SetEditTarget(Usd.EditTarget(stage.GetSessionLayer()))
    switched = 1
    while switched:  # a switch can bring in nested lod sets
        switched = 0
        for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
            vs = prim.GetVariantSets()
            if "lod" in vs.GetNames() and not prim.IsInstanceProxy():
                v = vs.GetVariantSet("lod")
                if "low" in v.GetVariantNames() and v.GetVariantSelection() != "low":
                    v.SetVariantSelection("low")
                    switched += 1


GEO = {"collider": gather(True)}
coarsest_lods()
GEO["visible"] = gather(False)
for k, g in GEO.items():
    print(f"{len(g['tri']):,} {k} triangles ({len(g['paths'])} pieces) near {len(checks)} checks")


def solids_at(geo, x, y, skip):
    """[(piece, zmin, zmax)] a vertical line through (x, y) passes, leaving out prims with `skip`: a collider piece is
    convex, so the span between its hits is solid; a visible mesh is a surface, so each hit is its own (zero-thick) piece."""
    TRI, paths = geo["tri"], geo["paths"]
    c = (geo["tlo"][:, 0] <= x) & (geo["thi"][:, 0] >= x) & (geo["tlo"][:, 1] <= y) & (geo["thi"][:, 1] >= y)
    if not c.any():
        return []
    A, B, C = TRI[c, 0], TRI[c, 1], TRI[c, 2]
    v0, v1 = B[:, :2] - A[:, :2], C[:, :2] - A[:, :2]
    v2 = np.array([x, y]) - A[:, :2]
    den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    good = np.abs(den) > 1e-12
    sd = np.where(good, den, 1)
    a = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / sd
    b = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / sd
    inside = good & (a >= -1e-6) & (b >= -1e-6) & (a + b <= 1 + 1e-6)
    z = (A[:, 2] + a * (B[:, 2] - A[:, 2]) + b * (C[:, 2] - A[:, 2]))[inside]
    own = geo["own"][c][inside]
    if not geo["convex"]:
        return [(k, float(zz), float(zz)) for k, zz in zip(own, z) if skip not in paths[k]]
    out = []
    for k in np.unique(own):
        if skip in paths[k]:
            continue
        zz = z[own == k]
        out.append((k, float(zz.min()), float(zz.max())))
    return out


results = []
for q in checks:
    for layer, geo in GEO.items():
        paths = geo["paths"]
        # the object's own prim (things/<kind>_<id>) left out of its own check
        own = find(stage.GetPrimAtPath(f"/{stage.GetDefaultPrim().GetName()}/things"), q["id"])
        skip = f"/{own.GetName() if own else q['id']}"
        blockers = {}
        if q["type"] == "surface":
            good = 0
            surf = []
            for i, (x, y) in enumerate(q["xy"]):
                s = solids_at(geo, x, y, skip)
                # the highest top at or under the expected height (+ tol), and nothing solid in the head room over it
                tops = [zx for _, _, zx in s if zx <= q["z"] + q["tol"]]
                top = max(tops) if tops else np.nan
                surf.append(top)
                ok = abs(top - q["z"]) <= q["tol"] if tops else False
                for k, zn, zx in s:
                    if zn < q["z"] + HEAD and zx > q["z"] + q["tol"]:
                        ok = False
                        blockers.setdefault(paths[k], []).append((zn, zx))
                good += ok
            share = good / len(q["xy"])
            r = {"surface_share": round(share, 2), "median_surface_z": None if np.all(np.isnan(surf)) else round(float(np.nanmedian(surf)), 3),
                 "expected_z": round(q["z"], 3), "ok": share >= 0.7}
        else:
            hit = 0
            for (x, y), zl, zh in zip(q["xy"], q["zlo"], q["zhi"]):
                s = [(k, zn, zx) for k, zn, zx in solids_at(geo, x, y, skip) if zn < zh and zx > zl]
                hit += bool(s)
                for k, zn, zx in s:
                    blockers.setdefault(paths[k], []).append((zn, zx))
            share = hit / len(q["xy"])
            r = {"blocked_share": round(share, 2), "ok": share <= 0.1}
        top3 = sorted(blockers.items(), key=lambda kv: -len(kv[1]))[:3]
        kind = q["kind"] if layer == "collider" else f"{q['kind']} (visible)"  # what the sim collides with / what the viewer draws
        r = {"id": q["id"], "kind": kind, "layer": layer, **r, "blocked_by": [p for p, _ in top3],
             "blocker_z": [[round(float(np.median([a for a, _ in v])), 2), round(float(np.median([b for _, b in v])), 2)] for _, v in top3]}
        dec = decisions.get(q["id"], {})
        kept = dec.get("walkable_kept", {}).get(kind, dec.get("walkable_kept", {}).get(q["kind"]))  # a kept reason covers both views
        if kept is None and q.get("build") == "garage_door" and q["kind"] in ("door back", "doorway"):
            kept = "a roll-up stays closed in front of its wall (Jeff 12-19: bring it forward, leave the wall as is)"
        if kept is None and q["kind"] == "stairs top" and dec.get("landing") == "none":
            kept = dec.get("why", "decided: nothing there")
        if not r["ok"] and kept:
            r["kept"] = kept
        results.append(r)

bad = [r for r in results if not r["ok"] and "kept" not in r]
(SB / "verify" / "walkable.json").write_text(json.dumps({"scene": str(args.scene), "head_room_m": HEAD, "visible_lod": "low", "checks": results}, indent=1))
for r in results:
    mark = "ok  " if r["ok"] else ("kept" if "kept" in r else "FAIL")
    what = (f"{r['surface_share']:.0%} standable at {r['expected_z']} m (surface {r['median_surface_z']})" if "surface_share" in r
            else f"{r['blocked_share']:.0%} blocked")
    by = (f"; blocked by " + ", ".join(f"{'/'.join(p.split('/')[2:4])} (z {zb[0]}..{zb[1]})" for p, zb in zip(r["blocked_by"], r["blocker_z"]))
          if r["blocked_by"] and not r["ok"] else "")
    print(f"{mark} {r['id']} {r['kind']}: {what}{by}" + (f" [kept: {r['kept']}]" if "kept" in r else ""))
print(f"{len(bad)} of {len(results)} checks fail undecided: look at each against its photo, then model it or keep it with a reason")
sys.exit(1 if bad else 0)
