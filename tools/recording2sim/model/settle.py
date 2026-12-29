"""Every ground-standing object rests on the street: the street layer's low geometry (live/layers/street.usda, the
visible ground at the low level) follows the layout's surface and can lie a few dm under the lidar ground an object
was placed on, so it hovers. The ground is that street and the dock layer's platforms over it (a bicycle on a loading
dock stays on the dock). Per object: its bottom (a plane through its pose's foot, square to its model's up: a car
tilted along a hill) and the ground under its footprint (those lowest points' 2-D hull, sampled on
a grid and at its corners), raycast down from below a ceiling's height; the highest hit under each point is the
ground there. A vehicle moves in z by the smallest clearance, so it touches and no wheel sinks into a curb or a
raised slab; anything else rests on the ground under most of its footprint (the median clearance): over a slope or an
edge in the street it sinks into the high side, not floating over the low one on its highest hit (aic_loop1: a bench and
planters on sloped lots).

A flight of stairs keeps its top at its landing and its foot is seated on the street where you step off it (the
median ground under its first tread and one tread out in front, below its top): stretched or squashed in z about its
top (every riser alike), so it neither floats nor stands sunk into the street at its base.

Not moved: what hangs on or belongs to a building (doors, windows, garage doors, ceilings, columns) and a
library model meta.json calls "mounted" (signal heads on a street light's pole); an object with no street under it.

Measured on the live scene with the settle layer itself muted, so the result is a function of the other layers. A
moved object gets an over in OUT (the settle owner layer, see write_layer): only at the low level, where the street
is the ground; a hand placement (placement layer) still moves the object as a whole.

usage: python settle.py WS_ROOT OUT.usda [--report FILE.json] [--measure]
  --measure: nothing written but the report, measured with the settle layer on (what the scene shows now)
"""

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from pxr import Gf, Sdf, Usd, UsdGeom

from object_names import oid_of

ROOT = "dimpi5_loop"
ASSETS = Path.home() / ".cache" / "recording2sim" / "assets"
# a collider point this close to its base touches the ground (the ground checks' own tolerance, ground_contact.py)
CONTACT = 0.05
# samples per side of a footprint's grid (ground_contact.py's default)
GRID = 7
# dock.py: a surface 2.4 m or more over the floor is a ceiling; nothing stands on one
CEILING = 2.4
# kinds that belong to a building, not the ground
BUILDING_KINDS = {"door", "window", "garage_door", "ceiling", "column"}
# kinds that stand on their wheels (build_objects.py VEHICLES): seated on their highest hit
VEHICLES = ("car",)


def mesh_of(prims) -> tuple[list, list]:
    """World points and triangles of the visible, non-collider meshes under the given prims."""
    verts, faces, n = [], [], 0
    for prim in prims:
        cache = UsdGeom.XformCache()  # each prim may come from its own stage
        for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
            if (not p.IsA(UsdGeom.Mesh) or "/collision" in str(p.GetPath()) or UsdGeom.Imageable(p).ComputePurpose() == UsdGeom.Tokens.guide
                    or UsdGeom.Imageable(p).ComputeVisibility() == UsdGeom.Tokens.invisible):
                continue
            m = UsdGeom.Mesh(p)
            pts = np.asarray(m.GetPointsAttr().Get() or [], float)
            counts = np.asarray(m.GetFaceVertexCountsAttr().Get() or [], int)
            idx = np.asarray(m.GetFaceVertexIndicesAttr().Get() or [], int)
            if not len(pts) or not len(counts):
                continue
            M = np.asarray(cache.GetLocalToWorldTransform(p), float)
            starts = np.r_[0, np.cumsum(counts)[:-1]]
            tris = [[idx[s], idx[s + k], idx[s + k + 1]] for s, c in zip(starts, counts) for k in range(1, c - 1)]
            verts.append(pts @ M[:3, :3] + M[3, :3])
            faces.append(np.asarray(tris, int) + n)
            n += len(pts)
    return verts, faces


def ground_mesh(street_layer: Path, stage) -> trimesh.Trimesh | None:
    """The low level's ground: the street layer's low geometry, and the dock layer's platforms (a loading dock or a
    landing stands over the street it covers; its ceilings are above anything standing under them)."""
    street_stage = Usd.Stage.Open(str(street_layer))
    street = street_stage.GetPrimAtPath(f"/{ROOT}/ground/street")
    if not street:
        return None
    street.GetVariantSet("lod").SetVariantSelection("low")
    dock = stage.GetPrimAtPath(f"/{ROOT}/ground/dock")
    verts, faces = mesh_of([street] + ([dock] if dock else []))
    return trimesh.Trimesh(np.vstack(verts), np.vstack(faces), process=False) if verts else None


def mounted(lib: list) -> bool:
    """Every library model the object is made of hangs on something else."""
    metas = [json.loads((ASSETS / x["asset"] / "meta.json").read_text()) for x in lib if (ASSETS / x["asset"] / "meta.json").exists()]
    return bool(metas) and all(m.get("mounted") for m in metas)


def collider_points(prim, cache) -> np.ndarray:
    out = []
    for p in Usd.PrimRange(prim.GetChild("collision"), Usd.TraverseInstanceProxies()) if prim.GetChild("collision") else []:
        if p.IsA(UsdGeom.Mesh):
            pts = np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get() or [], float)
            if len(pts):
                M = np.asarray(cache.GetLocalToWorldTransform(p), float)
                out.append(pts @ M[:3, :3] + M[3, :3])
    return np.vstack(out) if out else np.zeros((0, 3))


def footprint_samples(contact: np.ndarray) -> np.ndarray:
    """Points over the contact patch's 2-D convex hull: its corners, its centroid and a GRID x GRID grid inside it."""
    xy = contact[:, :2]
    try:
        hull = xy[trimesh.convex.hull_points(xy)] if len(xy) >= 3 else xy
    except Exception:
        hull = xy
    from matplotlib.path import Path as Poly

    lo, hi = xy.min(0), xy.max(0)
    g = np.stack(np.meshgrid(np.linspace(lo[0], hi[0], GRID), np.linspace(lo[1], hi[1], GRID)), -1).reshape(-1, 2)
    inside = g[Poly(hull).contains_points(g)] if len(hull) >= 3 else g
    return np.vstack([hull, inside, xy.mean(0, keepdims=True)])


def ground_under(ground: trimesh.Trimesh, xy: np.ndarray, top: np.ndarray) -> np.ndarray:
    """The highest ground hit under each xy, below its own `top` (NaN where none)."""
    loc, ray, _ = ground.ray.intersects_location(np.c_[xy, top], np.tile([0.0, 0.0, -1.0], (len(xy), 1)), multiple_hits=True)
    best = np.full(len(xy), -np.inf)
    if len(loc):
        np.maximum.at(best, ray, loc[:, 2])
    return np.where(np.isfinite(best), best, np.nan)


def up_axis(rec: dict, frame: np.ndarray) -> np.ndarray:
    """The object's up in the world: its library model's (a car tilted to its street: build_objects.py tilt_deg),
    else straight up; turned by the frame it is placed in (row-vector 4x4)."""
    lib = rec.get("library") or []
    up = np.asarray(lib[0]["matrix"], float)[:3, 2] if lib else np.array([0.0, 0.0, 1.0])
    up = up @ frame[:3, :3]
    return up / np.linalg.norm(up)


def seat_stairs(st: dict, rec: dict, P: np.ndarray, ground: trimesh.Trimesh) -> dict:
    """A flight's z stretch about its top (P: its prim's frame, row-vector 4x4) that puts its foot on the street's median
    ground under its first tread and one tread out in front; the over for its children in "matrix" (16 numbers)."""
    climb = np.array([np.cos(st["yaw"]), np.sin(st["yaw"])])
    across = np.array([-climb[1], climb[0]])
    if "top_edge" in st:
        mid, top = np.mean(np.array(st["top_edge"], float), 0), float(st["top_z"])
    else:
        mid = np.array(st["center"], float) + climb * (st["run"] / 2 - st.get("landing", 0.0))
        top = float(rec["pose"][2]) + float(st["rise"])
    q = np.r_[mid, top, 1.0] @ P  # as the scene now has it (a hand placement)
    mid, top = q[:2], float(q[2])
    foot = mid - climb * st["run"]
    tread = float(st.get("tread") or st["run"] / max(st.get("steps", 1), 1))
    hw = st["width"] / 2
    xy = np.array([foot + climb * t + across * w for t in np.linspace(-tread, tread, GRID) for w in np.linspace(-hw, hw, GRID)])
    z = ground_under(ground, xy, np.full(len(xy), top))
    if np.isnan(z).all():
        return {"skip": "no street under its foot"}
    g = float(np.nanmedian(z))
    rise = float(st["rise"])
    if top - g <= 0:
        return {"skip": "the street at its foot is over its top"}
    k = (top - g) / rise
    W = np.eye(4)
    W[2, 2], W[3, 2] = k, top * (1 - k)  # z' = top + k (z - top)
    L = P @ W @ np.linalg.inv(P)  # in its prim's frame: the children's own op
    return {"foot": round(top - rise, 4), "gap": round(top - rise - g, 4), "hits": int(np.isfinite(z).sum()),
            "spread": round(float(np.nanmax(z) - np.nanmin(z)), 4), "rise": round(top - g, 4), "matrix": L.ravel().tolist()}


def measure(ws_root: Path, with_settle: bool) -> list[dict]:
    live = ws_root / "live"
    stage = Usd.Stage.Open(str(live / "scene.usda"), Usd.Stage.LoadAll)
    settle = live / "layers" / "settle.usda"
    if settle.exists() and not with_settle:
        stage.MuteLayer(str(settle))
    ground = ground_mesh(live / "layers" / "street.usda", stage)
    if ground is None:
        raise SystemExit("no street layer (live/layers/street.usda /ground/street): nothing to settle on")
    index = {m["id"]: m for m in json.loads((live / "objects" / "index.json").read_text())}
    cache = UsdGeom.XformCache()
    out = []
    things = stage.GetPrimAtPath(f"/{ROOT}/things")
    for prim in things.GetChildren() if things else []:
        oid = oid_of(prim)
        rec = json.loads((live / "objects" / f"{oid}.json").read_text()) if (live / "objects" / f"{oid}.json").exists() else {}
        build = rec.get("build") or (index.get(oid) or {}).get("build")
        row = {"id": oid, "prim": prim.GetName(), "build": build}
        if build in BUILDING_KINDS or mounted(rec.get("library") or []):
            out.append({**row, "skip": "building part" if build in BUILDING_KINDS else "mounted"})
            continue
        st = (rec.get("info") or {}).get("stairs")
        if build == "stairs" and st:
            out.append({**row, **seat_stairs(st, rec, np.asarray(cache.GetLocalToWorldTransform(prim), float), ground)})
            continue
        pts = collider_points(prim, cache)
        if not len(pts) or "pose" not in rec:
            out.append({**row, "skip": "no collider or pose"})
            continue
        # its foot: the pose the build stood it on (its ground contact), where the scene now puts it (the visuals'
        # frame: the object's own transform and, at low, this layer's move)
        frame = cache.GetLocalToWorldTransform(prim.GetChild("visuals"))
        foot = np.array(frame.Transform(Gf.Vec3d(*rec["pose"][:3])))
        xy = footprint_samples(pts[pts[:, 2] < pts[:, 2].min() + CONTACT])
        # its bottom: the plane through its foot square to its up (a tilted car's wheels follow its street)
        up = up_axis(rec, np.asarray(frame, float))
        bottom = foot[2] - (up[0] * (xy[:, 0] - foot[0]) + up[1] * (xy[:, 1] - foot[1])) / up[2]
        # rays from below a ceiling's height over the bottom (dock.py: 2.4 m over the floor is a ceiling, not a floor)
        z = ground_under(ground, xy, np.minimum(bottom + CEILING, pts[:, 2].max()))
        if np.isnan(z).all():
            out.append({**row, "skip": "no street under it", "foot": round(float(foot[2]), 4)})
            continue
        clearance = (bottom - z)[np.isfinite(z)]
        # the move: a vehicle's lowest clearance to zero, anything else's median; spread: the median's over the lowest
        gap = clearance.min() if build in VEHICLES else np.median(clearance)
        out.append({**row, "foot": round(float(foot[2]), 4), "gap": round(float(gap), 4), "hits": int(len(clearance)),
                    "spread": round(float(np.median(clearance) - clearance.min()), 4)})
    return out


def write_layer(rows: list[dict], out: Path) -> int:
    """Each moved object's over: a "lod" variant set on things/<its prim name> whose low variant lifts or lowers its visuals and
    collider (the street is the low level's ground; medium and high stand on the layout's lidar ground, as placed).
    On the children, not the object's own transform: a hand placement over (placement layer) sets that, and a
    variant never beats it; the children become Xforms (they are Scopes in the object file) to carry the move."""
    layer = Sdf.Layer.CreateAnonymous(".usda")
    layer.ImportFromString(f'#usda 1.0\n(\n    defaultPrim = "{ROOT}"\n    metersPerUnit = 1\n    upAxis = "Z"\n'
                           f'    doc = "settle.py: at the low level each ground-standing object moved in z onto the street under its footprint"\n)\n')
    n = 0
    for r in rows:
        if "gap" not in r or abs(r["gap"]) < 5e-4:
            continue
        spec = Sdf.CreatePrimInLayer(layer, f"/{ROOT}/things/{r.get('prim', r['id'])}")
        vset = Sdf.VariantSetSpec(spec, "lod")
        spec.variantSetNameList.prependedItems = ["lod"]
        for name in ("high", "medium", "low"):
            variant = Sdf.VariantSpec(vset, name)
            if name != "low":
                continue
            for child in ("visuals", "collision"):
                c = Sdf.PrimSpec(variant.primSpec, child, Sdf.SpecifierOver, "Xform")
                if "matrix" in r:  # a flight: stretched in z about its top
                    t = Sdf.AttributeSpec(c, "xformOp:transform", Sdf.ValueTypeNames.Matrix4d)
                    t.default = Gf.Matrix4d(*r["matrix"])
                else:
                    t = Sdf.AttributeSpec(c, "xformOp:translate", Sdf.ValueTypeNames.Double3)
                    t.default = Gf.Vec3d(0, 0, -r["gap"])
                o = Sdf.AttributeSpec(c, "xformOpOrder", Sdf.ValueTypeNames.TokenArray, variability=Sdf.VariabilityUniform)
                o.default = [t.name]
        spec.variantSelections["lod"] = "low"
        n += 1
    for path in (f"/{ROOT}", f"/{ROOT}/things"):
        if layer.GetPrimAtPath(path):
            layer.GetPrimAtPath(path).specifier = Sdf.SpecifierOver
    for spec in (layer.GetPrimAtPath(f"/{ROOT}/things").nameChildren if layer.GetPrimAtPath(f"/{ROOT}/things") else []):
        spec.specifier = Sdf.SpecifierOver
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(layer.ExportToString())
    return n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ws_root", type=Path)
    ap.add_argument("out", type=Path, nargs="?")
    ap.add_argument("--report", type=Path)
    ap.add_argument("--measure", action="store_true")
    a = ap.parse_args()
    rows = measure(a.ws_root.resolve(), with_settle=a.measure)
    if a.report:
        a.report.write_text(json.dumps(rows, indent=1))
    moved = [r for r in rows if "gap" in r]
    if not a.measure:
        n = write_layer(rows, a.out)
        print(f"settle: {n} objects moved onto the street at the low level in {a.out}")
    print(f"settle: {len(moved)} on the street, |gap| > {CONTACT} m: {sum(abs(r['gap']) > CONTACT for r in moved)}; "
          f"skipped {len(rows) - len(moved)} ({', '.join(sorted({r['skip'] for r in rows if 'skip' in r}))})")
