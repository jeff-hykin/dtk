"""Mesh and model QA for the asset library and the placed objects: what MuJoCo would refuse, and what looks wrong per lod.

    PY mesh_check.py library ~/.cache/recording2sim/assets [--only car_sedan tree] [-o report.json]
    PY mesh_check.py objects SIM_LIVE/live/objects [--only obj0018] [-o report.json]

library: each <asset>/model.usda, every `lod` variant composed as the scene would see it (variant scale included):
  FAIL  a NaN point or an out-of-range index; a lod with no triangles; no `collider` (kit pieces built without one
        are INFO), or one MuJoCo would refuse
        (under 4 points, no area, or MjSpec cannot compile it as a mesh geom)
  WARN  zero-area faces over 1% of a lod's triangles; a lod whose box differs from the default lod's by over 20% on
        an axis; triangles not rising low <= medium <= high; base not on z=0 (+5 / -10 cm) or footprint centre off the
        origin (mounted kinds skip both); a size outside its kind's range; a car/bench/truck longer in y than x (front
        is +X); collider box off the visual box by over 15%; a closed mesh inside out (negative volume) or wound both ways; a lod that reads fewer primvars (body_color ...) than another
  INFO  non-manifold and boundary edges after welding points 10 um apart (open library meshes are normal; MuJoCo
        collides the convex hull, so this is not a physics problem), meshes with no material
objects: each placed object compiled the way sim2 compiles the world (compile_world, the colliding-mesh volume rule,
  take_visuals, then MjSpec.compile with discardvisual), so a FAIL here is a scene that would not load.

Exit code 1 when anything FAILs. Weld-before-counting idea from blender-skill (kajisho5, MIT); watertight/volume
reporting idea from bpy_skill (mattjamo, Apache-2.0).
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

# (match prefixes, (length range), (height range)); length = the longer of x, y
KIND_RANGES = [
    (("car_box_truck",), (5.0, 12.0), (2.4, 4.3)),
    (("car_smart",), (2.4, 3.2), (1.3, 1.8)),
    (("car_",), (3.4, 6.5), (1.2, 2.8)),
    (("bin", "trash_can", "wheelie_bin"), (0.3, 2.2), (0.5, 1.7)),
    (("hydrant",), (0.2, 0.8), (0.4, 1.2)),
    (("bollard",), (0.1, 0.6), (0.6, 1.4)),
    (("traffic_cone",), (0.2, 0.7), (0.3, 1.1)),
    (("bench",), (1.0, 3.2), (0.4, 1.2)),
    (("street_lamp",), (0.2, 4.0), (3.0, 15.0)),
    (("pole",), (0.05, 3.0), (2.0, 15.0)),
    (("traffic_light",), (0.2, 8.0), (2.0, 12.0)),
    (("traffic_signal_head",), (0.2, 1.2), (0.5, 1.6)),
    (("tree",), (0.5, 15.0), (2.0, 25.0)),
    (("planter",), (0.3, 4.0), (0.3, 1.6)),
    (("potted_plant",), (0.2, 1.5), (0.3, 2.5)),
]
FRONT_X = ("car_", "bench")
MOUNTED = ("traffic_signal_head",)  # origin at the mount, not on the ground


def kind_range(name):
    for prefixes, length, height in KIND_RANGES:
        if name.startswith(prefixes):
            return length, height
    return None


def mesh_tris(mesh, xf):
    from pxr import UsdGeom
    pts = np.asarray(mesh.GetPointsAttr().Get() or [], np.float64)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get() or [], np.int64)
    idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [], np.int64)
    bad = {"nan": int(np.isnan(pts).any()), "bad_index": int(len(idx) and (idx.min() < 0 or idx.max() >= len(pts))),
           "count_mismatch": int(counts.sum() != len(idx))}
    if any(bad.values()) or not len(counts):
        return np.zeros((0, 3), np.float64), np.zeros((0, 3), np.int64), bad
    M = np.asarray(xf, np.float64)  # USD row-vector convention
    pts = pts @ M[:3, :3] + M[3, :3]
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    tris = []
    for n in np.unique(counts):
        if n < 3:
            continue
        s = starts[counts == n]
        for j in range(1, n - 1):  # fan
            tris.append(np.stack([idx[s], idx[s + j], idx[s + j + 1]], 1))
    tris = np.concatenate(tris) if tris else np.zeros((0, 3), np.int64)
    # wind so a closed, outward-facing mesh has positive volume after the transform (a mirror or leftHanded flips it)
    if (np.linalg.det(M[:3, :3]) < 0) != (mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded):
        tris = tris[:, ::-1]
    return pts, tris, bad


def topology(pts, tris):
    """Zero-area faces, non-manifold / boundary edges after welding points 1e-5 m apart, and for a closed mesh its
    facing: 0 fine, 1 inside out (negative volume: every normal points in), 2 mixed (faces wound both ways)."""
    if not len(tris):
        return 0, 0, 0, 0
    a, b, c = (pts[tris[:, i]] for i in range(3))
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    zero = int((area < 1e-10).sum())
    _, weld = np.unique(np.round(pts / 1e-5).astype(np.int64), axis=0, return_inverse=True)
    t = weld.reshape(-1)[tris]
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
    e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    _, n = np.unique(e, axis=0, return_counts=True)
    closed = len(n) and not (n != 2).any()
    if not closed:
        return zero, int((n > 2).sum()), int((n == 1).sum()), 0
    # closed: each edge must be walked once each way, else faces disagree on which side is out
    directed = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    if len(np.unique(directed, axis=0)) < len(directed):
        return zero, 0, 0, 2
    volume = float((a * np.cross(b, c)).sum() / 6)
    return zero, 0, 0, int(volume < -1e-9)


def primvars_read(prim_meshes):
    from pxr import UsdShade
    names = set()
    for m in prim_meshes:
        mat, _ = UsdShade.MaterialBindingAPI(m.GetPrim()).ComputeBoundMaterial()
        if not mat:
            continue
        for p in _descendants(mat.GetPrim()):
            sh = UsdShade.Shader(p)
            if sh and (sh.GetIdAttr().Get() or "").startswith("UsdPrimvarReader"):
                v = sh.GetInput("varname")
                if v and v.Get() and v.Get() not in ("st", "st0", "UVMap"):
                    names.add(str(v.Get()))
    return names


def _descendants(prim):
    from pxr import Usd
    return Usd.PrimRange(prim, Usd.TraverseInstanceProxies())


def mujoco_mesh_ok(pts, tris):
    """The collider as one mesh geom in MjSpec, compiled; plus sim2's rule (4+ points, some area)."""
    import mujoco
    if len(pts) < 4:
        return "under 4 points"
    if len(tris):
        a, b, c = (pts[tris[:, i]] for i in range(3))
        if np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2 <= 1e-12:
            return "no area"
    spec = mujoco.MjSpec()
    m = spec.add_mesh()
    m.name = "c"
    m.uservert = pts.astype(np.float64).reshape(-1).tolist()
    m.userface = tris.reshape(-1).tolist()
    g = spec.worldbody.add_geom()
    g.type = mujoco.mjtGeom.mjGEOM_MESH
    g.meshname = "c"
    try:
        spec.compile()
    except Exception as e:
        return str(e).splitlines()[0]
    return None


def check_asset(path):
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(str(path))
    root = stage.GetDefaultPrim()
    out = {"asset": path.parent.name, "fail": [], "warn": [], "info": [], "lods": {}}
    vset = root.GetVariantSets().GetVariantSet("lod") if root.GetVariantSets().HasVariantSet("lod") else None
    default = vset.GetVariantSelection() if vset else None
    lods = vset.GetVariantNames() if vset else [None]
    stage.SetEditTarget(stage.GetSessionLayer())
    readers = {}
    for lod in lods:
        if lod:
            vset.SetVariantSelection(lod)
        cache = UsdGeom.XformCache()
        P, T, meshes, off, nomat = [], [], [], 0, 0
        bad_total = {}
        for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            if not p.IsA(UsdGeom.Mesh) or p.GetName() == "collider":
                continue
            if UsdGeom.Imageable(p).ComputePurpose() == UsdGeom.Tokens.guide:
                continue
            mesh = UsdGeom.Mesh(p)
            pts, tris, bad = mesh_tris(mesh, cache.GetLocalToWorldTransform(p))
            for k, v in bad.items():
                bad_total[k] = bad_total.get(k, 0) + v
            meshes.append(mesh)
            from pxr import UsdShade
            if not UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()[0]:
                nomat += 1
            P.append(pts)
            T.append(tris + off)
            off += len(pts)
        pts = np.concatenate(P) if P else np.zeros((0, 3))
        tris = np.concatenate(T) if T else np.zeros((0, 3), np.int64)
        zero, nonman, boundary, inside_out, mixed = (0, 0, 0, 0, 0)
        per_mesh = [topology(np.asarray(P[i]), T[i] - sum(len(x) for x in P[:i])) for i in range(len(P))]
        if per_mesh:
            zero, nonman, boundary = (sum(x[i] for x in per_mesh) for i in range(3))
            inside_out, mixed = sum(x[3] == 1 for x in per_mesh), sum(x[3] == 2 for x in per_mesh)
        used = np.unique(tris) if len(tris) else np.zeros(0, np.int64)
        lo, hi = (pts[used].min(0), pts[used].max(0)) if len(used) else (np.zeros(3), np.zeros(3))
        readers[lod] = primvars_read(meshes)
        out["lods"][lod or "-"] = {"meshes": len(meshes), "tris": int(len(tris)), "size": np.round(hi - lo, 3).tolist(),
                                   "min": np.round(lo, 3).tolist(), "max": np.round(hi, 3).tolist(), "zero_area": zero,
                                   "nonmanifold_edges": nonman, "boundary_edges": boundary, "inside_out_meshes": inside_out, "mixed_winding_meshes": mixed, "no_material": nomat,
                                   "primvars": sorted(readers[lod]), **{k: v for k, v in bad_total.items() if v}}
        tag = f"lod {lod}" if lod else "model"
        if any(bad_total.values()):
            out["fail"].append(f"{tag}: {bad_total}")
        if not len(tris):
            out["fail"].append(f"{tag}: no triangles")
        elif zero > 0.01 * len(tris):
            out["warn"].append(f"{tag}: {zero} zero-area faces ({100 * zero / len(tris):.1f}%)")
        if inside_out:
            out["warn"].append(f"{tag}: {inside_out} closed mesh(es) inside out (normals point in)")
        if mixed:
            out["warn"].append(f"{tag}: {mixed} closed mesh(es) with faces wound both ways (some normals point in)")
        if nonman or boundary:
            out["info"].append(f"{tag}: {nonman} non-manifold, {boundary} boundary edges (welded)")
    if vset:
        vset.SetVariantSelection(default)
    ref = out["lods"].get(default or "-") or next(iter(out["lods"].values()))
    rs = np.array(ref["size"])
    name = out["asset"]
    for lod, s in out["lods"].items():
        d = np.abs(np.array(s["size"]) - rs) / np.maximum(rs, 0.05)
        if (d > 0.2).any():
            out["warn"].append(f"lod {lod} box {s['size']} vs {default} {ref['size']}")
    order = [l for l in ("low", "medium", "high") if l in out["lods"]]
    tri = [out["lods"][l]["tris"] for l in order]
    if tri != sorted(tri):
        out["warn"].append("tris not rising: " + ", ".join(f"{l} {t}" for l, t in zip(order, tri)))
    allr = set().union(*readers.values()) if readers else set()
    for lod, r in readers.items():
        if allr - r:
            out["warn"].append(f"lod {lod} reads no {sorted(allr - r)}")
    if not name.startswith("kit_"):
        lo, hi = np.array(ref["min"]), np.array(ref["max"])
        if not name.startswith(MOUNTED) and (lo[2] > 0.05 or lo[2] < -0.10):
            out["warn"].append(f"base at z={lo[2]:.2f}, not on the ground")
        c = (lo[:2] + hi[:2]) / 2
        if not name.startswith(MOUNTED) and (np.abs(c) > np.maximum(0.1 * rs[:2], 0.05)).any():
            out["warn"].append(f"footprint centre at {np.round(c, 2).tolist()}, not the origin")
        kr = kind_range(name)
        if kr:
            length, height = max(rs[0], rs[1]), rs[2]
            if not (kr[0][0] <= length <= kr[0][1]) or not (kr[1][0] <= height <= kr[1][1]):
                out["warn"].append(f"size L{length:.2f} H{height:.2f} outside {name.split('_')[0]} range L{kr[0]} H{kr[1]}")
        if name.startswith(FRONT_X) and rs[1] > rs[0] * 1.05:
            out["warn"].append(f"longer in y ({rs[1]:.2f}) than x ({rs[0]:.2f}): front not along +X?")
    col = root.GetChild("collider")
    if not col:
        (out["info"] if name.startswith("kit_") else out["fail"]).append("no collider" + (" (kit piece: visual only)" if name.startswith("kit_") else ""))
    elif not col.IsA(UsdGeom.Mesh):  # a primitive (Cube, Cylinder): MuJoCo takes it as is if it has size
        box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.guide]).ComputeWorldBound(col).ComputeAlignedRange()
        cs = np.array(box.GetSize())
        out["collider"] = {"type": col.GetTypeName(), "size": np.round(cs, 3).tolist()}
        if (cs <= 1e-4).any():
            out["fail"].append(f"collider {col.GetTypeName()} has no size: {cs.tolist()}")
        elif (np.abs(cs - rs) / np.maximum(rs, 0.1) > 0.15).any():
            out["warn"].append(f"collider box {np.round(cs, 2).tolist()} vs visual {ref['size']}")
    else:
        cache = UsdGeom.XformCache()
        cp, ct, bad = mesh_tris(UsdGeom.Mesh(col), cache.GetLocalToWorldTransform(col))
        why = "bad data" if any(bad.values()) else mujoco_mesh_ok(cp, ct)
        if why:
            out["fail"].append(f"collider: {why}")
        else:
            cs = cp.max(0) - cp.min(0)
            d = np.abs(cs - rs) / np.maximum(rs, 0.1)
            out["collider"] = {"points": len(cp), "tris": len(ct), "size": np.round(cs, 3).tolist()}
            if (d > 0.15).any():
                out["warn"].append(f"collider box {np.round(cs, 2).tolist()} vs visual {ref['size']}")
    return out


def check_object(path):
    from dimos.packages.sim2.modules.view_sensor.world_model import _build
    out = {"object": path.stem, "fail": [], "warn": [], "info": []}
    try:
        built = _build(path, [], False)
        out.update(geoms=int(built.model.ngeom), meshes=int(built.model.nmesh), visuals=len(built.visuals))
        if built.model.ngeom == 0:
            out["info"].append("nothing collides (fine for panels: manholes, windows, doors)")
    except Exception as e:
        out["fail"].append(str(e).splitlines()[0][:300])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["library", "objects"])
    ap.add_argument("dir", type=Path)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("-o", "--out", type=Path)
    a = ap.parse_args()
    if a.mode == "library":
        items = sorted(p / "model.usda" for p in a.dir.iterdir() if (p / "model.usda").exists())
        if a.only:
            items = [p for p in items if p.parent.name in a.only]
        check, key = check_asset, "asset"
    else:
        items = sorted(a.dir.glob("*.usda"))
        if a.only:
            items = [p for p in items if p.stem in a.only]
        check, key = check_object, "object"
    results, nfail, nwarn = [], 0, 0
    for p in items:
        try:
            r = check(p)
        except Exception as e:
            r = {key: p.parent.name if key == "asset" else p.stem, "fail": [f"crashed: {e}"], "warn": [], "info": []}
        results.append(r)
        nfail += bool(r["fail"])
        nwarn += bool(r["warn"])
        if r["fail"] or r["warn"]:
            print(f"{r[key]}: " + "; ".join([f"FAIL {x}" for x in r["fail"]] + [f"WARN {x}" for x in r["warn"]]), flush=True)
    print(f"{len(results)} checked: {nfail} fail, {nwarn} warn, {len(results) - nfail - nwarn} clean")
    if a.out:
        a.out.write_text(json.dumps(results, indent=1))
    sys.exit(1 if nfail else 0)


if __name__ == "__main__":
    main()
