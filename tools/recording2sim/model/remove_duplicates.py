"""Duplicates stacked on top of each other, found and removed: meshes inside a library model, or whole objects.

meshes: faces of a model (the asset cache's ~/.cache/recording2sim/assets/<asset>/model*.usda) stacked on another
mesh's faces: every spot of the face (its center and three points toward its corners) within --tol of another mesh's
face in its plane, facing the same way or painted differently (the same panel twice: the renderer, drawing both sides
of every face, shows shards of both; a face and its flipped back in one paint is a two-sided panel and stays). Of two
stacked faces the one in the higher paint stays, by one order of the model's paints (so no panel ends up a patchwork):
paints whose stacked faces mostly face out of the model (a shell's outer side) first, then named paints over a
generic `material_N`, then the paint covering more of the model; the other is deleted (--fix), and a mesh left with
no faces with it. A lower face only partly on a higher one (deleting it would leave a hole) is sunk --sink m (2 mm)
into the model instead, under the paint it overlaps. Inner shells (a body modeled twice): a paint lying under
another paint within --near (2 cm, nearly parallel) at least 3 times as often as the other way round is the inner
one (glass, lights, chrome and mirrors never: a lens under its bezel is a part, not a copy); its faces with the outer
paint over every spot go too. Each file is copied to ~/.cache/recording2sim/backups/<asset>/<time>/ before it changes (copy it back to undo). Then `scene_ws.py WS model-sync
ASSET` puts it into a scene.

things: two objects under <root>/things are duplicates when their collision hulls' boxes agree (centers within
--object-tol m, sizes within 10%, headings within 10 deg). The lower id is kept, the other removed through
`scene_ws.py WS remove` (--fix --ws WS).

usage: remove_duplicates.py meshes ASSET... | --scene SCENE.usda [--class car]  [--tol 0.003] [--fix] [--json out.json]
       remove_duplicates.py things SCENE.usda [--class car] [--object-tol 0.3] [--fix --ws WS] [--json out.json]
exit 1 when duplicates are found and not fixed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from unclip_objects import box_of_points, class_of  # noqa: E402

ASSETS = Path(os.environ.get("RECORDING2SIM_ASSETS", Path.home() / ".cache" / "recording2sim" / "assets"))
SEE_THROUGH = re.compile(r"glass|window|lens|light|lamp|chrome|mirror|clear|transparent", re.I)
SPOTS = ((1 / 3, 1 / 3, 1 / 3), (2 / 3, 1 / 6, 1 / 6), (1 / 6, 2 / 3, 1 / 6), (1 / 6, 1 / 6, 2 / 3))


def mesh_faces(prim, xc) -> tuple[np.ndarray, np.ndarray]:
    """A mesh's points in the model's frame and its faces fanned into triangles (rows of point indices)."""
    from pxr import UsdGeom

    mesh = UsdGeom.Mesh(prim)
    p = np.asarray(mesh.GetPointsAttr().Get() or [], float).reshape(-1, 3)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get() or [], int)
    idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [], int)
    if not len(p) or not len(counts):
        return p, np.zeros((0, 3), int)
    M = np.asarray(xc.GetLocalToWorldTransform(prim), float)
    p = p @ M[:3, :3] + M[3, :3]
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    tris = [np.stack([idx[starts[counts >= 3]], idx[starts[counts >= 3] + j], idx[starts[counts >= 3] + j + 1]], axis=1)[counts[counts >= 3] > j + 1] for j in range(1, max(counts.max() - 1, 2))]
    t = np.concatenate(tris) if tris else np.zeros((0, 3), int)
    if mesh.GetOrientationAttr().Get() == "leftHanded":
        t = t[:, ::-1]
    return p, t


def stacked_faces(meshes: list[tuple[str, np.ndarray, np.ndarray]], mats: list[str], tol: float, rank) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Per mesh, the faces lying on another mesh's faces: every spot of the face (its center and three points toward its
    corners) within tol of another mesh's face in its plane, facing the same way or painted differently (a face and its
    flipped back in one paint is a two-sided panel). rank(stacked faces) gives one order of the meshes for the whole
model; of two stacked faces the lower mesh's goes, so every panel resolves the same way (no patchwork). Returns, per
mesh, the faces wholly on a higher one (to delete) and those partly on one (to sink: deleting them would leave a hole)."""
    import trimesh

    offsets = np.cumsum([0] + [len(p) for _, p, _ in meshes])
    V = np.vstack([p for _, p, _ in meshes])
    F = np.vstack([t + o for (_, _, t), o in zip(meshes, offsets[:-1])])
    owner = np.concatenate([np.full(len(t), k) for k, (_, _, t) in enumerate(meshes)])
    local = np.concatenate([np.arange(len(t)) for _, _, t in meshes])
    tm = trimesh.Trimesh(V, F, process=False)
    N, A = tm.face_normals, tm.area_faces
    paint = np.array([mats[k] for k in owner])
    tri = V[F]
    live = A > 1e-10
    partner = np.full(len(F), -1)
    covered = live.copy()
    touched = np.zeros(len(F), bool)
    h = 4 * tol
    for s, w in enumerate(SPOTS):
        spot = np.einsum("j,njk->nk", np.asarray(w), tri)
        rays = np.flatnonzero(covered)
        loc, ray, hit = tm.ray.intersects_location(spot[rays] + N[rays] * h, -N[rays], multiple_hits=True)
        f = rays[ray]
        dot = np.einsum("nk,nk->n", N[f], N[hit])
        good = (np.abs(np.linalg.norm(loc - spot[f], axis=1)) <= tol) & (owner[hit] != owner[f]) & (np.abs(dot) > 0.95) & ((dot > 0) | (paint[hit] != paint[f]))
        ok = np.zeros(len(F), bool)
        ok[f[good]] = True
        touched |= ok
        partner[f[good]] = np.where(partner[f[good]] < 0, hit[good], partner[f[good]])
        covered &= ok
    stacked = np.flatnonzero(touched & (partner >= 0))
    order = rank(stacked)
    gone, sunk = {}, {}
    for f in stacked:
        a, b = int(owner[f]), int(owner[partner[f]])
        if order(a) < order(b):
            (gone if covered[f] else sunk).setdefault(a, []).append(int(local[f]))
    return {k: np.unique(v) for k, v in gone.items()}, {k: np.unique(v) for k, v in sunk.items()}


def shell_faces(meshes: list[tuple[str, np.ndarray, np.ndarray]], mats: list[str], near: float, center: np.ndarray) -> dict[int, np.ndarray]:
    """Per mesh, the faces of an inner shell (a paint mostly under another within near) that the outer paint covers."""
    import trimesh

    offsets = np.cumsum([0] + [len(p) for _, p, _ in meshes])
    V = np.vstack([p for _, p, _ in meshes])
    F = np.vstack([t + o for (_, _, t), o in zip(meshes, offsets[:-1])])
    owner = np.concatenate([np.full(len(t), k) for k, (_, _, t) in enumerate(meshes)])
    local = np.concatenate([np.arange(len(t)) for _, _, t in meshes])
    tm = trimesh.Trimesh(V, F, process=False)
    N, A = tm.face_normals.copy(), tm.area_faces
    tri = V[F]
    N *= np.where(np.einsum("nk,nk->n", N, tri.mean(axis=1) - center) < 0, -1.0, 1.0)[:, None]
    paint = np.array([mats[k] for k in owner])
    covered = A > 1e-10
    above = np.full(len(F), -1)
    votes: Counter[tuple[str, str]] = Counter()
    for s, w in enumerate(SPOTS):
        spot = np.einsum("j,njk->nk", np.asarray(w), tri)
        rays = np.flatnonzero(covered)
        loc, ray, hit = tm.ray.intersects_location(spot[rays] + N[rays] * near, -N[rays], multiple_hits=True)
        f = rays[ray]
        lift = np.einsum("nk,nk->n", loc - spot[f], N[f])
        good = (np.abs(lift) <= near) & (owner[hit] != owner[f]) & (paint[hit] != paint[f]) & (np.abs(np.einsum("nk,nk->n", N[f], N[hit])) > 0.9)
        if s == 0:
            for a, b, l in zip(paint[f[good]], paint[hit[good]], lift[good]):
                votes[(a, b)] += 1 if l > 0 else -1
        best = {}
        for ff, hh, l in zip(f[good], hit[good], lift[good]):
            if l > 0 and (ff not in best or l < best[ff][1]):
                best[ff] = (hh, l)
        ok = np.zeros(len(F), bool)
        for ff, (hh, _) in best.items():
            ok[ff] = True
            if s == 0:
                above[ff] = hh
        covered &= ok
    inner = {(a, b) for (a, b), v in votes.items() if v >= 50 and v >= 3 * max(votes.get((b, a), 0), 0) and not (SEE_THROUGH.search(a) or SEE_THROUGH.search(b))}
    gone = {}
    for f in np.flatnonzero(covered & (above >= 0)):
        if (paint[f], paint[above[f]]) in inner:
            gone.setdefault(int(owner[f]), []).append(int(local[f]))
    return {k: np.unique(v) for k, v in gone.items()}


def face_frames(meshes) -> tuple[np.ndarray, np.ndarray]:
    """Every face's unit normal and center, in stacked_faces' numbering (meshes in order)."""
    n, c = [], []
    for _, p, t in meshes:
        tri = p[t]
        f = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n.append(f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-12))
        c.append(tri.mean(axis=1))
    return np.vstack(n), np.vstack(c)


def sink_faces(prim, faces: np.ndarray, depth: float, center: np.ndarray, xc) -> None:
    """Those faces' corners moved depth into the model (each face's normal turned to point away from center, its corners
    moved against it), under the paint they partly overlap; a face's winding says nothing here (often inward)."""
    from pxr import UsdGeom, Vt

    mesh = UsdGeom.Mesh(prim)
    p = np.asarray(mesh.GetPointsAttr().Get(), float)
    idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), int).reshape(-1, 3)[faces]
    n = np.cross(p[idx[:, 1]] - p[idx[:, 0]], p[idx[:, 2]] - p[idx[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    M = np.asarray(xc.GetLocalToWorldTransform(prim), float)
    out = (p[idx].mean(axis=1) @ M[:3, :3] + M[3, :3]) - center
    n *= np.where(np.einsum("nk,nk->n", n @ M[:3, :3], out) < 0, -1.0, 1.0)[:, None]
    move = np.zeros_like(p)
    np.add.at(move, idx.ravel(), np.repeat(n, 3, axis=0))
    k = np.unique(idx)
    move[k] /= np.maximum(np.linalg.norm(move[k], axis=1, keepdims=True), 1e-12)
    p[k] -= move[k] * depth
    mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(p.astype(np.float32)))


def drop_faces(prim, faces: np.ndarray) -> bool:
    """The mesh without those faces (all triangles, as these models are); False when none are left."""
    from pxr import UsdGeom

    mesh = UsdGeom.Mesh(prim)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), int)
    idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), int)
    keep = np.ones(len(counts), bool)
    keep[faces] = False
    if not keep.any():
        return False
    per = np.repeat(keep, counts)
    mesh.GetFaceVertexCountsAttr().Set(counts[keep].tolist())
    mesh.GetFaceVertexIndicesAttr().Set(idx[per].tolist())
    for pv in UsdGeom.PrimvarsAPI(prim).GetPrimvars():
        interp = pv.GetInterpolation()
        if interp in ("uniform", "faceVarying"):
            mask = keep if interp == "uniform" else per
            if pv.IsIndexed():
                pv.SetIndices(np.asarray(pv.GetIndices(), int)[mask].tolist())
            else:
                pv.Set(type(pv.Get())(np.asarray(pv.Get())[mask].tolist()))
    if mesh.GetNormalsInterpolation() in ("uniform", "faceVarying"):
        mask = keep if mesh.GetNormalsInterpolation() == "uniform" else per
        mesh.GetNormalsAttr().Set(type(mesh.GetNormalsAttr().Get())(np.asarray(mesh.GetNormalsAttr().Get())[mask].tolist()))
    return True


def model_files(asset: str) -> list[Path]:
    d = ASSETS / asset
    return sorted(f for f in d.glob("model*.usda") if f.name != "model.usda") or [d / "model.usda"]


def assets_of(scene: Path, cls: str | None) -> list[str]:
    from pxr import Usd

    stage = Usd.Stage.Open(str(scene))
    root = stage.GetDefaultPrim()
    found = set()
    for thing in root.GetChild("things").GetChildren():
        if cls and (class_of(thing) or thing.GetName().split("_obj")[0]) != cls:
            continue
        visuals = thing.GetChild("visuals")
        for q in visuals.GetChildren() if visuals else []:
            for spec in q.GetPrimStack():
                for ref in list(spec.referenceList.prependedItems) + list(spec.referenceList.explicitItems):
                    if "/library/" in ref.assetPath:
                        found.add(ref.assetPath.split("/library/")[1].split("/")[0])
    return sorted(found)


def cmd_meshes(args) -> int:
    from pxr import Usd, UsdGeom, UsdShade

    assets = list(args.assets)
    if args.scene:
        assets += assets_of(args.scene, args.cls)
    report, left = [], 0
    for asset in sorted(set(assets)):
        for f in model_files(asset):
            if not f.exists():
                continue
            stage = Usd.Stage.Open(str(f))
            xc = UsdGeom.XformCache(Usd.TimeCode.Default())
            meshes, mats, prims = [], [], []
            for q in stage.Traverse():
                if q.IsA(UsdGeom.Mesh) and "collider" not in q.GetName() and "/collision" not in str(q.GetPath()):
                    p, t = mesh_faces(q, xc)
                    if len(t):
                        meshes.append((str(q.GetPath()), p, t))
                        prims.append(q)
                        m = UsdShade.MaterialBindingAPI(q).ComputeBoundMaterial()[0]
                        mats.append(str(m.GetPath()) if m else "")
            if not meshes:
                continue
            owner = np.concatenate([np.full(len(t), k) for k, (_, _, t) in enumerate(meshes)])
            cover: Counter[str] = Counter()
            for (_, p, t), m in zip(meshes, mats):
                cover[m] += float(np.linalg.norm(np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]), axis=1).sum() / 2)
            allp = np.vstack([p for _, p, _ in meshes])
            center = (allp.min(axis=0) + allp.max(axis=0)) / 2

            tm_n, tm_c = face_frames(meshes)

            def rank(stacked):
                out: Counter[str] = Counter()
                for f in stacked:
                    out[mats[owner[f]]] += 1 if float(tm_n[f] @ (tm_c[f] - center)) > 0 else -1
                key = {m: (out[m] > 0, not re.fullmatch(r"material(_\d+)?", m.split("/")[-1]), cover[m]) for m in set(mats)}
                return lambda k: (key[mats[k]], -k)

            gone, sunk = stacked_faces(meshes, mats, args.tol, rank)
            if args.near > 0:
                for k, v in shell_faces(meshes, mats, args.near, center).items():
                    gone[k] = np.union1d(gone.get(k, np.zeros(0, int)), v)
                    if k in sunk:
                        sunk[k] = np.setdiff1d(sunk[k], v)
            faces = sum(len(v) for v in gone.values())
            sinking = sum(len(v) for v in sunk.values())
            emptied = [k for k, v in gone.items() if len(v) == len(meshes[k][2])]
            for k, v in sorted(gone.items()):
                report.append({"asset": asset, "file": f.name, "mesh": meshes[k][0], "material": mats[k].split("/")[-1], "faces_removed": len(v), "of": len(meshes[k][2])})
            print(f"{asset}/{f.name}: {len(meshes)} meshes, {len(owner)} faces; {faces} stacked faces to remove from {len(gone)} meshes ({len(emptied)} emptied), {sinking} partly stacked to sink")
            if args.fix and (faces or sinking):
                keep = ASSETS.parent / "backups" / asset / time.strftime("%Y%m%d-%H%M%S")
                keep.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, keep / f.name)
                for k, v in sunk.items():
                    sink_faces(prims[k], v, args.sink, center, xc)
                for k, v in gone.items():
                    if not drop_faces(prims[k], v):
                        stage.RemovePrim(meshes[k][0])
                stage.GetRootLayer().Save()
                print(f"  removed (original in {keep}); now `scene_ws.py WS model-sync {asset}`")
            elif faces or sinking:
                left += faces + sinking
    if args.json:
        args.json.write_text(json.dumps(report, indent=1))
    return 1 if left else 0


def cmd_things(args) -> int:
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(args.scene))
    root = stage.GetDefaultPrim()
    xc = UsdGeom.XformCache(Usd.TimeCode.Default())
    names, boxes = [], []
    for thing in root.GetChild("things").GetChildren():
        if args.cls and (class_of(thing) or thing.GetName().split("_obj")[0]) != args.cls:
            continue
        pts = [mesh_faces(q, xc)[0] for q in Usd.PrimRange(thing, Usd.TraverseInstanceProxies()) if q.IsA(UsdGeom.Mesh) and "/collision/" in str(q.GetPath())]
        pts = [p for p in pts if len(p)]
        if pts:
            names.append(thing.GetName())
            boxes.append(box_of_points(np.vstack(pts)))
    pairs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            (ci, ai, hi), (cj, aj, hj) = boxes[i], boxes[j]
            if np.linalg.norm(ci - cj) > args.object_tol:
                continue
            si, sj = np.sort(hi[:2]), np.sort(hj[:2])
            if np.any(np.abs(si - sj) > 0.1 * np.maximum(si, sj)) or abs(hi[2] - hj[2]) > 0.1 * max(hi[2], hj[2]):
                continue
            turn = np.degrees(np.arccos(min(1.0, abs(float(ai[0] @ aj[0])))))
            if min(turn, 90 - turn) > 10 and abs(si[1] - si[0]) > 0.1 * si[1]:
                continue
            keep, drop = sorted([names[i], names[j]])
            pairs.append({"keep": keep, "remove": drop, "apart_m": round(float(np.linalg.norm(ci - cj)), 3)})
    print(f"{len(names)} objects, {len(pairs)} stacked pairs")
    for p in pairs:
        print(f"  {p['remove']} on {p['keep']} ({p['apart_m']} m apart)")
    if args.json:
        args.json.write_text(json.dumps(pairs, indent=1))
    if args.fix and pairs:
        if not args.ws:
            sys.exit("--fix needs --ws WS (objects are removed through scene_ws.py)")
        ws_py = Path(__file__).resolve().parent / "scene_ws.py"
        for p in {p["remove"] for p in pairs}:
            oid = "obj" + p.split("_obj")[-1]
            subprocess.run([sys.executable, str(ws_py), str(args.ws), "remove", oid], check=True)
        return 0
    return 1 if pairs else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("meshes", help="meshes stacked inside library models")
    m.add_argument("assets", nargs="*", help="asset names in the asset cache")
    m.add_argument("--scene", type=Path, default=None, help="also every asset the scene's objects use")
    m.add_argument("--class", dest="cls", default=None, help="with --scene: only objects of this class")
    m.add_argument("--tol", type=float, default=0.003, help="m two faces may be apart and still be one surface")
    m.add_argument("--near", type=float, default=0.02, help="m an inner shell may lie under the outer paint and go (0: exact stacks only)")
    m.add_argument("--sink", type=float, default=0.002, help="m a partly stacked face of the lower paint moves into the model (deleting it would leave a hole)")
    m.add_argument("--fix", action="store_true", help="delete the stacked faces, in the asset cache")
    m.add_argument("--json", type=Path, default=None)
    t = sub.add_parser("things", help="whole objects placed on top of each other")
    t.add_argument("scene", type=Path)
    t.add_argument("--class", dest="cls", default=None)
    t.add_argument("--object-tol", type=float, default=0.3, help="m between two objects' centers")
    t.add_argument("--fix", action="store_true", help="remove the higher id of each pair (scene_ws.py remove)")
    t.add_argument("--ws", type=Path, default=None)
    t.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()
    sys.exit(cmd_meshes(args) if args.cmd == "meshes" else cmd_things(args))


if __name__ == "__main__":
    main()
