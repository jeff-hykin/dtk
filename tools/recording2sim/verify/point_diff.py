"""How well one model sits on its own lidar points: distance from each map point near the model to the model's surface,
and how much of the model's surface has no point behind it.

    PY point_diff.py SIM_BUILD live/objects/obj0018.usda [--lod high] [--near 0.5] [--json out.json]

Reads the composed USD (a placed object, or any model.usda already in map coordinates), every visual mesh (guide
purpose skipped), and the map points (SIM_BUILD/map_points.npz) inside its box grown by --near. Reports:
  offset_m      median signed distance, + = points outside the surface (model too small or set back), - = inside
  abs_p50/p90   median / 90th percentile of the unsigned distance
  unmodelled    share of the points farther than --gap (0.10 m) from the model: parts the model misses (points are
                those within --near of the surface and 5 cm above its base; a wall or neighbour within --near counts too)
  unsupported   share of the model's surface (0.05 m samples) with no point within 0.15 m. Only trust this on sides the
                camera walked past: a back or top the lidar never saw is unsupported too.
Idea from ai-wide-area-modeling's bl_point_diff.py (Kotohibi, MIT): trust "points beyond the model" more than "model
beyond the points", since the second can just be a side the sensor never saw.
"""
import argparse, json
from pathlib import Path

import numpy as np


def model_triangles(usd, lod=None):
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(str(usd))
    root = stage.GetDefaultPrim()
    if lod:
        stage.SetEditTarget(stage.GetSessionLayer())
        for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            vs = p.GetVariantSets()
            if vs.HasVariantSet("lod"):
                vs.GetVariantSet("lod").SetVariantSelection(lod)
    cache = UsdGeom.XformCache()
    V, F, off = [], [], 0
    for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if not p.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(p).ComputePurpose() == UsdGeom.Tokens.guide:
            continue
        if "/collision" in str(p.GetPath()):
            continue
        m = UsdGeom.Mesh(p)
        pts = np.asarray(m.GetPointsAttr().Get() or [], np.float64)
        counts = np.asarray(m.GetFaceVertexCountsAttr().Get() or [], np.int64)
        idx = np.asarray(m.GetFaceVertexIndicesAttr().Get() or [], np.int64)
        if not len(pts) or not len(counts):
            continue
        M = np.asarray(cache.GetLocalToWorldTransform(p), np.float64)
        pts = pts @ M[:3, :3] + M[3, :3]
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        for n in np.unique(counts):
            s = starts[counts == n]
            for j in range(1, n - 1):
                F.append(np.stack([idx[s], idx[s + j], idx[s + j + 1]], 1) + off)
        V.append(pts)
        off += len(pts)
    return np.concatenate(V), np.concatenate(F)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sim_build", type=Path)
    ap.add_argument("usd", type=Path)
    ap.add_argument("--lod")
    ap.add_argument("--near", type=float, default=0.5)
    ap.add_argument("--gap", type=float, default=0.10)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    import open3d as o3d
    V, F = model_triangles(a.usd, a.lod)
    lo, hi = V[np.unique(F)].min(0) - a.near, V[np.unique(F)].max(0) + a.near
    pts = np.load(a.sim_build / "map_points.npz")["xyz"]
    pts = pts[((pts >= lo) & (pts <= hi)).all(1)].astype(np.float32)
    mesh = o3d.t.geometry.TriangleMesh()
    mesh.vertex.positions = o3d.core.Tensor(V.astype(np.float32))
    mesh.triangle.indices = o3d.core.Tensor(F.astype(np.int32))
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(mesh)
    out = {"usd": str(a.usd), "lod": a.lod, "points": int(len(pts)), "tris": int(len(F))}
    if len(pts):
        cp = scene.compute_closest_points(o3d.core.Tensor(pts))
        near = cp["points"].numpy()
        normal = cp["primitive_normals"].numpy()
        d = np.linalg.norm(pts - near, axis=1)
        signed = np.sign(((pts - near) * normal).sum(1)) * d
        # only points within --near of the surface and above the model's base (the ground under it is not its own)
        own = (d < a.near) & (pts[:, 2] > lo[2] + a.near + 0.05)
        pts, d, signed = pts[own], d[own], signed[own]
        out["points"] = int(len(pts))
        out.update(offset_m=round(float(np.median(signed)), 3), abs_p50=round(float(np.median(d)), 3),
                   abs_p90=round(float(np.percentile(d, 90)), 3), unmodelled=round(float((d > a.gap).mean()), 3))
    # surface samples, ~0.05 m apart
    tri = V[F]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    n = int(min(max(area.sum() / 0.0025, 100), 300000))
    rng = np.random.default_rng(0)
    pick = rng.choice(len(F), n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)[:, None]
    samples = (1 - s) * tri[pick, 0] + s * (1 - r2[:, None]) * tri[pick, 1] + s * r2[:, None] * tri[pick, 2]
    if len(pts):
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts.astype(np.float64)))
        dist = np.asarray(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(samples)).compute_point_cloud_distance(pc))
        out["unsupported"] = round(float((dist > 0.15).mean()), 3)
    print(json.dumps(out))
    if a.json:
        a.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
