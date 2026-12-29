"""Bake bounded cosine-weighted mesh self-occlusion; geometry/materials unchanged."""

import argparse, json
from pathlib import Path
import numpy as np
import trimesh
from trimesh.ray.ray_pyembree import RayMeshIntersector
from pxr import Usd, UsdGeom, UsdShade, Gf, Vt

p = argparse.ArgumentParser()
p.add_argument("usd")
p.add_argument("out")
p.add_argument("--rays", type=int, default=48)
p.add_argument("--distance", type=float, default=0.65)
p.add_argument("--strength", type=float, default=0.7)
a = p.parse_args()
if a.rays < 1 or a.distance <= 0 or not 0 <= a.strength <= 1:
    p.error("positive rays/distance and strength in [0,1] required")
s = Usd.Stage.Open(a.usd)
xc = UsdGeom.XformCache()
parts = []
verts = []
faces = []
offset = 0
for prim in s.Traverse():
    if not prim.IsA(UsdGeom.Mesh):
        continue
    mesh = UsdGeom.Mesh(prim)
    if (
        UsdGeom.Imageable(prim).ComputePurpose() in ("guide", "proxy")
        or UsdGeom.Imageable(prim).ComputeVisibility() == "invisible"
    ):
        continue
    mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    if mat and any(x in mat.GetPrim().GetName().lower() for x in ("glass", "light")):
        continue
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
    counts = mesh.GetFaceVertexCountsAttr().Get()
    ids = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    tri = []
    k = 0
    for count in counts:
        face = ids[k : k + count]
        k += count
        for j in range(1, count - 1):
            tri.append([face[0], face[j], face[j + 1]])
    world = np.array(
        [xc.GetLocalToWorldTransform(prim).Transform(Gf.Vec3d(*v)) for v in points]
    ) * UsdGeom.GetStageMetersPerUnit(s)
    tri = np.array(tri)
    if mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded:
        tri = tri[:, ::-1]
    tm = trimesh.Trimesh(world, tri, process=False)
    normals = tm.vertex_normals.copy()
    parts.append((str(prim.GetPath()), world, normals))
    verts.append(world)
    faces.append(tri + offset)
    offset += len(world)
scene = trimesh.Trimesh(np.concatenate(verts), np.concatenate(faces), process=False)
ray = RayMeshIntersector(scene)
result = {}
stats = []
for path, pos, n in parts:
    n /= np.maximum(np.linalg.norm(n, axis=1)[:, None], 1e-12)
    axis = np.tile([0.0, 0.0, 1.0], (len(n), 1))
    axis[np.abs(n[:, 2]) > 0.9] = [0, 1, 0]
    u = np.cross(axis, n)
    u /= np.maximum(np.linalg.norm(u, axis=1)[:, None], 1e-12)
    v = np.cross(n, u)
    occ = np.zeros(len(pos))
    for i in range(a.rays):
        radius = np.sqrt((i + 0.5) / a.rays)
        phi = i * 2.399963229728653
        direction = (
            u * (radius * np.cos(phi))
            + v * (radius * np.sin(phi))
            + n * np.sqrt(1 - radius * radius)
        )
        origin = pos + n * 0.003
        hit, ri, _ = ray.intersects_location(origin, direction, multiple_hits=False)
        if len(ri):
            distance = np.linalg.norm(hit - origin[ri], axis=1)
            occ[ri] += np.clip(1 - distance / a.distance, 0, 1)
    ao = (1 - a.strength * occ / a.rays).astype(np.float32)
    result[path] = ao
    stats.append(
        {"mesh": path, "vertices": len(pos), "min": float(ao.min()), "mean": float(ao.mean())}
    )
    print(path, len(pos), float(ao.mean()), flush=True)
np.savez_compressed(a.out, **result)
Path(a.out + ".json").write_text(
    json.dumps(
        {
            "source": a.usd,
            "rays": a.rays,
            "distance": a.distance,
            "strength": a.strength,
            "meshes": stats,
        },
        indent=2,
    )
)
