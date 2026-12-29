"""Re-split a model's top part (a hydrant's bonnet: meta.json "parts" material, e.g. "cap") from its body along one
clean horizontal plane at the part's base, cutting the triangles that cross it, so the part's edge is a straight line
on the model instead of a sawtooth of whole faces. The plane: the area-weighted median height of the faces that mostly
face down (the flange's underside) within the part's current height span. Rewrites model.glb and reruns
library_usd.py; then `scene_ws.py WS model-sync ASSET`.

usage: python split_cap.py ASSET [PART]      (PART: the part material, default "cap"; a python with pxr and trimesh)
"""

import subprocess
import sys

import numpy as np
import trimesh

from library import ASSETS

SCRIPTS = __import__("pathlib").Path(__file__).resolve().parent


def base_height(meshes: list, part: str) -> float:
    """The part's base plane (glTF +Y up): area-weighted median height of mostly-down-facing faces in its span."""
    ys = [m.bounds[:, 1] for m in meshes if m.visual.material.name == part]
    lo, hi = min(y[0] for y in ys), max(y[1] for y in ys)
    c = np.vstack([m.triangles_center for m in meshes])
    n = np.vstack([m.face_normals for m in meshes])
    a = np.concatenate([m.area_faces for m in meshes])
    down = (n[:, 1] < 0) & (-n[:, 1] > np.abs(n[:, [0, 2]]).max(1)) & (c[:, 1] >= lo) & (c[:, 1] <= hi)
    order = np.argsort(c[down, 1])
    cum = np.cumsum(a[down][order])
    return float(c[down, 1][order][np.searchsorted(cum, cum[-1] / 2)])


def split(asset: str, part: str = "cap") -> float:
    glb = ASSETS / asset / "model.glb"
    scene = trimesh.load(glb)
    meshes = []
    for node in scene.graph.nodes_geometry:
        T, g = scene.graph[node]
        m = scene.geometry[g].copy()
        m.apply_transform(T)
        meshes.append(m)
    h = base_height(meshes, part)
    body = next(m.visual.material for m in meshes if m.visual.material.name != part)
    cap = next(m.visual.material for m in meshes if m.visual.material.name == part)
    out = trimesh.Scene()
    for i, m in enumerate(meshes):
        # below the plane each mesh keeps its own body material (a part mesh's lower bit takes the body's)
        own = body if m.visual.material.name == part else m.visual.material
        for normal, mat in (((0, 1, 0), cap), ((0, -1, 0), own)):
            piece = trimesh.intersections.slice_mesh_plane(m, normal, (0, h, 0))
            if piece is None or not len(piece.faces):
                continue
            piece.visual = trimesh.visual.TextureVisuals(material=mat)
            out.add_geometry(piece, node_name=f"{mat.name}_{i}", geom_name=f"{mat.name}_{i}")
    out.export(glb)
    subprocess.run([sys.executable, str(SCRIPTS / "library_usd.py"), str(ASSETS / asset)], check=True)
    return h


if __name__ == "__main__":
    print(f"{sys.argv[1]}: split at y = {split(*sys.argv[1:3]):.4f} m")
