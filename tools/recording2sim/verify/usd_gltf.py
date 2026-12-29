"""The sim's USD scene as a small glTF for a web page: every library model's lod variant set to a page level (medium,
else low), each model exported once and placed by many nodes (30 cars of one model = one mesh, its geometry shared
even where the per-car paint differs), big static meshes (the ground) decimated, color textures shrunk and shared,
and the binary split into .wasm chunks (artifacts serve neither .glb nor .bin; the loader only fetches the bytes).

    from usd_gltf import export_scene
    counts = export_scene(scene_usda, out_dir, to_three, lod=("medium", "low"), texture_side=512)

to_three maps an (N, 3) array of stage points to three.js coordinates (a rotation and a shift). Writes
out_dir/scene.gltf and out_dir/scene_<k>.wasm.
"""

import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade


def _renderable(prim) -> bool:
    if "collision" in str(prim.GetPath()).split("/"):
        return False
    img = UsdGeom.Imageable(prim)
    if img.ComputePurpose() not in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render):
        return False
    if img.ComputeVisibility() == UsdGeom.Tokens.invisible:
        return False
    opacity = UsdGeom.PrimvarsAPI(prim).GetPrimvar("displayOpacity")
    if opacity and opacity.HasValue() and len(opacity.Get() or []) and max(opacity.Get()) == 0:
        return False
    return True


def _primvar_corners(pv, n_points, fvi, n_corners):
    """A primvar as one value per face corner (vertex / faceVarying / uniform-free), or None."""
    if not pv or not pv.HasValue():
        return None
    vals = np.asarray(pv.ComputeFlattened(), np.float64)
    interp = pv.GetInterpolation()
    if interp in (UsdGeom.Tokens.vertex, UsdGeom.Tokens.varying) and len(vals) == n_points:
        return vals[fvi]
    if interp == UsdGeom.Tokens.faceVarying and len(vals) == n_corners:
        return vals
    return None


def _mesh_triangles(prim):
    """(positions, normals or None, uvs or None, triangle corner index array, face of each triangle) of a Mesh,
    one row per face corner before dedupe."""
    mesh = UsdGeom.Mesh(prim)
    points = np.asarray(mesh.GetPointsAttr().Get() or [], np.float64)
    fvc = np.asarray(mesh.GetFaceVertexCountsAttr().Get() or [], np.int64)
    fvi = np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [], np.int64)
    if len(points) == 0 or len(fvc) == 0:
        return None
    pvapi = UsdGeom.PrimvarsAPI(prim)
    normals = _primvar_corners(pvapi.GetPrimvar("normals"), len(points), fvi, len(fvi))
    if normals is None:
        raw = mesh.GetNormalsAttr().Get()
        if raw is not None and len(raw):
            raw = np.asarray(raw, np.float64)
            interp = mesh.GetNormalsInterpolation()
            normals = raw[fvi] if (interp in ("vertex", "varying") and len(raw) == len(points)) else (raw if len(raw) == len(fvi) else None)
    uv_pv = pvapi.GetPrimvar("st")
    if not uv_pv or not uv_pv.HasValue():
        uv_pv = next((p for p in pvapi.GetPrimvars() if p.GetTypeName() in (Sdf.ValueTypeNames.TexCoord2fArray, Sdf.ValueTypeNames.Float2Array)), None)
    uvs = _primvar_corners(uv_pv, len(points), fvi, len(fvi))
    # fan triangulation, as corner indices into the face-corner arrays
    starts = np.r_[0, np.cumsum(fvc)[:-1]]
    tri_faces = np.repeat(np.arange(len(fvc)), np.maximum(fvc - 2, 0))
    k = np.arange(len(tri_faces)) - np.repeat(np.r_[0, np.cumsum(np.maximum(fvc - 2, 0))[:-1]], np.maximum(fvc - 2, 0))
    s = starts[tri_faces]
    tris = np.stack([s, s + k + 1, s + k + 2], 1)
    if mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded:
        tris = tris[:, [0, 2, 1]]
    return points[fvi], normals, uvs, tris, tri_faces


def _dedupe(pos, nrm, uv, tris):
    """Corner arrays -> indexed vertices (corners equal in position, normal and uv share one vertex)."""
    cols = [np.round(pos, 4)]
    if nrm is not None:
        cols.append(np.round(nrm, 3))
    if uv is not None:
        cols.append(np.round(uv, 4))
    key = np.ascontiguousarray(np.concatenate(cols, 1))
    _, first, inverse = np.unique(key.view(np.dtype((np.void, key.dtype.itemsize * key.shape[1]))).ravel(), return_index=True, return_inverse=True)
    return pos[first], (nrm[first] if nrm is not None else None), (uv[first] if uv is not None else None), inverse[tris]


def _decimate(pos, uv, tris, target):
    """Quadric decimation of a big static mesh (the 0.25 m terrain); uvs refit as an affine map of position, which
    is how the ground's are made (st along the street in texture repeats), normals recomputed; None when they are not."""
    import open3d as o3d

    uv_map = None
    if uv is not None:
        A = np.c_[pos, np.ones(len(pos))]
        uv_map, *_ = np.linalg.lstsq(A, uv, rcond=None)
        if np.abs(A @ uv_map - uv).max() > 1e-3:
            return None  # uvs not a plane map of position: keep the mesh as it is
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(pos), o3d.utility.Vector3iVector(tris))
    m = m.simplify_quadric_decimation(int(target))
    m.compute_vertex_normals()
    new_pos, new_tris, new_nrm = np.asarray(m.vertices), np.asarray(m.triangles), np.asarray(m.vertex_normals)
    new_uv = None
    if uv is not None:
        new_uv = np.c_[new_pos, np.ones(len(new_pos))] @ uv_map
    return new_pos, new_nrm, new_uv, new_tris


class _Writer:
    """glTF JSON plus binary bufferViews packed into chunks of at most chunk_bytes each."""

    def __init__(self, chunk_bytes):
        self.chunk_bytes = chunk_bytes
        self.chunks = [bytearray()]
        self.gltf = {"asset": {"version": "2.0", "generator": "recording2sim usd_gltf.py"}, "scenes": [{"nodes": []}], "scene": 0,
                     "nodes": [], "meshes": [], "materials": [], "accessors": [], "bufferViews": [], "buffers": [],
                     "images": [], "textures": [], "samplers": [{"wrapS": 10497, "wrapT": 10497, "minFilter": 9987, "magFilter": 9729}]}

    def view(self, data: bytes, target=None) -> int:
        if len(self.chunks[-1]) and len(self.chunks[-1]) + len(data) > self.chunk_bytes:
            self.chunks.append(bytearray())
        chunk = self.chunks[-1]
        chunk.extend(b"\0" * (-len(chunk) % 4))
        bv = {"buffer": len(self.chunks) - 1, "byteOffset": len(chunk), "byteLength": len(data)}
        if target:
            bv["target"] = target
        chunk.extend(data)
        self.gltf["bufferViews"].append(bv)
        return len(self.gltf["bufferViews"]) - 1

    def accessor(self, arr, kind, target, minmax=False) -> int:
        comp = {np.float32: 5126, np.uint32: 5125, np.uint16: 5123}[arr.dtype.type]
        acc = {"bufferView": self.view(arr.tobytes(), target), "componentType": comp, "count": int(arr.shape[0]), "type": kind}
        if minmax:
            acc["min"], acc["max"] = arr.min(0).tolist(), arr.max(0).tolist()
        self.gltf["accessors"].append(acc)
        return len(self.gltf["accessors"]) - 1

    def finish(self, out_dir: Path, stem="scene"):
        for k, chunk in enumerate(self.chunks):
            name = f"{stem}_{k}.wasm"
            (out_dir / name).write_bytes(bytes(chunk))
            self.gltf["buffers"].append({"uri": name, "byteLength": len(chunk)})
        g = {k: v for k, v in self.gltf.items() if v != []}
        (out_dir / f"{stem}.gltf").write_text(json.dumps(g, separators=(",", ":")))


def export_scene(scene_usda: Path, out_dir: Path, to_three, lod=("medium", "low"), texture_side=512,
                 decimate_over=60000, decimate_keep=0.08, chunk_mb=14.0) -> dict:
    stage = Usd.Stage.Open(str(scene_usda))
    # the page's detail level: every lod variant set to the first of `lod` it has (session layer, the file is untouched)
    stage.SetEditTarget(stage.GetSessionLayer())
    for prim in stage.Traverse():
        vs = prim.GetVariantSets()
        if "lod" in vs.GetNames():
            names = vs.GetVariantSet("lod").GetVariantNames()
            pick = next((level for level in lod if level in names), None)
            if pick:
                vs.GetVariantSet("lod").SetVariantSelection(pick)

    w = _Writer(int(chunk_mb * 1024 * 1024))
    xcache = UsdGeom.XformCache()
    images, materials, mesh_cache = {}, {}, {}
    counts = {"instances": 0, "models": 0, "static_meshes": 0, "triangles_stored": 0, "triangles_drawn": 0, "textures": 0}

    def image_index(path: str, keep_alpha: bool) -> int:
        key = (path, keep_alpha)
        if key not in images:
            img = Image.open(path)
            img = img.convert("RGBA" if keep_alpha else "RGB")
            s = min(1.0, texture_side / max(img.size))
            if s < 1:
                img = img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, "PNG" if keep_alpha else "JPEG", quality=82, optimize=True)
            w.gltf["images"].append({"bufferView": w.view(buf.getvalue()), "mimeType": "image/png" if keep_alpha else "image/jpeg"})
            w.gltf["textures"].append({"source": len(w.gltf["images"]) - 1, "sampler": 0})
            images[key] = len(w.gltf["textures"]) - 1
            counts["textures"] += 1
        return images[key]

    def source_of(inp):
        """(shader prim, output name) an input connects to, or (None, None)."""
        if not inp or not inp.HasConnectedSource():
            return None, None
        src, out_name, _ = inp.GetConnectedSource()
        return UsdShade.Shader(src.GetPrim()), out_name

    def material_index(mat_prim, primvar_prim, display_color):
        """glTF material of a USD material as seen from primvar_prim (where primvar-driven colors are read)."""
        surface = None
        if mat_prim is not None:
            shader = UsdShade.Material(mat_prim).ComputeSurfaceSource()[0]
            if shader and shader.GetIdAttr().Get() == "UsdPreviewSurface":
                surface = shader
        color, tex, alpha, cutoff, rough, metal = list(display_color), None, 1.0, None, 0.85, 0.0
        if surface is not None:
            d = surface.GetInput("diffuseColor")
            src, out_name = source_of(d)
            if src is not None:
                sid = src.GetIdAttr().Get()
                if sid == "UsdUVTexture":
                    f = src.GetInput("file").Get()
                    if f is not None and f.resolvedPath and Path(f.resolvedPath).exists():
                        op = surface.GetInput("opacity")
                        osrc, oname = source_of(op)
                        keep_alpha = osrc is not None and osrc.GetPath() == src.GetPath() and oname == "a"
                        tex = image_index(f.resolvedPath, keep_alpha)
                        scale = src.GetInput("scale").Get()
                        color = list(scale)[:3] if scale is not None else [1.0, 1.0, 1.0]
                        if keep_alpha:
                            th = surface.GetInput("opacityThreshold")
                            cutoff = float(th.Get()) if th and th.Get() else 0.5
                    else:
                        fb = src.GetInput("fallback")
                        color = list(fb.Get())[:3] if fb and fb.Get() is not None else [0.6, 0.6, 0.6]
                elif sid and sid.startswith("UsdPrimvarReader"):
                    varname = src.GetInput("varname").Get()
                    pv = UsdGeom.PrimvarsAPI(primvar_prim).FindPrimvarWithInheritance(varname) if primvar_prim else None
                    value = pv.Get() if pv else None
                    if value is None:
                        fb = src.GetInput("fallback")
                        value = fb.Get() if fb else None
                    if value is None and d.GetAttr().HasAuthoredValue():
                        value = d.GetAttr().Get()
                    color = list(value)[:3] if value is not None else [0.6, 0.6, 0.6]
            elif d and d.Get() is not None:
                color = list(d.Get())
            for name, default in (("roughness", 0.85), ("metallic", 0.0)):
                i = surface.GetInput(name)
                v = i.Get() if i and not i.HasConnectedSource() else None
                if name == "roughness":
                    rough = float(v) if v is not None else default
                else:
                    metal = float(v) if v is not None else default
            o = surface.GetInput("opacity")
            if o and not o.HasConnectedSource() and o.Get() is not None:
                alpha = float(o.Get())
        key = (tuple(round(c, 4) for c in color), tex, round(alpha, 3), cutoff, round(rough, 3), round(metal, 3))
        if key not in materials:
            pbr = {"baseColorFactor": [*[float(c) for c in color], alpha], "roughnessFactor": rough, "metallicFactor": metal}
            if tex is not None:
                pbr["baseColorTexture"] = {"index": tex}
            m = {"pbrMetallicRoughness": pbr, "doubleSided": True}
            if cutoff is not None:
                m["alphaMode"], m["alphaCutoff"] = "MASK", cutoff
            elif alpha < 0.999:
                m["alphaMode"] = "BLEND"
            w.gltf["materials"].append(m)
            materials[key] = len(w.gltf["materials"]) - 1
        return materials[key]

    def bound_parts(prim):
        """[(material prim or None, face indices or None)] for a mesh: its GeomSubsets' bindings, else its own."""
        api = UsdShade.MaterialBindingAPI(prim)
        parts = []
        for subset in api.GetMaterialBindSubsets():
            m = UsdShade.MaterialBindingAPI(subset.GetPrim()).ComputeBoundMaterial()[0]
            parts.append((m.GetPrim() if m else None, np.asarray(subset.GetIndicesAttr().Get() or [], np.int64)))
        m = api.ComputeBoundMaterial()[0]
        if not parts:
            return [(m.GetPrim() if m else None, None)]
        covered = np.unique(np.concatenate([p[1] for p in parts])) if parts else np.zeros(0, np.int64)
        n_faces = len(UsdGeom.Mesh(prim).GetFaceVertexCountsAttr().Get() or [])
        rest = np.setdiff1d(np.arange(n_faces), covered)
        if len(rest):
            parts.append((m.GetPrim() if m else None, rest))
        return parts

    def display_color(prim):
        pv = UsdGeom.PrimvarsAPI(prim).GetPrimvar("displayColor")
        v = pv.Get() if pv and pv.HasValue() else None
        return list(v[0]) if v is not None and len(v) else [0.6, 0.6, 0.6]

    def collect(root, root_xform_inv):
        """Every renderable mesh under root (into nested instances too) as
        [(material prim, display color, primvar prim, positions in root space, normals, uvs, triangles)]."""
        out = []
        it = iter(Usd.PrimRange(root))
        for prim in it:
            if prim.IsInstance() and prim != root:
                proto = prim.GetPrototype()
                to_root = Gf.Matrix4d(xcache.GetLocalToWorldTransform(prim)) * root_xform_inv
                for part in collect(proto, Gf.Matrix4d(1.0)):
                    pos = _apply(part[3], to_root)
                    nrm = _apply_dir(part[4], to_root) if part[4] is not None else None
                    out.append((part[0], part[1], prim if part[2] is None else part[2], pos, nrm, part[5], part[6]))
                it.PruneChildren()
                continue
            if not prim.IsA(UsdGeom.Mesh) or not _renderable(prim):
                continue
            got = _mesh_triangles(prim)
            if got is None:
                continue
            pos, nrm, uv, tris, tri_faces = got
            to_root = Gf.Matrix4d(xcache.GetLocalToWorldTransform(prim)) * root_xform_inv
            pos = _apply(pos, to_root)
            nrm = _apply_dir(nrm, to_root) if nrm is not None else None
            dc = display_color(prim)
            # primvar-driven colors (body_color) come from the instance; None here means "read them at the instance"
            pv_prim = None if prim.IsInPrototype() else prim
            for mat, faces in bound_parts(prim):
                sel = tris if faces is None else tris[np.isin(tri_faces, faces)]
                if len(sel):
                    out.append((mat, dc, pv_prim, pos, nrm, uv, sel))
        return out

    # the page frame: three = R.T @ odom + shift (to_three is a rotation and a shift)
    R = to_three(np.eye(3)) - to_three(np.zeros((1, 3)))  # rows: the image of each odom axis
    shift = to_three(np.zeros((1, 3)))[0]
    A = np.eye(4)
    A[:3, :3] = R.T
    A[:3, 3] = shift
    R_inv = np.eye(4)
    R_inv[:3, :3] = R  # undoes the rotation a model's own geometry got (R is orthonormal)

    def merged_primitives(parts, decimate=False, model_space=False):
        """model_space: the geometry only rotated into three's axes (its node's matrix places it), else placed."""
        """Parts grouped by material -> [(material prim, display color, primvar prim, accessor dict, tri count)]."""
        groups = {}
        for mat, dc, pv_prim, pos, nrm, uv, tris in parts:
            key = (str(mat.GetPath()) if mat else None, tuple(dc), str(pv_prim.GetPath()) if pv_prim else None)
            groups.setdefault(key, (mat, dc, pv_prim, []))[3].append((pos, nrm, uv, tris))
        prims = []
        for mat, dc, pv_prim, items in groups.values():
            has_n = all(i[1] is not None for i in items)
            has_uv = all(i[2] is not None for i in items)
            P = np.concatenate([i[0][i[3]].reshape(-1, 3) for i in items])
            N = np.concatenate([i[1][i[3]].reshape(-1, 3) for i in items]) if has_n else None
            T = np.concatenate([i[2][i[3]].reshape(-1, 2) for i in items]) if has_uv else None
            tris = np.arange(len(P)).reshape(-1, 3)
            P, N, T, tris = _dedupe(P, N, T, tris)
            if decimate and len(tris) > decimate_over:
                P, N, T, tris = _decimate(P, T, tris, max(decimate_over, len(tris) * decimate_keep)) or (P, N, T, tris)
            P3 = (P @ R if model_space else to_three(P)).astype(np.float32)
            attrs = {"POSITION": w.accessor(P3, "VEC3", 34962, minmax=True)}
            if N is not None:
                N3 = N @ R
                N3 /= np.maximum(np.linalg.norm(N3, axis=1, keepdims=True), 1e-9)
                attrs["NORMAL"] = w.accessor(N3.astype(np.float32), "VEC3", 34962)
            if T is not None:
                attrs["TEXCOORD_0"] = w.accessor(np.c_[T[:, 0], 1.0 - T[:, 1]].astype(np.float32), "VEC2", 34962)
            idx = tris.reshape(-1).astype(np.uint16 if len(P) < 65536 else np.uint32)
            prims.append((mat, dc, pv_prim, {"attributes": attrs, "indices": w.accessor(idx, "SCALAR", 34963)}, len(tris)))
            counts["triangles_stored"] += len(tris)
        return prims

    def add_node(mesh_prims, primvar_prim, matrix=None, name=None):
        mats = tuple(material_index(m, pv or primvar_prim, dc) for m, dc, pv, _, _ in mesh_prims)
        key = (id(mesh_prims), mats)
        if key not in mesh_cache:
            w.gltf["meshes"].append({"primitives": [{**acc, "material": mi} for (_, _, _, acc, _), mi in zip(mesh_prims, mats)]})
            mesh_cache[key] = len(w.gltf["meshes"]) - 1
        node = {"mesh": mesh_cache[key]}
        if name:
            node["name"] = name
        if matrix is not None:
            node["matrix"] = [float(v) for v in matrix]
        w.gltf["nodes"].append(node)
        w.gltf["scenes"][0]["nodes"].append(len(w.gltf["nodes"]) - 1)
        counts["triangles_drawn"] += sum(t for *_, t in mesh_prims)

    # the scene root walk: instances become nodes of their model's shared mesh; other meshes are baked in place
    protos = {}
    static_parts = []
    it = iter(Usd.PrimRange(stage.GetPseudoRoot()))
    for prim in it:
        if prim.IsInstance():
            proto = prim.GetPrototype()
            key = str(proto.GetPath())
            if key not in protos:
                protos[key] = merged_primitives(collect(proto, Gf.Matrix4d(1.0)), model_space=True)
                counts["models"] += 1
            if protos[key]:
                W = np.array(xcache.GetLocalToWorldTransform(prim)).T  # column-vector form
                add_node(protos[key], prim, (A @ W @ R_inv).T.reshape(-1), name=str(prim.GetPath()).split("/")[-3])
                counts["instances"] += 1
            it.PruneChildren()
            continue
        if prim.IsA(UsdGeom.Mesh) and _renderable(prim):
            static_parts.append(prim)
    # static meshes: one node each (world positions baked), the big ones decimated
    for prim in static_parts:
        parts = []
        got = _mesh_triangles(prim)
        if got is None:
            continue
        pos, nrm, uv, tris, tri_faces = got
        X = Gf.Matrix4d(xcache.GetLocalToWorldTransform(prim))
        pos, nrm = _apply(pos, X), (_apply_dir(nrm, X) if nrm is not None else None)
        for mat, faces in bound_parts(prim):
            sel = tris if faces is None else tris[np.isin(tri_faces, faces)]
            if len(sel):
                parts.append((mat, display_color(prim), prim, pos, nrm, uv, sel))
        mp = merged_primitives(parts, decimate=True)
        if mp:
            add_node(mp, prim, name=str(prim.GetPath()).strip("/").replace("/", "_"))
            counts["static_meshes"] += 1
    w.finish(out_dir)
    counts["materials"] = len(w.gltf["materials"])
    counts["meshes"] = len(w.gltf["meshes"])
    counts["buffers"] = len(w.chunks)
    return counts


def _apply(pts, m: Gf.Matrix4d):
    M = np.array(m)
    return pts @ M[:3, :3] + M[3, :3]


def _apply_dir(v, m: Gf.Matrix4d):
    M = np.array(m)[:3, :3]
    return v @ np.linalg.inv(M).T
