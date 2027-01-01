"""A library model's coarser level dressed in the model's own materials: <asset>/lod_<level>.usda, the generic model
meta.json "lod" names for that level (car_lod_medium_sedan, car_lod_low, ...) fitted to this model as library_usd.py
fits it, each of its faces given the material of the high model's surface a camera sees there, so a model keeps its
colors (paint, glass, tyres, trim, lamps) when a renderer switches its level. library_usd.py writes one per coarse
level; model.usda's medium/low variants reference it. The generic models themselves stay as they are.

- What a face shows: rays from outside the face (a little off it, along its outward normal) back onto it; the first
  high surface each one hits is what shows there (one that meets a surface from behind started inside the high: it
  starts again from outside the whole model). A see-through surface (glass: opacity below 1, not a cut-out) shows
  what is behind it too: the ray goes on to the first opaque surface and the face gets one opaque material of the two
  blended by the glass's opacity. A ray that hits nothing takes the nearest high surface. Ten rays a triangle, the
  face takes its rays' majority.
- One mesh per (generic mesh, material): usdcam reads no GeomSubsets.
- The materials are copies of the high's, UV textures made constants (a coarse face has no UVs that fit the high's
  texture): each textured input the texture's mean over the texels the high's faces cover (its opaque ones) times its scale plus its bias; a normal
  map dropped; an opacity from a texture (leaves, decals: a cut-out) made 1, the coarse shape being its solid outline. Where a primvar reader drives a
  texture's scale (the body paint's body_color, a tree's leaf_color), the texture becomes a 4x4 image of its mean
  (lod_textures/) so the reader still scales it, and the meshes get st.
  Primvar readers (body_color, <part>_color, head_light, tail_light) stay, so a placed copy's colors and lamps reach
  every level.
- write_decimated (meta.json "lod_decimate", for a model no generic level resembles): the level is the high itself, all
  meshes wearing one material welded and cut to `ratio` of their triangles by quadric edge collapse (open3d), open edges
  held 1/ratio times harder so parts do not crack apart; a part that would keep under 4 triangles stays whole. On a
  non-manifold high (shells sharing edges) open3d stops short and keeps the shape: the printed count shows it.
"""

import hashlib
import os
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

RAYS_OFF = 0.05  # rays start this share of the model's box diagonal off the face (plus 2 cm)
MEAN_IMAGE = 4  # px: the image a reader-scaled texture becomes
SAMPLES_SIDE = 4  # rays a triangle: 4 * 5 / 2 = 10


def _surface(material: UsdShade.Material):
    return next((UsdShade.Shader(c) for c in material.GetPrim().GetChildren() if UsdShade.Shader(c).GetIdAttr().Get() == "UsdPreviewSurface"), None)


def _source(inp):
    """The shader and output name an input is connected to, else (None, None)."""
    if not inp or not inp.HasConnectedSource():
        return None, None
    src = inp.GetConnectedSources()[0][0]
    return UsdShade.Shader(src.source.GetPrim()), src.sourceName


def _decode(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _encode(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def _stats(texels: np.ndarray, has_alpha: bool) -> tuple:
    """(stored mean, linear-light mean, mean alpha, is-cut-out) of texels, over the opaque ones."""
    alpha = texels[:, 3] if has_alpha else np.ones(len(texels), np.float32)
    opaque = alpha > 0.5
    rgb = texels[opaque, :3] if opaque.any() else texels[:, :3]
    return rgb.mean(0), _decode(rgb).mean(0), float(alpha.mean()), bool(((alpha < 0.1) | (alpha > 0.9)).mean() > 0.9)


USED = {}  # texture file (real path) -> its stats over the texels the high model's faces cover (used_texels)


def _image_stats(path: str, cache={}) -> tuple:
    """_stats of an image: over the texels the high uses (USED) where measured, else all of it."""
    if os.path.realpath(path) in USED:
        return USED[os.path.realpath(path)]
    if path not in cache:
        try:
            img = Image.open(path)
            has_alpha = "A" in img.mode or "transparency" in img.info
            a = np.asarray(img.convert("RGBA"), np.float32) / 255
            cache[path] = _stats(a.reshape(-1, 4), has_alpha)
        except Exception:
            cache[path] = (np.full(3, 0.5), np.full(3, 0.2), 1.0, False)
    return cache[path]


def _value4(shader, name, default):
    inp = shader.GetInput(name) if shader else None
    v = inp.Get() if inp else None
    return np.array(list(v) if v is not None else default, float)


def _reader_fallback(shader) -> np.ndarray | None:
    if shader and (shader.GetIdAttr().Get() or "").startswith("UsdPrimvarReader"):
        f = shader.GetInput("fallback").Get() if shader.GetInput("fallback") else None
        return np.array(list(f) if f is not None else [0.5, 0.5, 0.5], float)[:3]
    return None


def _channel(values: np.ndarray, output: str):
    rgba = list(values[:3]) + [values[3] if len(values) > 3 else 1.0]
    return {"r": rgba[0], "g": rgba[1], "b": rgba[2], "a": rgba[3]}.get(output, np.array(rgba[:3]))


def _texture_value(tex, output: str, color: bool):
    """A texture output as a constant (mean x scale + bias, readers at their fallback; color: usdcam decodes it as sRGB), whether a reader drives it, and (rgb to store, alpha, cut-out)."""
    f = tex.GetInput("file").Get() if tex.GetInput("file") else None
    path = (f.resolvedPath or f.path) if f is not None else ""
    stored, linear, alpha, cutout = _image_stats(path) if path else (np.full(3, 0.5), np.full(3, 0.2), 1.0, False)
    space = tex.GetInput("sourceColorSpace").Get() if tex.GetInput("sourceColorSpace") else None
    srgb = space != "raw" if color else space == "sRGB"
    rgb = linear if srgb else stored
    mean = np.r_[rgb, alpha]
    driven = False
    scale_bias = []
    for name, default in (("scale", [1, 1, 1, 1]), ("bias", [0, 0, 0, 0])):
        src, _ = _source(tex.GetInput(name))
        fb = _reader_fallback(src)
        if fb is not None:
            driven = True
            scale_bias.append(np.r_[fb, default[3]])
        else:
            v = _value4(tex, name, default)
            scale_bias.append(np.r_[v, default[3]][:4] if len(v) == 3 else v)
    value = mean * scale_bias[0] + scale_bias[1]
    return _channel(value, output), driven, (_encode(linear) if srgb else stored, alpha, cutout)


def flat_diffuse(material: UsdShade.Material) -> np.ndarray:
    """The material's diffuse color as one constant (a reader's fallback, a texture's mean x scale)."""
    surf = _surface(material)
    inp = surf.GetInput("diffuseColor") if surf else None
    if not inp:
        return np.full(3, 0.18)
    src, out = _source(inp)
    if src is None:
        v = inp.Get()
        return np.array(list(v) if v is not None else [0.18] * 3, float)
    fb = _reader_fallback(src)
    if fb is not None:
        return fb
    if src.GetIdAttr().Get() == "UsdUVTexture":
        return np.asarray(_texture_value(src, out or "rgb", True)[0], float)[:3]
    return np.full(3, 0.18)


def see_through(material: UsdShade.Material | None) -> float | None:
    """The opacity of a material one sees through (glass), else None (opaque, or a cut-out)."""
    surf = _surface(material) if material else None
    inp = surf.GetInput("opacity") if surf else None
    if not inp:
        return None
    thr = surf.GetInput("opacityThreshold")
    if thr and (thr.Get() or 0) > 0:
        return None
    src, out = _source(inp)
    if src is None:
        v = inp.Get()
        return float(v) if v is not None and v < 0.99 else None
    # an opacity from a texture is a cut-out (leaves, decals): the coarse shape is its solid outline
    return None


def _triangles(counts, indices):
    """Fan triangles (point indices), the face of each, and their corners (faceVarying indices)."""
    corner, owner, start = [], [], 0
    for fi, n in enumerate(counts):
        for k in range(1, n - 1):
            corner.append((start, start + k, start + k + 1))
            owner.append(fi)
        start += n
    corner = np.asarray(corner, np.int64).reshape(-1, 3)
    return np.asarray(indices, np.int64)[corner], np.asarray(owner, np.int64), corner


def meshes_of(stage: Usd.Stage, fit: np.ndarray | None = None) -> list:
    """Every drawn mesh in the root frame (then fit): prim, points, topology, triangles and each face's bound material."""
    cache = UsdGeom.XformCache()
    out = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        im = UsdGeom.Imageable(prim)
        if im.ComputeVisibility() == UsdGeom.Tokens.invisible or im.ComputePurpose() not in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render):
            continue
        mesh = UsdGeom.Mesh(prim)
        pts = np.asarray(mesh.GetPointsAttr().Get() or [], float)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get() or [], np.int64)
        idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [], np.int64)
        if not len(pts) or not len(counts):
            continue
        M = np.asarray(cache.GetLocalToWorldTransform(prim), float)
        if fit is not None:
            M = M @ fit
        world = pts @ M[:3, :3] + M[3, :3]
        tri, owner, corner = _triangles(counts, idx)
        left = mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded
        if np.linalg.det(M[:3, :3]) < 0:
            left = not left
        if left:
            tri, corner = tri[:, ::-1], corner[:, ::-1]
        mats = [UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]] * len(counts)
        subsets = [s for s in UsdGeom.Subset.GetAllGeomSubsets(im) if s.GetFamilyNameAttr().Get() in (None, "materialBind")]
        for s in subsets:
            m = UsdShade.MaterialBindingAPI(s.GetPrim()).ComputeBoundMaterial()[0]
            if m:
                for fi in s.GetIndicesAttr().Get() or []:
                    if fi < len(mats):
                        mats[fi] = m
        out.append({"prim": prim, "M": M, "points": world, "counts": counts, "indices": idx, "tri": tri, "corner": corner, "owner": owner, "materials": mats})
    return out


def _samples(points: np.ndarray, tri: np.ndarray):
    """Ten evenly spread points on each triangle (none on an edge), their triangle, and each triangle's normal and area."""
    a, b, c = points[tri[:, 0]], points[tri[:, 1]], points[tri[:, 2]]
    n = np.cross(b - a, c - a)
    area = np.linalg.norm(n, axis=1) / 2
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    k = SAMPLES_SIDE
    weights = [((i + 1 / 3) / k, (j + 1 / 3) / k, (k - 1 - i - j + 1 / 3) / k) for i in range(k) for j in range(k - i)]
    pts = [wa * a + wb * b + wc * c for wa, wb, wc in weights]
    return np.concatenate(pts), np.tile(np.arange(len(tri)), len(weights)), n, area


def _st_of(prim: Usd.Prim, varname: str, n_points: int, n_corners: int):
    """A mesh's st per corner (faceVarying) or per point, and which; None when it has none."""
    pv = UsdGeom.PrimvarsAPI(prim).GetPrimvar(varname)
    if not pv or not pv.HasValue():
        return None
    st = np.asarray(pv.ComputeFlattened(), float)
    interp = pv.GetInterpolation()
    if interp == UsdGeom.Tokens.faceVarying and len(st) == n_corners:
        return st, "corner"
    if interp in (UsdGeom.Tokens.vertex, UsdGeom.Tokens.varying) and len(st) == n_points:
        return st, "point"
    return None


def used_texels(high: list, per_mesh: int = 20000) -> None:
    """Fill USED: each high texture averaged over the texels its faces cover (an atlas's unused parts left out)."""
    rng = np.random.default_rng(0)
    samples = {}
    for h in high:
        for fi_mat in {str(m.GetPath()): m for m in h["materials"] if m}.values():
            surf = _surface(fi_mat)
            if surf is None:
                continue
            for inp in surf.GetInputs():
                tex, _ = _source(inp)
                if tex is None or tex.GetIdAttr().Get() != "UsdUVTexture" or not tex.GetInput("file"):
                    continue
                f = tex.GetInput("file").Get()
                path = os.path.realpath((f.resolvedPath or f.path) if f is not None else "")
                if not os.path.isfile(path):
                    continue
                reader, _ = _source(tex.GetInput("st"))
                while reader is not None and not (reader.GetIdAttr().Get() or "").startswith("UsdPrimvarReader"):
                    reader, _ = _source(reader.GetInput("in"))
                varname = reader.GetInput("varname").Get() if reader is not None and reader.GetInput("varname") else "st"
                st = _st_of(h["prim"], varname, len(h["points"]), len(h["indices"]))
                if st is None:
                    continue
                values, by = st
                faces = np.array([m is not None and str(m.GetPath()) == str(fi_mat.GetPath()) for m in h["materials"]])
                tris = np.flatnonzero(faces[h["owner"]])
                if not len(tris):
                    continue
                P = h["points"][h["tri"][tris]]
                area = np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1) / 2
                if area.sum() <= 0:
                    continue
                pick = rng.choice(len(tris), size=per_mesh, p=area / area.sum())
                w = rng.dirichlet([1, 1, 1], size=per_mesh)
                ids = (h["corner"] if by == "corner" else h["tri"])[tris[pick]]
                uv = np.einsum("ij,ijk->ik", w, values[ids])
                samples.setdefault(path, []).append(uv)
    for path, uvs in samples.items():
        uv = np.vstack(uvs)
        try:
            img = Image.open(path)
            has_alpha = "A" in img.mode or "transparency" in img.info
            a = np.asarray(img.convert("RGBA"), np.float32) / 255
        except Exception:
            continue
        H, W = a.shape[:2]
        x = (np.mod(uv[:, 0], 1) * W).astype(int).clip(0, W - 1)
        y = ((1 - np.mod(uv[:, 1], 1)) * H).astype(int).clip(0, H - 1)
        USED[path] = _stats(a[y, x], has_alpha)


def transfer(high_stage: Usd.Stage, coarse: list) -> tuple[list, dict]:
    """Per coarse mesh, each face's ("mat", high material) or ("glass", glass, behind) by rays onto the high; and the high's materials."""
    import open3d as o3d

    high = meshes_of(high_stage)
    used_texels(high)
    verts, tris, tri_mat = [], [], []
    materials = {}
    off = 0
    for h in high:
        verts.append(h["points"])
        tris.append(h["tri"] + off)
        off += len(h["points"])
        for fi in h["owner"]:
            m = h["materials"][fi]
            key = str(m.GetPath()) if m else ""
            if m:
                materials[key] = m
            tri_mat.append(key)
    V, T = np.vstack(verts), np.vstack(tris)
    tri_mat = np.array(tri_mat, dtype=object)
    glass = {k: see_through(m) for k, m in materials.items()}
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(V.astype(np.float32)), o3d.core.Tensor(T.astype(np.uint32)))
    diag = float(np.linalg.norm(V.max(0) - V.min(0)))
    lift = RAYS_OFF * diag + 0.02
    result = []
    for cm in coarse:
        pts, tri = cm["points"], cm["tri"]
        # outward: a closed mesh wound inward (negative volume) has its normals turned
        a, b, c = pts[tri[:, 0]], pts[tri[:, 1]], pts[tri[:, 2]]
        sign = -1.0 if np.einsum("ij,ij->i", a, np.cross(b, c)).sum() < 0 else 1.0
        sp, st, n, area = _samples(pts, tri)
        n = n * sign
        dirs = -n[st]
        origin = sp + n[st] * lift
        # a ray that meets a surface from behind started inside the high: start it again from outside the whole model
        first = scene.cast_rays(o3d.core.Tensor(np.c_[origin, dirs].astype(np.float32)))
        inside = np.isfinite(first["t_hit"].numpy()) & (np.einsum("ij,ij->i", first["primitive_normals"].numpy(), dirs) > 0)
        origin[inside] = sp[inside] + n[st][inside] * diag
        keys = np.full(len(sp), None, dtype=object)
        todo = np.arange(len(sp))
        o, d = origin.copy(), dirs.copy()
        first_glass = np.full(len(sp), None, dtype=object)
        for _ in range(4):
            if not len(todo):
                break
            rays = o3d.core.Tensor(np.c_[o[todo], d[todo]].astype(np.float32))
            hit = scene.cast_rays(rays)
            t = hit["t_hit"].numpy()
            prim_id = hit["primitive_ids"].numpy()
            ok = np.isfinite(t)
            nxt = []
            for j, i in enumerate(todo):
                if not ok[j]:
                    if first_glass[i] is not None:
                        keys[i] = ("glass", first_glass[i], "")
                    continue
                m = tri_mat[prim_id[j]]
                if glass.get(m) is not None and first_glass[i] is None:
                    first_glass[i] = m
                    o[i] = o[i] + d[i] * (t[j] + 1e-4)
                    nxt.append(i)
                elif glass.get(m) is not None:
                    o[i] = o[i] + d[i] * (t[j] + 1e-4)
                    nxt.append(i)
                else:
                    keys[i] = ("glass", first_glass[i], m) if first_glass[i] is not None else ("mat", m)
            todo = np.array(nxt, np.int64)
        for i in todo:
            keys[i] = ("glass", first_glass[i], "")
        # rays that hit nothing: the nearest high surface
        miss = np.flatnonzero(keys == None)  # noqa: E711
        if len(miss):
            near = scene.compute_closest_points(o3d.core.Tensor(sp[miss].astype(np.float32)))["primitive_ids"].numpy()
            for i, p in zip(miss, near):
                m = tri_mat[p]
                keys[i] = ("glass", m, "") if glass.get(m) is not None else ("mat", m)
        # each face: its rays' majority, weighted by their triangle's area
        votes = {}
        for i, k in enumerate(keys):
            f = cm["owner"][st[i]]
            votes.setdefault(f, {})
            votes[f][k] = votes[f].get(k, 0.0) + area[st[i]]
        face_keys = np.empty(len(cm["counts"]), dtype=object)
        for f in range(len(cm["counts"])):
            v = votes.get(f)
            face_keys[f] = max(v, key=v.get) if v else ("mat", "")
        result.append(face_keys)
    return result, materials


def _mean_image(folder: Path, rgb: np.ndarray) -> str:
    """A 4x4 image of one color in folder/lod_textures/, its path relative to folder."""
    data = (np.clip(np.asarray(rgb, float), 0, 1) * 255).round().astype(np.uint8)
    name = f"mean_{hashlib.sha1(data.tobytes()).hexdigest()[:12]}.png"
    out = folder / "lod_textures" / name
    if not out.exists():
        out.parent.mkdir(exist_ok=True)
        # RGBA, as the converter writes textures (usdcam draws an RGB one dark)
        Image.fromarray(np.tile(np.r_[data, 255].astype(np.uint8), (MEAN_IMAGE, MEAN_IMAGE, 1)), "RGBA").save(out)
    return f"./lod_textures/{name}"


def _flatten_material(stage: Usd.Stage, material: UsdShade.Material, folder: Path) -> str | None:
    """Textures made constants (see the module doc); returns the st primvar name when a reader-scaled texture stays."""
    surf = _surface(material)
    if surf is None:
        return None
    st_name = None
    for inp in list(surf.GetInputs()):
        src, out = _source(inp)
        if src is None or src.GetIdAttr().Get() != "UsdUVTexture":
            continue
        name = inp.GetBaseName()
        value, driven, (rgb, alpha, cutout) = _texture_value(src, out or "rgb", name in ("diffuseColor", "emissiveColor"))
        if name == "normal":
            inp.DisconnectSource()
            inp.GetAttr().Clear()
            continue
        if name == "opacity":
            inp.DisconnectSource()
            inp.Set(1.0)
            continue
        if driven:
            # the reader still scales it: the texture becomes its mean color, read at any st
            src.GetInput("file").Set(Sdf.AssetPath(_mean_image(folder, rgb)))
            st_in = src.GetInput("st")
            reader, _ = _source(st_in)
            while reader is not None and not (reader.GetIdAttr().Get() or "").startswith("UsdPrimvarReader"):
                reader, _ = _source(reader.GetInput("in"))
            st_name = reader.GetInput("varname").Get() if reader is not None and reader.GetInput("varname") else "st"
            continue
        inp.DisconnectSource()
        if np.ndim(value):
            inp.Set(Gf.Vec3f(*(float(x) for x in np.asarray(value)[:3])))
        else:
            inp.Set(float(value))
    # a texture nothing reads any more goes (it names a file beside the high model)
    for child in list(material.GetPrim().GetChildren()):
        sh = UsdShade.Shader(child)
        if sh.GetIdAttr().Get() == "UsdUVTexture":
            f = sh.GetInput("file").Get() if sh.GetInput("file") else None
            if f is not None and not f.path.startswith("./lod_textures/"):
                stage.RemovePrim(child.GetPath())
    return st_name


def _copy_material(flat: Sdf.Layer, stage: Usd.Stage, src: UsdShade.Material, folder: Path) -> tuple[UsdShade.Material, str | None]:
    """The high's material copied into /model/Looks, its textures made constants; the copy and its st primvar name."""
    dst = Sdf.Path(f"/model/Looks/{src.GetPrim().GetName()}")
    Sdf.CopySpec(flat, src.GetPath(), stage.GetRootLayer(), dst)
    m = UsdShade.Material(stage.GetPrimAtPath(dst))
    _retarget(stage.GetPrimAtPath(dst), src.GetPath(), dst)
    return m, _flatten_material(stage, m, folder)


def _new_level(folder: Path, level: str, doc: str) -> tuple[Usd.Stage, str]:
    name = f"lod_{level}.usda"
    (folder / name).unlink(missing_ok=True)
    stage = Usd.Stage.CreateNew(str(folder / name))
    stage.SetMetadata("upAxis", "Z")
    stage.SetMetadata("metersPerUnit", 1.0)
    root = UsdGeom.Xform.Define(stage, "/model").GetPrim()
    stage.SetDefaultPrim(root)
    root.SetMetadata("kind", "component")
    root.SetDocumentation(doc)
    UsdGeom.Scope.Define(stage, "/model/Looks")
    return stage, name


def write_decimated(folder: Path, level: str, high_path: Path, ratio: float) -> tuple[str, dict]:
    """folder/lod_<level>.usda: the high, each material's triangles quadric-decimated to `ratio` (see the module doc)."""
    import open3d as o3d

    high_stage = Usd.Stage.Open(str(high_path))
    flat = high_stage.Flatten()
    groups: dict = {}
    for hm in meshes_of(high_stage):
        per_tri = [hm["materials"][f] for f in hm["owner"]]
        two_sided = bool(UsdGeom.Mesh(hm["prim"]).GetDoubleSidedAttr().Get())
        for mat in {str(m.GetPath()) if m else "": m for m in per_tri}.items():
            key, m = mat
            sel = np.array([i for i, x in enumerate(per_tri) if (str(x.GetPath()) if x else "") == key])
            g = groups.setdefault(key, {"material": m, "points": [], "tris": [], "n": 0, "two_sided": False})
            g["points"].append(hm["points"])
            g["tris"].append(hm["tri"][sel] + g["n"])
            g["n"] += len(hm["points"])
            g["two_sided"] |= two_sided
    stage, name = _new_level(folder, level, f"{folder.name}'s high model decimated to {ratio:g} of its triangles (lod_match.py write_decimated)")
    written, faces, tris_in = 0, 0, 0
    for k, (key, g) in enumerate(sorted(groups.items())):
        mesh_in = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.vstack(g["points"])), o3d.utility.Vector3iVector(np.vstack(g["tris"]).astype(np.int32)))
        mesh_in.remove_duplicated_vertices()
        mesh_in.remove_degenerate_triangles()
        mesh_in.remove_unreferenced_vertices()
        n_in = len(mesh_in.triangles)
        tris_in += n_in
        if not n_in:
            continue
        target = int(np.ceil(n_in * ratio))
        # fewer than a tetrahedron's 4 faces is no shape: such a part stays whole; open edges held 1/ratio times harder (no cracks between parts)
        out = mesh_in.simplify_quadric_decimation(target, boundary_weight=1 / ratio) if target >= 4 else mesh_in
        out.remove_degenerate_triangles()
        out.remove_unreferenced_vertices()
        out.compute_vertex_normals()
        tri = np.asarray(out.triangles)
        if not len(tri):
            continue
        mat, st_name = _copy_material(flat, stage, g["material"], folder) if g["material"] else (None, None)
        pts = np.asarray(out.vertices, np.float32)
        mesh = UsdGeom.Mesh.Define(stage, f"/model/d{k}_{mat.GetPrim().GetName() if mat else 'none'}")
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(tri)))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(tri.reshape(-1).tolist()))
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(out.vertex_normals, np.float32)))
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        if g["two_sided"]:
            mesh.CreateDoubleSidedAttr(True)
        if st_name:
            UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(st_name, Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(Vt.Vec2fArray.FromNumpy(pts[:, :2]))
        if mat:
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
        written += 1
        faces += len(tri)
    _check_paths(stage.GetRootLayer(), folder)
    stage.GetRootLayer().Save()
    return name, {"meshes": written, "faces": faces, "from_faces": tris_in, "materials": written}


def write(folder: Path, level: str, high_path: Path, other_path: Path, fit: np.ndarray) -> tuple[str, dict]:
    """Write folder/lod_<level>.usda (the generic model fitted by fit, in the high's materials); its name and counts."""
    high_stage = Usd.Stage.Open(str(high_path))
    coarse_stage = Usd.Stage.Open(str(other_path))
    coarse = meshes_of(coarse_stage, fit)
    face_keys, materials = transfer(high_stage, coarse)
    flat = high_stage.Flatten()
    name = f"lod_{level}.usda"
    out_path = folder / name
    out_path.unlink(missing_ok=True)
    stage = Usd.Stage.CreateNew(str(out_path))
    stage.SetMetadata("upAxis", "Z")
    stage.SetMetadata("metersPerUnit", 1.0)
    root = UsdGeom.Xform.Define(stage, "/model").GetPrim()
    stage.SetDefaultPrim(root)
    root.SetMetadata("kind", "component")
    root.SetDocumentation(f"{Path(other_path).parent.name} (this model's {level} level) fitted here, each face in the material of {folder.name}'s high "
                          "model a camera sees there (lod_match.py)")
    UsdGeom.Scope.Define(stage, "/model/Looks")
    made, st_of = {}, {}

    def material_for(key) -> UsdShade.Material | None:
        if key in made:
            return made[key]
        if key[0] == "mat":
            src = materials.get(key[1])
            if src is None:
                made[key] = None
                return None
            m, st_of[key] = _copy_material(flat, stage, src, folder)
        else:
            glass, behind = materials[key[1]], materials.get(key[2])
            alpha = see_through(glass) or 0.25
            color = alpha * flat_diffuse(glass) + (1 - alpha) * (flat_diffuse(behind) if behind else np.full(3, 0.03))
            dst = Sdf.Path(f"/model/Looks/{glass.GetPrim().GetName()}_seen" + (f"_over_{behind.GetPrim().GetName()}" if behind else ""))
            m = UsdShade.Material.Define(stage, dst)
            surf = UsdShade.Shader.Define(stage, dst.AppendChild("PreviewSurface"))
            surf.CreateIdAttr("UsdPreviewSurface")
            gs = _surface(glass)
            rough = gs.GetInput("roughness").Get() if gs and gs.GetInput("roughness") and not gs.GetInput("roughness").HasConnectedSource() else None
            surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*(float(x) for x in color)))
            surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(rough) if rough is not None else 0.1)
            surf.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
            m.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), "surface")
            st_of[key] = None
        made[key] = m
        return m

    written, faces = 0, 0
    for k, (cm, keys) in enumerate(zip(coarse, face_keys)):
        counts, idx = cm["counts"], cm["indices"]
        starts = np.r_[0, np.cumsum(counts)[:-1]]
        mesh_src = UsdGeom.Mesh(cm["prim"])
        normals = mesh_src.GetNormalsAttr().Get()
        n_interp = mesh_src.GetNormalsInterpolation()
        if normals is None:
            pv = UsdGeom.PrimvarsAPI(cm["prim"]).GetPrimvar("normals")
            if pv and pv.HasValue():
                normals, n_interp = pv.ComputeFlattened(), pv.GetInterpolation()
        normals = np.asarray(normals, float) if normals is not None else None
        if normals is not None:
            # normals go through the inverse transpose of the fitted transform
            N = np.linalg.inv(cm["M"][:3, :3]).T
            normals = normals @ N
            normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        for key in sorted(set(keys), key=str):
            sel = np.array([i for i, x in enumerate(keys) if x == key])
            corner = np.concatenate([np.arange(starts[f], starts[f] + counts[f]) for f in sel])
            used, remap = np.unique(idx[corner], return_inverse=True)
            mat = material_for(key)
            mat_name = mat.GetPrim().GetName() if mat else "none"
            mesh = UsdGeom.Mesh.Define(stage, f"/model/m{k}_{mat_name}")
            mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(cm["points"][used].astype(np.float32)))
            mesh.CreateFaceVertexCountsAttr(Vt.IntArray(counts[sel].tolist()))
            mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(remap.astype(int).tolist()))
            mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            if np.linalg.det(cm["M"][:3, :3]) < 0 or mesh_src.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded:
                left = (mesh_src.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded) != (np.linalg.det(cm["M"][:3, :3]) < 0)
                mesh.CreateOrientationAttr(UsdGeom.Tokens.leftHanded if left else UsdGeom.Tokens.rightHanded)
            if mesh_src.GetDoubleSidedAttr().Get():
                mesh.CreateDoubleSidedAttr(True)
            if normals is not None:
                if n_interp == UsdGeom.Tokens.faceVarying and len(normals) == len(idx):
                    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals[corner].astype(np.float32)))
                    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
                elif n_interp in (UsdGeom.Tokens.vertex, UsdGeom.Tokens.varying) and len(normals) == len(cm["points"]):
                    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals[used].astype(np.float32)))
                    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
            if st_of.get(key):
                pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(st_of[key], Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
                # any st reads the one-color image; spread (xy in metres) so a texture streamer sees st area
                pv.Set(Vt.Vec2fArray.FromNumpy(cm["points"][used][:, :2].astype(np.float32)))
            if mat:
                UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
            written += 1
            faces += len(sel)
    _check_paths(stage.GetRootLayer(), folder)
    stage.GetRootLayer().Save()
    glass_keys = sum(1 for k in made if k[0] == "glass")
    return name, {"meshes": written, "faces": faces, "materials": len(made), "seen_through": glass_keys}


def _retarget(prim: Usd.Prim, old: Sdf.Path, new: Sdf.Path) -> None:
    """Point copied connections at the copy's path."""
    if old == new:
        return
    for p in Usd.PrimRange(prim):
        for attr in p.GetAttributes():
            conns = attr.GetConnections()
            if conns:
                attr.SetConnections([c.ReplacePrefix(old, new) for c in conns])


def _check_paths(layer: Sdf.Layer, folder: Path) -> None:
    """Refuse a file naming anything outside the asset's folder (an absolute path, a texture of the high left over)."""
    from pxr import UsdUtils

    bad = []
    UsdUtils.ModifyAssetPaths(layer, lambda p: bad.append(p) or p if p and (os.path.isabs(p) or not p.startswith("./lod_textures/")) else p)
    if bad:
        raise SystemExit(f"{folder.name}: lod file would name {sorted(set(bad))[:5]}")
