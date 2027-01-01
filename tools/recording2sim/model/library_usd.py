"""A library model's USD, next to its model.glb in the asset cache: model_high.usda (the model as it ships: Z up,
meters, front +X as model.glb, its materials as UsdPreviewSurface, its textures in textures/) and model.usda, whose
root prim has a "lod" variant set: high = model_high.usda; medium and low = lod_<level>.usda (lod_match.py): the
hand-picked, more generic models meta.json "lod" names (e.g. {"medium": "car_lod_medium_sedan", "low": "car_lod_low"}:
their own model_high.usda, fitted to this model's size), each face in the material of this model's high surface a
camera sees there, so the model keeps its colors when a renderer switches level; default medium where there is one. A model no
generic level resembles names its levels in meta.json "lod_decimate" instead ({"medium": 0.1, "low": 0.02}: that
share of its own triangles, lod_match.write_decimated), in its own materials the same way. Plus a "collider" prim (the convex hull, purpose
guide). The body paint materials (meta.json "recolor") read their color from the primvar body_color where it is set
(a placed car sets it on its reference), else keep their own; each named part (meta.json "parts", material -> the
decision field that colors it, e.g. {"Black": "lid_rgb"}, {"cap": "cap_rgb"}) likewise from primvar <part>_color
(lid_color, cap_color: the field with _rgb made _color). Every level (each lod asset's own model_high.usda) reads the
same primvars (lod_<level>.usda copies the high's materials, readers and all), so one shared model is recolored per placed copy at every level. Run once per asset (the lod assets first); the scene
references model.usda.

model_high.usda comes from `dtk scene_toolkit mesh-to-usd` (the one converter: glTF taken as +Y up, written +Z up
meters, materials under /model/Looks named as in the source, textures once in model_high_textures/).

Lamp materials (meta.json "lights": {"head": [...], "tail": [...]}) glow by the primvars head_light / tail_light, dark
where unset (a driving traffic car sets them, a parked one does not).

usage: python library_usd.py ~/.cache/recording2sim/assets/<kind> [<kind folder> ...] [--lod-only | --lights-only]   (a python with pxr, PIL)
"""

import json
import sys
from pathlib import Path

import subprocess

import numpy as np
import trimesh
from PIL import Image
from pxr import Gf, Sdf, Tf, Usd, UsdGeom, UsdShade, Vt

import bark  # noqa: E402
import lod_match  # noqa: E402
from library import ANISOTROPY, STANDS_ON_BASE, base_center  # noqa: E402


def convert(glb: Path, out: Path) -> None:
    subprocess.run(["dtk", "scene_toolkit", "mesh-to-usd", str(glb), str(out), "--root", "model"], check=True, stdout=subprocess.DEVNULL)


def points_of(path: Path) -> np.ndarray:
    """Every mesh point of a USD in its root's frame (where the model stands: +Z up, meters)."""
    stage = Usd.Stage.Open(str(path))
    cache = UsdGeom.XformCache()
    out = []
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(prim).ComputePurpose() in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render):
            points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get() or [], float)
            if len(points):
                M = np.asarray(cache.GetLocalToWorldTransform(prim), float)
                out.append(points @ M[:3, :3] + M[3, :3])
    return np.vstack(out)


def part_primvar(field: str) -> str:
    """The primvar a decision's color field drives: lid_rgb -> lid_color (the body paint's is body_color)."""
    return field[: -len("_rgb")] + "_color" if field.endswith("_rgb") else field + "_color"


def primvar_of_materials(meta: dict) -> dict:
    """Material name (as USD names it) -> the primvar its color comes from: recolor ones body_color, named parts theirs."""
    out = {Tf.MakeValidIdentifier(n): "body_color" for n in meta.get("recolor", [])}
    out.update({Tf.MakeValidIdentifier(n): part_primvar(field) for n, field in meta.get("parts", {}).items()})
    return out


def paint_from_primvar(path: Path, primvars: dict) -> None:
    """Each listed material's diffuseColor from its primvar (body_color, lid_color, ...), falling back to its own color."""
    stage = Usd.Stage.Open(str(path))
    for prim in stage.Traverse():
        if not prim.IsA(UsdShade.Material):
            continue
        varname = primvars.get(prim.GetName())
        if varname is None:
            continue
        surface = next((UsdShade.Shader(c) for c in prim.GetChildren() if UsdShade.Shader(c).GetIdAttr().Get() == "UsdPreviewSurface"), None)
        if surface is None:
            continue
        diffuse = surface.GetInput("diffuseColor")
        if diffuse is None:
            continue
        reader = UsdShade.Shader.Define(stage, prim.GetPath().AppendChild(varname))
        reader.CreateIdAttr("UsdPrimvarReader_float3")
        reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set(varname)
        if diffuse.HasConnectedSource():
            # a textured body keeps its texture's detail and takes the color as the texture's scale: the texture becomes
            # its luminance (mean 0.85), the scale the primvar's color (fallback: the texture's mean / 0.85, as shipped)
            texture = UsdShade.Shader(diffuse.GetConnectedSource()[0].GetPrim())
            file = texture.GetInput("file").Get() if texture.GetInput("file") else None
            if file is None:
                continue
            image_path = Path(file.resolvedPath or (path.parent / file.path))
            src = Image.open(image_path)
            # alpha kept (a cut-out leaf or decal: mesh-to-usd wires its opacity to this texture's alpha)
            has_alpha = "A" in src.mode or "transparency" in src.info
            full = np.asarray(src.convert("RGBA"), np.float32) / 255
            rgba = full[..., :3]
            opaque = full[..., 3] > 0.5 if has_alpha else np.ones(rgba.shape[:2], bool)
            mean = rgba[opaque].mean(0) if opaque.any() else rgba.reshape(-1, 3).mean(0)
            luma = rgba @ np.array([0.299, 0.587, 0.114], np.float32)
            # detail at mean 0.85 (the brightest few percent clip): texture x color is about the color
            detail = np.clip(luma / max(float(luma[opaque].mean() if opaque.any() else luma.mean()), 1e-3) * 0.85, 0, 1)
            detail_path = image_path.with_name(image_path.stem + "_detail.png")
            out = (np.dstack([detail, detail, detail, full[..., 3]]) if has_alpha else detail) * 255
            Image.fromarray(out.astype(np.uint8), "RGBA" if has_alpha else "L").convert("RGBA" if has_alpha else "RGB").save(detail_path)
            texture.GetInput("file").Set(Sdf.AssetPath(str(detail_path.relative_to(path.parent))))
            reader.CreateInput("fallback", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(*(float(v) for v in mean / 0.85)))
            scale = texture.CreateInput("scale", Sdf.ValueTypeNames.Float4)
            scale.ConnectToSource(reader.ConnectableAPI(), "result", UsdShade.AttributeType.Output, Sdf.ValueTypeNames.Float3)
            continue
        own = diffuse.Get() or Gf.Vec3f(0.5, 0.5, 0.5)
        if max(own) < 0.02:
            # a paint shipped pure black (its real color set elsewhere, e.g. a vertex color or the author's renderer):
            # without a body_color the car shows a mid grey, not a hole
            own = Gf.Vec3f(0.5, 0.5, 0.5)
        reader.CreateInput("fallback", Sdf.ValueTypeNames.Float3).Set(own)
        diffuse.ConnectToSource(reader.ConnectableAPI(), "result", UsdShade.AttributeType.Output, Sdf.ValueTypeNames.Float3)
    stage.GetRootLayer().Save()


LIGHT_PRIMVARS = {"head": "head_light", "tail": "tail_light"}


def lights_from_primvar(path: Path, meta: dict) -> int:
    """Each lamp material (meta.json "lights": {"head": [...], "tail": [...]}) glows by the primvar head_light or
    tail_light (its emissiveColor), dark (fallback 0) where it is not set: a driving car's placement sets them, a parked
    car's does not. Returns how many materials it wired."""
    names = {Tf.MakeValidIdentifier(n): LIGHT_PRIMVARS[side] for side, ns in meta.get("lights", {}).items() for n in ns}
    if not names:
        return 0
    stage = Usd.Stage.Open(str(path))
    wired = 0
    for prim in stage.Traverse():
        varname = names.get(prim.GetName()) if prim.IsA(UsdShade.Material) else None
        surface = next((UsdShade.Shader(c) for c in prim.GetChildren() if UsdShade.Shader(c).GetIdAttr().Get() == "UsdPreviewSurface"), None) if varname else None
        if surface is None:
            continue
        reader = UsdShade.Shader.Define(stage, prim.GetPath().AppendChild(varname))
        reader.CreateIdAttr("UsdPrimvarReader_float3")
        reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set(varname)
        reader.CreateInput("fallback", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(0, 0, 0))
        emissive = surface.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f)
        emissive.ConnectToSource(reader.ConnectableAPI(), "result", UsdShade.AttributeType.Output, Sdf.ValueTypeNames.Float3)
        wired += 1
    stage.GetRootLayer().Save()
    return wired


def wind_outward(path: Path) -> int:
    """Every closed mesh's faces wound one way, outward (some library models ship a closed part with faces wound both
    ways: a renderer culling back faces shows holes, and mesh_check flags it). Closed as mesh_check judges it: points
    10 um apart welded, degenerate faces dropped. A flipped face's corners are reversed together with its
    faceVarying primvars (uvs, normals). Returns the faces flipped."""
    import trimesh

    stage = Usd.Stage.Open(str(path))
    flipped_total = 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        pts = np.asarray(mesh.GetPointsAttr().Get() or [], float)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get() or [], int)
        idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [], int)
        if not len(pts) or not len(counts):
            continue
        starts = np.r_[0, np.cumsum(counts)[:-1]]
        # triangles of each face (fan), and the face each came from
        tri, owner = [], []
        for fi, (s0, n) in enumerate(zip(starts, counts)):
            for k in range(1, n - 1):
                tri.append((idx[s0], idx[s0 + k], idx[s0 + k + 1]))
                owner.append(fi)
        tri, owner = np.asarray(tri), np.asarray(owner)
        u, weld = np.unique(np.round(pts / 1e-5).astype(np.int64), axis=0, return_inverse=True)
        t = weld.reshape(-1)[tri]
        keep = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])
        m = trimesh.Trimesh(u * 1e-5, t[keep], process=False)
        if not len(m.faces) or not m.is_watertight or (m.is_winding_consistent and m.volume > 0):
            continue
        before = m.faces.copy()
        trimesh.repair.fix_winding(m)
        trimesh.repair.fix_inversion(m)
        if not (m.is_winding_consistent and m.volume > 0):
            continue
        turned = np.array([not any(np.array_equal(np.roll(a, k), b) for k in range(3)) for a, b in zip(before, m.faces)])
        faces = sorted(set(owner[keep][turned].tolist()))
        if not faces:
            continue
        # reverse each turned face's corners, in the indices and every faceVarying primvar alike
        order = np.arange(len(idx))
        for fi in faces:
            s0, n = starts[fi], counts[fi]
            order[s0:s0 + n] = order[s0:s0 + n][::-1]
        mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray(idx[order].tolist()))
        for pv in UsdGeom.PrimvarsAPI(prim).GetPrimvars():
            if pv.GetInterpolation() != UsdGeom.Tokens.faceVarying:
                continue
            if pv.IsIndexed():
                ind = np.asarray(pv.GetIndices())
                pv.SetIndices(Vt.IntArray(ind[order].tolist()))
            else:
                vals = pv.Get()
                if vals is not None and len(vals) == len(idx):
                    pv.Set(type(vals)([vals[i] for i in order]))
        normals = mesh.GetNormalsAttr()
        if normals.HasAuthoredValue() and mesh.GetNormalsInterpolation() == UsdGeom.Tokens.faceVarying:
            vals = normals.Get()
            if vals is not None and len(vals) == len(idx):
                normals.Set(type(vals)([vals[i] for i in order]))
        flipped_total += len(faces)
    if flipped_total:
        stage.GetRootLayer().Save()
    return flipped_total


def hide_shells_on_paint(path: Path, primvars: dict) -> int:
    """Hide the meshes that lie on the body paint's surface (most of their points within 3 mm of it): a second shell
    over the paint (a decal or wrap layer) z-fights with it, and the car comes out blotched in the paint's and the
    shell's colors. Returns how many were hidden."""
    from scipy.spatial import cKDTree

    stage = Usd.Stage.Open(str(path))
    cache = UsdGeom.XformCache()
    meshes = []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get() or [], float)
        if not len(points):
            continue
        M = np.asarray(cache.GetLocalToWorldTransform(prim), float)
        material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        meshes.append((prim, material.GetPrim().GetName() if material else "", points @ M[:3, :3] + M[3, :3]))
    painted = [p for _, name, p in meshes if primvars.get(name) == "body_color"]
    if not painted:
        return 0
    tree = cKDTree(np.vstack(painted))
    hidden = 0
    for prim, name, points in meshes:
        if name in primvars or len(points) < 30:
            continue
        if (tree.query(points)[0] < 0.003).mean() > 0.5:
            UsdGeom.Imageable(prim).MakeInvisible()
            hidden += 1
    stage.GetRootLayer().Save()
    return hidden


def dielectric_paint(path: Path, primvars: dict) -> int:
    """Car paint is a clear-coated dielectric: each body_color material metallic 0 (a metallic texture dropped), roughness at most 0.35. A material
    left at glTF's defaults (metallic 1 and roughness 1, no texture: its source had no PBR settings) is a dielectric too,
    not chrome. Returns the materials changed."""
    stage = Usd.Stage.Open(str(path))
    changed = 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdShade.Material):
            continue
        surface = next((UsdShade.Shader(c) for c in prim.GetChildren() if UsdShade.Shader(c).GetIdAttr().Get() == "UsdPreviewSurface"), None)
        if surface is None or surface.GetInput("metallic") is None:
            continue
        metallic, roughness = surface.GetInput("metallic"), surface.GetInput("roughness")
        if primvars.get(prim.GetName()) == "body_color":
            # paint is a dielectric even where the source's metallic-roughness texture calls it metal
            metallic.DisconnectSource()
            metallic.Set(0.0)
            if roughness is not None and not roughness.HasConnectedSource():
                roughness.Set(min(float(roughness.Get() if roughness.Get() is not None else 0.35), 0.35))
            changed += 1
        elif not metallic.HasConnectedSource() and metallic.Get() == 1 and roughness is not None and not roughness.HasConnectedSource() and roughness.Get() == 1:
            metallic.Set(0.0)
            changed += 1
    stage.GetRootLayer().Save()
    return changed


def fit_of(meta: dict, folder: Path, points: np.ndarray, other_points: np.ndarray) -> np.ndarray:
    """The 4x4 (row vectors) fitting a generic level to this model as library.py fits a model (ANISOTROPY; a tree by height, on its trunk)."""
    size = points.max(0) - points.min(0)
    other_size = other_points.max(0) - other_points.min(0)
    wanted = size / other_size
    kind = meta.get("kind") or folder.name.rstrip("_0123456789")
    ref = wanted[2] if kind in STANDS_ON_BASE else float(np.exp(np.log(wanted).mean()))
    scale = np.clip(wanted, ref / np.sqrt(ANISOTROPY), ref * np.sqrt(ANISOTROPY))
    move = np.zeros(3)
    if kind in STANDS_ON_BASE:
        # a tree's levels share its trunk, not its bounding box (each crown leans its own way)
        move[:2] = base_center(points)[:2] - base_center(other_points)[:2] * scale[:2]
    elif meta.get("mounted"):
        # a mounted model (signal heads hung on another pole) is not on the ground: its levels share its box
        mid = lambda p: np.r_[(p.min(0)[:2] + p.max(0)[:2]) / 2, p.min(0)[2]]
        move = mid(points) - mid(other_points) * scale
    M = np.diag([*scale, 1.0])
    M[3, :3] = move
    return M


def build(folder: Path, lod_only: bool = False) -> None:
    meta = json.loads((folder / "meta.json").read_text())
    if not lod_only:
        convert(folder / "model.glb", folder / "model_high.usda")
    points = points_of(folder / "model_high.usda")
    hull_mesh = trimesh.PointCloud(points).convex_hull
    collider = (hull_mesh.vertices.tolist(), hull_mesh.faces.tolist())
    if not lod_only:
        paint_from_primvar(folder / "model_high.usda", primvar_of_materials(meta))
        hide_shells_on_paint(folder / "model_high.usda", primvar_of_materials(meta))
        dielectric_paint(folder / "model_high.usda", primvar_of_materials(meta))
        lights_from_primvar(folder / "model_high.usda", meta)
        flipped = wind_outward(folder / "model_high.usda")
        if flipped:
            print(f"{folder.name}: {flipped} faces of closed meshes turned outward (shipped wound both ways)")
        # a tree's trunk in tileable bark, its UVs in metres, its base closed and sunk (meta.json "bark")
        bark_note = bark.apply(folder)
        if bark_note:
            print(bark_note)
    stage = Usd.Stage.CreateNew(str(folder / "model.usda"))
    stage.SetMetadata("upAxis", "Z")
    stage.SetMetadata("metersPerUnit", 1.0)
    root = UsdGeom.Xform.Define(stage, "/model").GetPrim()
    stage.SetDefaultPrim(root)
    root.SetMetadata("kind", "component")
    variants = root.GetVariantSets().AddVariantSet("lod")
    # meta.json "lod_decimate" {level: share of triangles}: that level is this model decimated, not a generic model
    decimate = meta.get("lod_decimate", {})
    levels = {"high": None, **meta.get("lod", {}), **{lod: None for lod in decimate}}
    for lod, other in levels.items():
        variants.AddVariant(lod)
        variants.SetVariantSelection(lod)
        with variants.GetVariantEditContext():
            if lod in decimate:
                name, counts = lod_match.write_decimated(folder, lod, folder / "model_high.usda", float(decimate[lod]))
                UsdGeom.Xform.Define(stage, f"/model/{lod}").GetPrim().GetReferences().AddReference(f"./{name}")
                print(f"{folder.name}: {lod} = its high decimated ({counts['from_faces']} -> {counts['faces']} faces, {counts['materials']} materials)")
                continue
            if other is None:
                root.GetReferences().AddReference("./model_high.usda")
                continue
            other_high = folder.parent / other / "model_high.usda"
            fit = fit_of(meta, folder, points, points_of(other_high))
            level = UsdGeom.Xform.Define(stage, f"/model/{lod}")
            if other == folder.name:
                # its own model at this level too (a pole variant): as it is
                level.AddTransformOp().Set(Gf.Matrix4d(fit.tolist()))
                level.GetPrim().GetReferences().AddReference(f"../{other}/model_high.usda")
                continue
            # the generic model fitted here in this model's own materials (lod_match.py): colors stay when the level switches
            name, counts = lod_match.write(folder, lod, folder / "model_high.usda", other_high, fit)
            level.GetPrim().GetReferences().AddReference(f"./{name}")
            print(f"{folder.name}: {lod} = {other} in its own materials ({counts['faces']} faces, {counts['materials']} materials, {counts['seen_through']} seen through glass)")
    variants.SetVariantSelection("medium" if "medium" in levels else "high")
    points, faces = collider
    hull = UsdGeom.Mesh.Define(stage, "/model/collider")
    hull.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in points]))
    hull.CreateFaceVertexCountsAttr([3] * len(faces))
    hull.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    hull.CreatePurposeAttr(UsdGeom.Tokens.guide)
    # invisible to a camera and a lidar alike (the loader reads displayOpacity as what a lidar sees)
    hull.CreateDisplayOpacityPrimvar().Set([0.0])
    stage.GetRootLayer().Save()
    print(f"{folder.name}: model.usda (lod {', '.join(levels)}; collider {len(points)} points)")


# --lod-only: rewrite model.usda (its lod fits, collider) from the model_high.usda as it is, without re-converting
# --lights-only: only wire meta.json "lights" into model_high.usda as it is (lights_from_primvar)
lod_only = "--lod-only" in sys.argv
lights_only = "--lights-only" in sys.argv
for arg in [a for a in sys.argv[1:] if a not in ("--lod-only", "--lights-only")]:
    if lights_only:
        folder = Path(arg).expanduser()
        print(f"{folder.name}: {lights_from_primvar(folder / 'model_high.usda', json.loads((folder / 'meta.json').read_text()))} lamp materials glow by head_light/tail_light")
    else:
        build(Path(arg).expanduser(), lod_only)
