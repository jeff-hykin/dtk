"""One fidelity level, one look, for a whole assembled scene: called by assemble_scene.py after it writes scene.usda
(and by render_viewframes.py --lod), authoring overrides into looks_<level>.usda, the scene's strongest sublayer (the
referenced model files stay untouched; swapping the sublayer swaps the level).

- Every prim with a `lod` variant set (ground, facades, library models) gets the level selected, and what follows is
  done to the meshes of each of its other levels too (a renderer switching a car to a coarser level shows the same look).
- Instanced library models are made non-instanced in the scene (an instance's inside cannot be overridden).
- low: every material bound to a visible mesh loses its textures: each connected input of its UsdPreviewSurface is
  replaced by a constant (diffuseColor = the texture's average color, times its scale), so the scene is flat colors
  everywhere.
- medium/high: every visible mesh whose material is flat (or that has none: code-built objects, displayColor only)
  gets a generic PBR material from materials.py, tinted to its color (primvars:looks_tint on the mesh, and the
  material's reader fallback: a renderer that ignores a reader's fallback, as Blender does, still gets it), chosen by the mesh's and material's names and
  the object's build kind (pillar = concrete, pole = painted metal, bench = wood, crown = foliage, tire = rubber...).
  Its st are made in metres (a box projection by face normal, faceVarying; MuJoCo reads only primvars:st), so the
  texture is at real scale. Authored materials marked dimos:preserveMaterial also keep their finish. Glass, chrome and lights (opacity < 1, metallic >= 0.5, emissive, or named so: look_check.is_glass_or_light) keep
  their look.

recording2sim_verify/scripts/look_check.py lists whatever still breaks the rule.
"""

import hashlib
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
from pxr import Gf, Sdf, Tf, Usd, UsdGeom, UsdShade, Vt

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "verify"))
from look_check import is_glass_or_light, material_info, visible_meshes  # noqa: E402
from materials import material, shared_maps, srgb_to_linear, tint_target  # noqa: E402

# by name: first keyword hit in the mesh's or material's name wins
# a level, then the levels nearest it: what a model without that level shows instead
NEAREST = {"low": ["low", "medium", "high"], "medium": ["medium", "high", "low"], "high": ["high", "medium", "low"]}
NAME_KINDS = [
    (("tire", "tyre", "rubber", "pneu", "wheel_rubber"), "rubber"),
    (("leaf", "leaves", "foliage", "crown", "canopy", "bush", "plant", "hedge", "grass", "shrub"), "foliage"),
    (("trunk", "bark", "branch", "stake"), "bark"),
    (("wood", "plank", "slat", "timber"), "wood"),
    (("concrete", "stone", "cement"), "concrete"),
    (("brick",), "brick"),
    (("metal", "steel", "iron", "chrome", "silver", "alu", "pole", "frame", "rail", "rim", "bolt"), "painted_metal"),
    (("plastic", "lid", "bin"), "plastic"),
]
BUILD_KINDS = {
    "column": "concrete", "low_wall": "concrete", "ceiling": "concrete", "stairs": "concrete", "planter": "concrete",
    "pole": "painted_metal", "sign_pole": "painted_metal", "bollard": "painted_metal", "bike_rack": "painted_metal",
    "hydrant": "painted_metal", "manhole": "painted_metal", "generic_block": "painted_metal", "car": "painted_metal",
    "motorcycle": "painted_metal", "scooter": "painted_metal", "bicycle": "painted_metal", "door": "painted_metal",
    "window": "painted_metal", "garage_door": "rollup", "trash_can": "plastic", "wheelie_bin": "plastic",
    "traffic_cone": "plastic", "bench": "wood", "tree": "bark",
}


def _texture_mean(path: str, cache={}) -> np.ndarray:
    if path not in cache:
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            cache[path] = np.array([0.5, 0.5, 0.5])
        else:
            img = img.astype(np.float32) / (65535.0 if img.dtype == np.uint16 else 255.0)
            if img.ndim == 2:
                img = np.dstack([img] * 3)
            rgb = img[..., :3][..., ::-1]
            if img.shape[2] == 4:  # average where it is opaque
                a = img[..., 3] > 0.5
                rgb = rgb[a] if a.any() else rgb.reshape(-1, 3)
            cache[path] = np.asarray(rgb).reshape(-1, 3).mean(0)
    return cache[path]


def _source_value(inp: UsdShade.Input):
    """The constant a connected input stands for: a texture's mean (times scale, plus bias), a primvar reader's
    fallback, else None."""
    sources = inp.GetConnectedSources()[0] if inp.HasConnectedSource() else []
    for src in sources:
        shader = UsdShade.Shader(src.source.GetPrim())
        sid = shader.GetIdAttr().Get()
        if sid == "UsdUVTexture":
            f = shader.GetInput("file").Get()
            path = f.resolvedPath if f is not None else ""
            mean = _texture_mean(path) if path else np.array([0.5, 0.5, 0.5])
            scale = shader.GetInput("scale").Get() if shader.GetInput("scale") else None
            bias = shader.GetInput("bias").Get() if shader.GetInput("bias") else None
            v4 = np.r_[mean, 1.0] * (np.array(scale) if scale is not None else 1) + (np.array(bias) if bias is not None else 0)
            name = str(src.sourceName)
            return {"r": v4[0], "g": v4[1], "b": v4[2], "a": v4[3]}.get(name, v4[:3])
        if sid and sid.startswith("UsdPrimvarReader"):
            fb = shader.GetInput("fallback")
            return fb.Get() if fb else None
    return None


def flatten_material(mat: UsdShade.Material) -> int:
    """Replace every connected input of the material's UsdPreviewSurface shaders by a constant. Returns inputs changed."""
    changed = 0
    for prim in Usd.PrimRange(mat.GetPrim()):
        shader = UsdShade.Shader(prim)
        if not shader or shader.GetIdAttr().Get() != "UsdPreviewSurface":
            continue
        for inp in shader.GetInputs():
            if not inp.HasConnectedSource():
                continue
            name = inp.GetBaseName()
            if name == "diffuseColor":
                # a recolorable texture (its scale a primvar reader: body_color, plant_color, lid_color...) keeps its
                # per-object color: the surface reads the primvar straight, the texture dropped (flattened to its mean
                # times the scale's default, every green or blue bin rendered white at low)
                src = inp.GetConnectedSources()[0][0].source if inp.GetConnectedSources()[0] else None
                tex = UsdShade.Shader(src.GetPrim()) if src else None
                scale = tex.GetInput("scale") if tex and tex.GetIdAttr().Get() == "UsdUVTexture" else None
                reader = (UsdShade.Shader(scale.GetConnectedSources()[0][0].source.GetPrim())
                          if scale and scale.HasConnectedSource() and scale.GetConnectedSources()[0] else None)
                if reader and (reader.GetIdAttr().Get() or "").startswith("UsdPrimvarReader"):
                    inp.GetAttr().SetConnections([])
                    inp.ConnectToSource(reader.ConnectableAPI(), "result", UsdShade.AttributeType.Output, Sdf.ValueTypeNames.Float3)
                    changed += 1
                    continue
            value = _source_value(inp)
            inp.GetAttr().SetConnections([])
            if name == "diffuseColor":
                rgb = np.clip(np.array(value if value is not None else (0.5, 0.5, 0.5), float).reshape(-1)[:3], 0, 1)
                inp.Set(Gf.Vec3f(*rgb))
            elif name in ("roughness", "metallic", "occlusion", "clearcoat"):
                v = float(np.mean(value)) if value is not None else (0.8 if name == "roughness" else 0.0)
                inp.Set(float(np.clip(v, 0, 1)))
            elif name == "opacity":
                inp.Set(1.0)
            elif name == "emissiveColor":
                inp.Set(Gf.Vec3f(*np.clip(np.array(value if value is not None else (0, 0, 0), float).reshape(-1)[:3], 0, 1)))
            # normal / displacement: dropped (no connection = the surface's own normal)
            changed += 1
    return changed


def flat_color(mesh_prim: Usd.Prim, mat) -> tuple:
    """The color a flat-looking mesh shows: its material's diffuseColor (a primvar reader's primvar on the mesh or an
    ancestor, e.g. body_color), else the mesh's displayColor, else mid grey. rgb 0-255."""
    if mat:
        for prim in Usd.PrimRange(mat.GetPrim()):
            shader = UsdShade.Shader(prim)
            if not shader or shader.GetIdAttr().Get() != "UsdPreviewSurface":
                continue
            inp = shader.GetInput("diffuseColor")
            if inp is None:
                continue
            if inp.HasConnectedSource():
                for src in inp.GetConnectedSources()[0]:
                    reader = UsdShade.Shader(src.source.GetPrim())
                    if (reader.GetIdAttr().Get() or "").startswith("UsdPrimvarReader"):
                        name = reader.GetInput("varname").Get() if reader.GetInput("varname") else None
                        p = mesh_prim
                        while p and name:
                            pv = UsdGeom.PrimvarsAPI(p).GetPrimvar(str(name))
                            if pv and pv.HasValue():
                                # a color primvar is linear (object_models.py, scene_ws.py set-color): back to sRGB
                                v = np.clip(np.array(pv.Get(), float).reshape(-1)[:3], 0, 1)
                                return tuple(float(x) * 255 for x in np.where(v <= 0.0031308, v * 12.92, 1.055 * v ** (1 / 2.4) - 0.055))
                            p = p.GetParent()
                        fb = reader.GetInput("fallback")
                        if fb and fb.Get() is not None:
                            return tuple(float(x) * 255 for x in np.array(fb.Get()).reshape(-1)[:3])
            elif inp.Get() is not None:
                return tuple(float(x) * 255 for x in inp.Get())
    dc = UsdGeom.Gprim(mesh_prim).GetDisplayColorAttr().Get()
    if dc is not None and len(dc):
        return tuple(float(x) * 255 for x in np.mean(np.array(dc), axis=0))
    return (128.0, 128.0, 128.0)


def pick_kind(mesh_prim: Usd.Prim, mat, builds: dict) -> str | None:
    names = (mesh_prim.GetName() + " " + (mat.GetPrim().GetName() if mat else "")).lower()
    for keys, kind in NAME_KINDS:
        if any(k in names for k in keys):
            return kind
    for part in str(mesh_prim.GetPath()).split("/"):
        if part in builds:
            # a window's pane is glass (object_models.wall_panel builds it first, visuals/v0): its decided rgb is what
            # shows through it (window_obj0293's lit shop, 160,140,100), which as painted metal drew an orange slab
            if builds[part] == "window" and mesh_prim.GetName() == "v0":
                return "glass"
            return BUILD_KINDS.get(builds[part], "plastic")
    return "plastic"


def library_anchor(prim: Usd.Prim, cache: dict) -> tuple[Usd.Prim, str] | None:
    """The placed library model a mesh is inside (the prim referencing library/<asset>/model.usda) and that asset."""
    at = prim
    while at and not at.IsPseudoRoot():
        key = str(at.GetPath())
        if key not in cache:
            cache[key] = next((r.assetPath.split("/library/")[1].split("/")[0] for spec in at.GetPrimStack()
                               for r in spec.referenceList.GetAddedOrExplicitItems() if "/library/" in r.assetPath), None)
        if cache[key]:
            return at, cache[key]
        at = at.GetParent()
    return None


def world_st(mesh_prim: Usd.Prim, tile, relative_to: Usd.Prim | None = None, per_vertex: bool = False) -> Vt.Vec2fArray | None:
    """faceVarying st in texture repeats from world metres (or from relative_to's frame: a library model's own, the
    same for every placed copy): each face projected on the plane its normal faces most."""
    mesh = UsdGeom.Mesh(mesh_prim)
    pts = mesh.GetPointsAttr().Get()
    counts = mesh.GetFaceVertexCountsAttr().Get()
    idx = mesh.GetFaceVertexIndicesAttr().Get()
    if pts is None or counts is None or idx is None or not len(idx):
        return None
    xf = np.array(UsdGeom.Xformable(mesh_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), float)
    if relative_to is not None:
        xf = xf @ np.linalg.inv(np.array(UsdGeom.Xformable(relative_to).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), float))
    p = np.c_[np.array(pts, float), np.ones(len(pts))] @ xf
    p = p[:, :3]
    idx = np.array(idx)
    counts = np.array(counts)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    a, b, c = p[idx[starts]], p[idx[starts + 1]], p[idx[starts + np.minimum(2, counts - 1)]]
    face_n = np.cross(b - a, c - a)
    if per_vertex:
        # one st per point, projected on the plane its area-weighted normal faces most (a car body's 100k corners
        # as 20k points; on a dense mesh the faces between two projections are too small to see the seam)
        vn = np.zeros_like(p)
        np.add.at(vn, idx, np.repeat(face_n, counts, axis=0))
        axis = np.argmax(np.abs(vn), 1)
        q = p
    else:
        axis = np.repeat(np.argmax(np.abs(face_n), 1), counts)
        q = p[idx]
    u = np.where(axis == 0, q[:, 1], q[:, 0])
    v = np.where(axis == 2, q[:, 1], q[:, 2])
    return Vt.Vec2fArray.FromNumpy(np.c_[u / tile[0], v / tile[1]].astype(np.float32))


def define_material(stage, looks_path: str, kind: str, rgb, out_dir: Path, made: dict, gain=(1.0, 1.0, 1.0)) -> UsdShade.Material:
    """One material per (kind, color): the kind's shared texture set (materials.shared_maps, cloned once into
    out_dir/shared_maps/, the looks layer's folder, and named relative: a served scene names no file outside its
    folder) with the color as a tint through the color texture's scale, as materials.tinted_material writes it; the
    tint reads primvars:looks_tint (apply sets it on each mesh it binds this to; its fallback is this color too).
    Returns the material and its tint (linear)."""
    gain = tuple(float(g) for g in (gain if np.ndim(gain) else (gain,) * 3))
    key = (kind, tuple(int(x) // 8 for x in rgb)) + ((gain,) if gain != (1.0, 1.0, 1.0) else ())
    if key in made:
        return made[key]
    m = material(kind)
    maps = shared_maps(kind, out_dir)
    # the kind's render gain (look_gains.json: how much brighter or darker it renders than the real frames, per
    # channel in linear light, measured by recording2sim_sky material_match.py) times the photographed tint
    tint = Gf.Vec3f(*(np.array(srgb_to_linear(tint_target(kind, rgb))) * gain))
    name = f"{kind}_{hashlib.md5(str(key).encode()).hexdigest()[:8]}"
    mat = UsdShade.Material.Define(stage, f"{looks_path}/{name}")
    surf = UsdShade.Shader.Define(stage, f"{looks_path}/{name}/surface")
    surf.CreateIdAttr("UsdPreviewSurface")
    reader = UsdShade.Shader.Define(stage, f"{looks_path}/{name}/uv")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
    uv_out = reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    tint_reader = UsdShade.Shader.Define(stage, f"{looks_path}/{name}/tint")
    tint_reader.CreateIdAttr("UsdPrimvarReader_float3")
    tint_reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("looks_tint")
    tint_reader.CreateInput("fallback", Sdf.ValueTypeNames.Float3).Set(tint)
    tint_out = tint_reader.CreateOutput("result", Sdf.ValueTypeNames.Float3)
    for role, file, out_name, out_type, space, target_in, ttype in (
        ("color", maps["detail"], "rgb", Sdf.ValueTypeNames.Float3, None, "diffuseColor", Sdf.ValueTypeNames.Color3f),
        ("roughness", maps["roughness"], "r", Sdf.ValueTypeNames.Float, "raw", "roughness", Sdf.ValueTypeNames.Float),
        ("normal", maps["normal"], "rgb", Sdf.ValueTypeNames.Float3, "raw", "normal", Sdf.ValueTypeNames.Normal3f),
    ):
        tex = UsdShade.Shader.Define(stage, f"{looks_path}/{name}/{role}")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(file)
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv_out)
        for w in ("wrapS", "wrapT"):
            tex.CreateInput(w, Sdf.ValueTypeNames.Token).Set("repeat")
        if space:
            tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(space)
        if role == "color":
            # the value too (texture mean x scale is the low level's flat color), and the reader for renderers
            scale = tex.CreateInput("scale", Sdf.ValueTypeNames.Float4)
            scale.Set(Gf.Vec4f(tint[0], tint[1], tint[2], 1))
            scale.ConnectToSource(tint_out)
        if role == "normal":
            tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
            tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
        surf.CreateInput(target_in, ttype).ConnectToSource(tex.CreateOutput(out_name, out_type))
    surf.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    mat.CreateSurfaceOutput().ConnectToSource(surf.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    made[key] = (mat, tint)
    return made[key]


def apply(scene: Path, level: str, builds: dict, looks_file: Path | None = None, st_layer=None, gains: dict | None = None) -> dict:
    """Write the level's overrides into looks_<level>.usda beside the scene, as the scene's strongest sublayer
    (replacing any other looks_*.usda sublayer), so a level can be swapped without rebuilding. looks_file: write them
    there instead (scene_ws.py: one owner's layer). st_layer: an Sdf layer the library models' st classes go to (one
    per model for the whole scene, shared by every owner's layer) instead of the looks layer. gains: build kind -> its
    render gain (a factor, or one per channel, in linear light) on the tint of the materials this gives its meshes."""
    root_layer = Sdf.Layer.FindOrOpen(str(scene))
    root_layer.subLayerPaths[:] = [p for p in root_layer.subLayerPaths if not Path(p).name.startswith("looks_")]
    looks_file = looks_file or scene.parent / f"looks_{level}.usda"
    looks_file.unlink(missing_ok=True)
    looks_layer = Sdf.Layer.CreateNew(str(looks_file))
    looks_layer.Save()
    root_layer.subLayerPaths.insert(0, os.path.relpath(looks_file, scene.parent))
    root_layer.Save()
    stage = Usd.Stage.Open(root_layer)
    stage.SetEditTarget(Usd.EditTarget(looks_layer))
    root = stage.GetDefaultPrim()

    def select(wanted: str) -> int:
        """Every lod variant set at `wanted` (else its nearest level), nested ones too (a level's own inner set)."""
        picked, changed = 0, True
        while changed:
            changed, picked = False, 0
            for p in stage.Traverse():
                vs = p.GetVariantSets()
                if "lod" in vs.GetNames():
                    options = vs.GetVariantSet("lod").GetVariantNames()
                    pick = next((o for o in NEAREST[wanted] if o in options), None)
                    if pick:
                        picked += 1
                        if vs.GetVariantSet("lod").GetVariantSelection() != pick:
                            vs.GetVariantSet("lod").SetVariantSelection(pick)
                            changed = True
        return picked

    def uninstance() -> int:
        # an instance's inside cannot be overridden, so the scene un-instances them (nested ones too)
        count = 0
        while True:
            found = [p for p in stage.Traverse() if p.IsInstance()]
            if not found:
                return count
            for p in found:
                p.SetInstanceable(False)
            count += len(found)

    uninstanced = uninstance()
    # the one level everywhere
    selected = select(level)
    stats = {"level": level, "uninstanced": uninstanced, "lod_selected": selected, "flattened": 0, "given_material": 0, "kept": 0}
    made, done = {}, set()
    looks_path = f"{root.GetPath()}/Looks_{level}"
    stage.OverridePrim(looks_path)
    anchors, st_done, inherited = {}, set(), set()

    def look(prim: Usd.Prim) -> None:
        subsets = [s.GetPrim() for s in UsdGeom.Subset.GetAllGeomSubsets(UsdGeom.Imageable(prim))]
        targets = subsets or [prim]
        mats = []
        for t in targets:
            mat, _ = UsdShade.MaterialBindingAPI(t).ComputeBoundMaterial()
            if not mat and t is not prim:
                mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
            mats.append(mat)
        infos = [material_info(m) if m else {"textured": False, "opacity": 1.0, "metallic": 0.0, "emissive": False} for m in mats]
        if level == "low":
            for m, info in zip(mats, infos):
                if m and info["textured"] and str(m.GetPath()) not in done:
                    done.add(str(m.GetPath()))
                    if flatten_material(m):
                        stats["flattened"] += 1
            return
        any_textured = any(i["textured"] for i in infos)
        st_set = False
        tints = {}
        for t, m, info in zip(targets, mats, infos):
            if info.get("preserve", False) or info["textured"] or info["opacity"] < 1 or info["metallic"] >= 0.5 or info["emissive"] or is_glass_or_light(prim, m):
                continue
            kind = pick_kind(prim, m, builds)
            build = next((builds[part] for part in str(prim.GetPath()).split("/") if part in builds), None)
            new, tint = define_material(stage, looks_path, kind, flat_color(prim, m), looks_file.parent, made, (gains or {}).get(build, 1.0))
            UsdShade.MaterialBindingAPI.Apply(t).Bind(new)
            tints[t.GetPath()] = tint
            stats["given_material"] += 1
            if not any_textured and not st_set:
                st_set = True
                anchor = library_anchor(prim, anchors)
                if anchor is None:
                    st = world_st(prim, material(kind)["tile_m"])
                    if st is not None:
                        pv = UsdGeom.PrimvarsAPI(prim).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
                        pv.Set(st)
                        pv.BlockIndices()
                    continue
                # inside a placed library model: its st in the model's own frame, written once per model into a class
                # every placed copy inherits (per copy, 30 cars of one model were 30 copies of the same 400k values)
                place, asset = anchor
                # under the scene's root prim, not the layer's root: a scene that references its layers from that prim
                # (scene_ws.py export) brings only what is under it, and an inherit may not point outside it
                cls = root.GetPath().AppendChild(f"_looks_st_{Tf.MakeValidIdentifier(asset)}")
                rel = prim.GetPath().MakeRelativePath(place.GetPath())
                target = st_layer or looks_layer
                had = target.GetAttributeAtPath(cls.AppendPath(rel).AppendProperty("primvars:st"))
                if had is not None and had.default is not None:
                    mesh = UsdGeom.Mesh(prim)
                    wants = len(mesh.GetPointsAttr().Get() or []) if had.GetInfo("interpolation") == UsdGeom.Tokens.vertex else len(mesh.GetFaceVertexIndicesAttr().Get() or [])
                    # a model edited since (model-sync): st made for its old faces would land on the wrong ones
                    if len(had.default) != wants:
                        had = None
                if (asset, str(rel)) not in st_done and not had:
                    st_done.add((asset, str(rel)))
                    dense = len(UsdGeom.Mesh(prim).GetFaceVertexCountsAttr().Get() or []) > 500
                    st = world_st(prim, material(kind)["tile_m"], relative_to=place, per_vertex=dense)
                    if st is not None:
                        if not target.GetPrimAtPath(cls):
                            if not target.GetPrimAtPath(cls.GetParentPath()):
                                Sdf.CreatePrimInLayer(target, cls.GetParentPath()).specifier = Sdf.SpecifierOver
                            Sdf.CreatePrimInLayer(target, cls).specifier = Sdf.SpecifierClass
                        spec = Sdf.CreatePrimInLayer(target, cls.AppendPath(rel))
                        for old in ("primvars:st", "primvars:st:indices"):
                            if old in spec.attributes:
                                spec.RemoveProperty(spec.attributes[old])
                        a = Sdf.AttributeSpec(spec, "primvars:st", Sdf.ValueTypeNames.TexCoord2fArray)
                        a.default = st
                        a.SetInfo("interpolation", UsdGeom.Tokens.vertex if dense else UsdGeom.Tokens.faceVarying)
                        Sdf.AttributeSpec(spec, "primvars:st:indices", Sdf.ValueTypeNames.IntArray).default = Sdf.ValueBlock()
                        stats["st_written"] = stats.get("st_written", 0) + 1
                if str(place.GetPath()) not in inherited:
                    inherited.add(str(place.GetPath()))
                    place.GetInherits().AddInherit(cls)
                    stats["st_shared"] = stats.get("st_shared", 0) + 1
        if tints:
            # the tint on the mesh too (constant, or per face where subsets differ), so it does not hang on the fallback
            values = list(tints.values())
            if len(set(map(tuple, values))) == 1:
                pv = UsdGeom.PrimvarsAPI(prim).CreatePrimvar("looks_tint", Sdf.ValueTypeNames.Color3f, UsdGeom.Tokens.constant)
                pv.Set(values[0])
            else:
                per_face = [values[0]] * len(UsdGeom.Mesh(prim).GetFaceVertexCountsAttr().Get() or [])
                for path, tint in tints.items():
                    for i in UsdGeom.Subset(stage.GetPrimAtPath(path)).GetIndicesAttr().Get() or []:
                        per_face[i] = tint
                pv = UsdGeom.PrimvarsAPI(prim).CreatePrimvar("looks_tint", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.uniform)
                pv.Set(Vt.Vec3fArray(per_face))
            stats["tinted"] = stats.get("tinted", 0) + 1

    # then each other level's meshes the same way, selected in the session layer only (the looks layer keeps `level`)
    looked = set()
    for at in NEAREST[level]:
        if at != level:
            stage.SetEditTarget(Usd.EditTarget(stage.GetSessionLayer()))
            select(at)
            stage.SetEditTarget(Usd.EditTarget(looks_layer))
            stats["uninstanced"] += uninstance()
        fresh = [p for p in visible_meshes(stage) if p.GetPath() not in looked]
        looked.update(p.GetPath() for p in fresh)
        if at != level:
            stats[f"{at}_meshes"] = len(fresh)
        for prim in fresh:
            look(prim)
    stage.GetSessionLayer().Clear()
    looks_layer.Save()
    stats["materials_made"] = len(made)
    return stats


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("scene", type=Path)
    parser.add_argument("--level", choices=["low", "medium", "high"], required=True)
    parser.add_argument("--objects-index", type=Path, help="model/objects/index.json (object id -> build kind)")
    a = parser.parse_args()
    builds = {e["id"]: e["build"] for e in json.loads(a.objects_index.read_text())} if a.objects_index and a.objects_index.exists() else {}
    print(apply(a.scene, a.level, builds))
