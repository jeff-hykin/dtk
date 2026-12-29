"""A library tree's trunk in a tileable PBR bark (meta.json "bark": {"material", "texture", "tile_m"}), applied by
library_usd.py after it converts the model, at every level the tree has:

- the bark set: Poly Haven's CC0 2K maps (color, OpenGL normal, roughness), downloaded once into the asset's
  bark_textures/, its color as detail x the primvar bark_color, the same primvar the flat low level reads; the leaf
  materials (meta.json "leaf_materials") likewise read leaf_color at every level (library.py tree_colors sets both
  per tree from its photographed colors)
- UVs in metres over tile_m, so the bark's features keep their real size on any trunk: around the trunk (arc length
  about its axis, the axis and radius measured per 10 cm of height) where a face is on the trunk, else projected
  along the face's main normal axis (branches)
- the trunk closed at its base and sunk `sink` metres below the model's ground (z=0), so no open cylinder shows and
  no seam of light shows between the trunk and the ground

    python bark.py ASSET_FOLDER        (what library_usd.py runs; the folder's meta.json says what)
"""

import json
import sys
from pathlib import Path
import urllib.request

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

POLYHAVEN = "https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/{name}/{name}_{map}_2k.jpg"
MAPS = {"color": "diff", "normal": "nor_gl", "roughness": "rough"}


def bark_maps(folder: Path, texture: str) -> dict:
    """The bark set's files (relative to the folder), downloaded once."""
    out = {}
    for key, suffix in MAPS.items():
        rel = Path("bark_textures") / f"{texture}_{suffix}_2k.jpg"
        if not (folder / rel).exists():
            (folder / rel).parent.mkdir(exist_ok=True)
            req = urllib.request.Request(POLYHAVEN.format(name=texture, map=suffix), headers={"User-Agent": "Mozilla/5.0"})
            tmp = (folder / rel).with_suffix(".part")
            tmp.write_bytes(urllib.request.urlopen(req, timeout=120).read())
            tmp.rename(folder / rel)
        out[key] = rel
    return out


def linear(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def detail_texture(src: Path, dst: Path) -> np.ndarray:
    """A color texture as detail: each channel divided by its mean in linear light and set to mean 0.85 (the house
    convention, library_usd.paint_from_primvar: detail x color is about the color), alpha kept; written as sRGB PNG.
    Returns the source's linear mean color (of its opaque texels)."""
    from PIL import Image

    im = Image.open(src)
    # an alpha channel, or a palette/greyscale image with a transparent colour (leaf cards ship as palette PNGs)
    has_alpha = "A" in im.mode or "transparency" in im.info
    rgba = np.asarray(im.convert("RGBA"), float) / 255
    opaque = rgba[..., 3] > 0.5 if has_alpha else np.ones(rgba.shape[:2], bool)
    lin = linear(rgba[..., :3])
    mean = lin[opaque].mean(0) if opaque.any() else lin.reshape(-1, 3).mean(0)
    detail = np.clip(lin / np.maximum(mean, 1e-4) * 0.85, 0, 1)
    srgb = np.where(detail <= 0.0031308, detail * 12.92, 1.055 * detail ** (1 / 2.4) - 0.055)
    out = np.dstack([srgb, rgba[..., 3:]]) if has_alpha else srgb
    Image.fromarray((out * 255 + 0.5).astype(np.uint8)).save(dst)
    return mean


def color_reader(stage, mat_path: Sdf.Path, primvar: str, fallback):
    reader = UsdShade.Shader.Define(stage, mat_path.AppendChild(primvar))
    reader.CreateIdAttr("UsdPrimvarReader_float3")
    reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set(primvar)
    reader.CreateInput("fallback", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(*(float(v) for v in fallback)))
    return reader


def weld(points: np.ndarray) -> np.ndarray:
    """Index of each point's welded copy (points within 0.1 mm are one)."""
    _, inverse = np.unique(np.round(points / 1e-4).astype(np.int64), axis=0, return_inverse=True)
    return inverse.ravel()


def close_and_sink(world: np.ndarray, tris: np.ndarray, sink: float):
    """World points with the base's open rim sunk below z=0, and the cap triangles (world points, 3 per triangle)."""
    w = weld(world)
    edges = np.sort(np.stack([w[tris[:, [0, 1, 2]]].ravel(), w[tris[:, [1, 2, 0]]].ravel()], 1), axis=1)
    uniq, count = np.unique(edges, axis=0, return_counts=True)
    rim = uniq[count == 1]
    pos = np.zeros((w.max() + 1, 3))
    pos[w] = world
    base = world[:, 2].min()
    rim = rim[(pos[rim[:, 0], 2] < base + 0.03) & (pos[rim[:, 1], 2] < base + 0.03)]
    if not len(rim):
        # closed already: its bottom sunk
        world = world.copy()
        world[world[:, 2] < base + 0.01, 2] = -sink
        return world, np.zeros((0, 3))
    ring = np.unique(rim.ravel())
    world = world.copy()
    world[np.isin(w, ring), 2] = -sink
    pos[ring, 2] = -sink
    center = np.r_[pos[ring, :2].mean(0), -sink]
    # a fan from the rim's center, wound to face down
    cap = []
    for a, b in rim:
        tri = np.array([pos[a], pos[b], center])
        if np.cross(tri[1] - tri[0], tri[2] - tri[0])[2] > 0:
            tri = tri[[1, 0, 2]]
        cap.append(tri)
    return world, np.concatenate(cap)


def metric_st(world: np.ndarray, tris: np.ndarray, tile_m: float) -> np.ndarray:
    """st per face corner (faceVarying: a face on the trunk's seam unwraps on its own), in repeats of tile_m metres."""
    z = world[:, 2]
    # the trunk's axis and radius per 10 cm of height, up to where it branches (the slice widens past twice its base)
    bins = np.arange(0, z.max() + 0.1, 0.1)
    centers, radii, top = [], [], 0.0
    width0 = None
    for z0 in bins:
        s = world[(z >= z0) & (z < z0 + 0.1), :2]
        if len(s) < 8:
            break
        lo, hi = s.min(0), s.max(0)
        width = float((hi - lo).max())
        width0 = width0 or width
        if width > 2 * width0:
            break
        centers.append((lo + hi) / 2)
        radii.append(width / 2)
        top = z0 + 0.1
    centers, radii = np.array(centers), np.array(radii)
    st = np.zeros((len(tris), 3, 2))
    for i, t in enumerate(tris):
        p = world[t]
        k = int(np.clip(p[:, 2].mean() // 0.1, 0, max(len(radii) - 1, 0)))
        rel = p[:, :2] - centers[k] if len(radii) else p[:, :2]
        on_trunk = len(radii) and p[:, 2].mean() < top and np.linalg.norm(rel, axis=1).max() < 1.6 * radii[k] + 0.02
        if on_trunk:
            theta = np.arctan2(rel[:, 1], rel[:, 0])
            if theta.max() - theta.min() > np.pi:
                theta[theta < 0] += 2 * np.pi
            st[i] = np.stack([theta * radii[k], p[:, 2]], 1) / tile_m
        else:
            n = np.abs(np.cross(p[1] - p[0], p[2] - p[0]))
            drop = int(np.argmax(n))
            st[i] = p[:, [a for a in range(3) if a != drop]] / tile_m
    return st.reshape(-1, 2)


def bark_material(stage, path: Sdf.Path, maps: dict, folder: Path) -> list:
    """The trunk's material rebuilt as the bark set: its color texture as detail x the primvar bark_color (the same
    primvar the flat low level reads), normal, roughness, all on st. Returns the bark's linear mean color."""
    detail = Path(str(maps["color"]).replace("_diff_", "_detail_")).with_suffix(".png")
    mean = detail_texture(folder / maps["color"], folder / detail)
    maps = {**maps, "color": detail}
    stage.RemovePrim(path)
    mat = UsdShade.Material.Define(stage, path)
    surface = UsdShade.Shader.Define(stage, path.AppendChild("PreviewSurface"))
    surface.CreateIdAttr("UsdPreviewSurface")
    surface.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    mat.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
    st = UsdShade.Shader.Define(stage, path.AppendChild("stReader"))
    st.CreateIdAttr("UsdPrimvarReader_float2")
    st.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
    color_primvar = color_reader(stage, path, "bark_color", mean)

    def texture(name, key, space, output, out_type):
        t = UsdShade.Shader.Define(stage, path.AppendChild(name))
        t.CreateIdAttr("UsdUVTexture")
        t.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("./" + str(maps[key])))
        t.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(space)
        t.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        t.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        t.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st.ConnectableAPI(), "result")
        return t, t.CreateOutput(output, out_type)

    color, color_out = texture("baseColorTexture", "color", "sRGB", "rgb", Sdf.ValueTypeNames.Float3)
    color.CreateInput("scale", Sdf.ValueTypeNames.Float4).ConnectToSource(color_primvar.ConnectableAPI(), "result", UsdShade.AttributeType.Output, Sdf.ValueTypeNames.Float3)
    surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(color_out)
    normal, normal_out = texture("normalTexture", "normal", "raw", "rgb", Sdf.ValueTypeNames.Float3)
    normal.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
    normal.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
    surface.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(normal_out)
    _, rough_out = texture("roughnessTexture", "roughness", "raw", "r", Sdf.ValueTypeNames.Float)
    surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(rough_out)
    return [round(float(v), 5) for v in mean]


def flat_material(stage, path: Sdf.Path, primvar: str, fallback) -> None:
    """The trunk's material as one flat color read from the primvar (the low level: one look per level, no textures)."""
    stage.RemovePrim(path)
    mat = UsdShade.Material.Define(stage, path)
    surface = UsdShade.Shader.Define(stage, path.AppendChild("PreviewSurface"))
    surface.CreateIdAttr("UsdPreviewSurface")
    surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.9)
    mat.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
    reader = UsdShade.Shader.Define(stage, path.AppendChild(primvar))
    reader.CreateIdAttr("UsdPrimvarReader_float3")
    reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set(primvar)
    reader.CreateInput("fallback", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(*fallback))
    surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(reader.ConnectableAPI(), "result", UsdShade.AttributeType.Output, Sdf.ValueTypeNames.Float3)


def leaf_color(stage, folder: Path, names: list, flat: bool) -> tuple[int, list]:
    """Each leaf material reads the primvar leaf_color, at every level: a textured one as its texture made detail
    (alpha kept) x leaf_color, a flat one (the low level's crowns) as its diffuse. The fallback is the material's own
    color (a measured render gain on the texture folded in). Returns (materials, their mean linear color)."""
    done, means = 0, []
    for prim in stage.Traverse():
        if not prim.IsA(UsdShade.Material) or prim.GetName() not in names:
            continue
        for child in Usd.PrimRange(prim):
            surface = UsdShade.Shader(child)
            if not surface or surface.GetIdAttr().Get() != "UsdPreviewSurface":
                continue
            diffuse = surface.GetInput("diffuseColor")
            if diffuse is None:
                continue
            if diffuse.HasConnectedSource():
                tex = UsdShade.Shader(diffuse.GetConnectedSource()[0].GetPrim())
                if tex.GetIdAttr().Get() != "UsdUVTexture":
                    continue
                gain = np.ones(3)
                own = tex.GetInput("scale")
                if own and own.HasConnectedSource():
                    fb = UsdShade.Shader(own.GetConnectedSource()[0].GetPrim()).GetInput("fallback")
                    gain = np.asarray(fb.Get(), float)[:3] if fb and fb.Get() is not None else gain
                elif own and own.Get() is not None:
                    gain = np.asarray(own.Get(), float)[:3]
                f = tex.GetInput("file").Get()
                src = Path(f.resolvedPath or (folder / f.path))
                if src.stem.endswith("_detail"):
                    continue  # made already (a rerun)
                dst = src.with_name(src.stem + "_detail.png")
                mean = detail_texture(src, dst) * gain
                tex.GetInput("file").Set(Sdf.AssetPath("./" + str(dst.relative_to(folder.resolve()))))
                reader = color_reader(stage, prim.GetPath(), "leaf_color", mean)
                tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).ConnectToSource(reader.ConnectableAPI(), "result", UsdShade.AttributeType.Output, Sdf.ValueTypeNames.Float3)
            else:
                own = np.asarray(diffuse.Get() or (0.2, 0.3, 0.1), float)[:3]
                mean = own
                reader = color_reader(stage, prim.GetPath(), "leaf_color", own)
                diffuse.ConnectToSource(reader.ConnectableAPI(), "result", UsdShade.AttributeType.Output, Sdf.ValueTypeNames.Float3)
            means.append(mean)
            done += 1
    return done, ([round(float(v), 5) for v in np.mean(means, 0)] if means else None)


def apply(folder: Path) -> str | None:
    meta = json.loads((folder / "meta.json").read_text())
    spec = meta.get("bark")
    if not spec:
        return None
    maps = None if spec.get("flat") else bark_maps(folder, spec["texture"])
    stage = Usd.Stage.Open(str(folder / "model_high.usda"))
    names = spec["material"] if isinstance(spec["material"], list) else [spec["material"]]
    looks = [p for p in stage.Traverse() if p.IsA(UsdShade.Material) and p.GetName() in names]
    if not looks:
        raise SystemExit(f"{folder.name}: no material {names}")
    mat_paths = [m.GetPath() for m in looks]
    cache = UsdGeom.XformCache()
    meshes = [p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)
              and set(UsdShade.MaterialBindingAPI(p).GetDirectBindingRel().GetTargets()) & set(mat_paths)]
    for prim in meshes:
        mesh = UsdGeom.Mesh(prim)
        counts = np.array(mesh.GetFaceVertexCountsAttr().Get())
        if counts.max() != 3:
            raise SystemExit(f"{prim.GetPath()}: bark.py takes triangles")
        local = np.array(mesh.GetPointsAttr().Get(), float)
        tris = np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        M = np.array(cache.GetLocalToWorldTransform(prim), float)
        world = local @ M[:3, :3] + M[3, :3]
        world, cap = close_and_sink(world, tris, float(spec.get("sink", 0.05)))
        # the cap as its own triangles (the mesh is unwelded, normals per point), facing down
        n0 = len(world)
        world = np.vstack([world, cap]) if len(cap) else world
        tris = np.vstack([tris, np.arange(n0, len(world)).reshape(-1, 3)]) if len(cap) else tris
        st = metric_st(world, tris, float(spec["tile_m"]))
        Minv = np.linalg.inv(M)
        local = world @ Minv[:3, :3] + Minv[3, :3]
        normals = np.array(mesh.GetNormalsAttr().Get() or [], float)
        if len(normals) == n0 and len(cap):
            down = np.array([0.0, 0.0, -1.0]) @ Minv[:3, :3]
            normals = np.vstack([normals, np.tile(down / np.linalg.norm(down), (len(cap), 1))])
            mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normals.astype(np.float32)))
        mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(local.astype(np.float32)))
        mesh.GetFaceVertexCountsAttr().Set([3] * len(tris))
        mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(tris.ravel().astype(np.int32)))
        mesh.GetExtentAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*local.min(0)), Gf.Vec3f(*local.max(0))]))
        pv = UsdGeom.PrimvarsAPI(prim)
        pv.RemovePrimvar("st")
        pv.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying).Set(Vt.Vec2fArray.FromNumpy(st.astype(np.float32)))
        for name in ("displayColor",):
            p = pv.GetPrimvar(name)
            if p and p.GetInterpolation() != UsdGeom.Tokens.constant:
                pv.RemovePrimvar(name)
    bark_mean = None
    for mat_path in mat_paths:
        if maps is None:
            flat_material(stage, mat_path, "bark_color", tuple(spec.get("fallback", (0.1, 0.07, 0.04))))
        else:
            bark_mean = bark_material(stage, mat_path, maps, folder)
    leaves, leaf_mean = leaf_color(stage, folder, meta.get("leaf_materials", []), maps is None)
    stage.GetRootLayer().Save()
    # what library.py tints from: the bark's and the leaves' own linear mean colors
    changed = {k: v for k, v in (("bark_mean_linear", bark_mean), ("leaf_mean_linear", leaf_mean)) if v is not None and meta.get(k) != v}
    if changed:
        meta.update(changed)
        meta.pop("leaf_base_gain", None)
        meta.pop("leaf_mean_rgb", None)
        (folder / "meta.json").write_text(json.dumps(meta, indent=1))
    look = "flat bark_color" if maps is None else f"{spec['texture']} ({spec['tile_m']} m a repeat)"
    return f"{folder.name}: {names} {look} on {len(meshes)} mesh(es), base closed and sunk, {leaves} leaf materials on leaf_color"


if __name__ == "__main__":
    for f in sys.argv[1:]:
        print(apply(Path(f).expanduser()))
