"""Existing models first: a library mesh for an object's kind (curated into ~/.cache/recording2sim/assets/<kind>/:
model.glb normalized to meters, +Z up, front along +X, origin on the ground at its footprint's center; meta.json with
the paintable body materials), scaled to the object's measured size and painted its photographed color. Returns the
same parts object_models' builders do, or None when no library mesh fits, so the code-built model is the fallback.
"""

import functools
import json
import os
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

# RECORDING2SIM_ASSETS: another library folder (e.g. one kind's models only, to see them without the rest)
ASSETS = Path(os.environ.get("RECORDING2SIM_ASSETS", "~/.cache/recording2sim/assets")).expanduser()


def kind_for(dec: dict, length: float) -> str | None:
    """The library kind for a decision, or None where the parametric builder is the model (architecture, covers)."""
    build, kind, variant = dec["build"], dec.get("kind", ""), dec.get("variant", "")
    if build == "car":
        if kind == "van":
            return "car_van" if length > 5.2 else "car_minivan"
        return {"sedan": "car_sedan", "hatch": "car_hatch", "suv": "car_suv", "pickup": "car_pickup", "truck": "car_box_truck", "smart": "car_smart"}.get(kind, "car_sedan")
    if build == "pole":
        return "traffic_light" if dec.get("signal") else ("street_lamp" if dec.get("arm", 0) > 0 else "pole")
    if build == "bench":
        # any bench but a slatted park bench (slab, block, concrete with a wood top): the library's block bench
        return "bench_park" if variant == "park" else "bench_slab"
    if build == "trash_can" and variant == "square":
        return "trash_can_square"
    if build == "tree" and variant == "young":
        return "tree_young"  # a staked sapling: its own models, with stakes and a mulched well as variants
    if build == "tree" and variant == "bare":
        return "tree_bare"  # a leafless tree: its own models
    if build == "planter":
        if variant == "round_pots" and len(dec.get("pot_rgbs") or [0]) > 1:
            return None  # a row of pots: one library pot would be stretched across them
        return {"round_pots": "potted_plant", "box": "planter_box", "": "planter_box", "tapered": "planter_tapered"}.get(variant)
    return {
        "bicycle": "bicycle", "motorcycle": "motorcycle", "scooter": "scooter", "hydrant": "hydrant",
        "trash_can": "trash_can", "wheelie_bin": "wheelie_bin", "sign_pole": "sign_pole", "tree": "tree",
        "bollard": "bollard", "traffic_cone": "traffic_cone", "bike_rack": "bike_rack",
    }.get(build)


# the detail level this build uses (RECORDING2SIM_LOD=low|medium|high); a kind without that level uses its model.glb
LOD = os.environ.get("RECORDING2SIM_LOD", "high")

# thin upright kinds: scaled by their height, not stretched to a footprint box
UPRIGHT = {"pole", "street_lamp", "traffic_light", "sign_pole", "bollard", "hydrant"}

# kinds that stand on a base narrower than what it holds up (a tree's trunk under its crown): their origin is that
# base, where the map points put the object, not their bounding box's center (a crown leaning one way put vf03's
# trunk 0.9 m off its tree well)
STANDS_ON_BASE = {"tree", "tree_bare", "tree_young"}


def base_center(vertices: np.ndarray) -> np.ndarray:
    """The xy center of a model's lowest 5% of its height: where it meets the ground (a tree's trunk)."""
    lo, hi = vertices.min(0), vertices.max(0)
    band = vertices[vertices[:, 2] < lo[2] + 0.05 * (hi[2] - lo[2])]
    return (band[:, :2].min(0) + band[:, :2].max(0)) / 2


def _folders(kind: str) -> list[Path]:
    """The library's folders for a kind: <kind>/ and any numbered variants <kind>_2/, ..., less those retired (meta.json
    "retired": why; kept in the cache for what still references them)."""
    return sorted(p for p in ASSETS.glob(f"{kind}*") if (p / "model.glb").exists() and (p.name == kind or p.name[len(kind):].lstrip("_").isdigit())
                  and not json.loads((p / "meta.json").read_text()).get("retired"))


def _model_usd(folder: Path) -> Path:
    """The model as USD (+Z up, meters): its model_high.usda (library_usd.py), converted from model.glb by the one
    converter (dtk scene_toolkit mesh-to-usd) when an asset has none yet."""
    usd = folder / "model_high.usda"
    if not usd.exists():
        import subprocess

        subprocess.run(["dtk", "scene_toolkit", "mesh-to-usd", str(folder / "model.glb"), str(usd), "--root", "model"], check=True, stdout=subprocess.DEVNULL)
    return usd


def _material_color(material) -> tuple:
    """A UsdPreviewSurface material's color as one rgb: its diffuseColor, or its texture's mean, or its fallback."""
    from pxr import UsdShade

    surface = next((UsdShade.Shader(c) for c in material.GetPrim().GetChildren() if UsdShade.Shader(c).GetIdAttr().Get() == "UsdPreviewSurface"), None)
    diffuse = surface.GetInput("diffuseColor") if surface else None
    if diffuse is None:
        return (160, 160, 160)
    if diffuse.HasConnectedSource():
        source = UsdShade.Shader(diffuse.GetConnectedSource()[0].GetPrim())
        file, fallback = source.GetInput("file"), source.GetInput("fallback")
        if file and file.Get() and file.Get().resolvedPath:
            mean = np.asarray(Image.open(file.Get().resolvedPath).convert("RGB").resize((32, 32)), float).reshape(-1, 3).mean(0)
            return tuple(int(c) for c in mean)
        if fallback and fallback.Get() is not None:
            return tuple(int(c * 255) for c in fallback.Get())
        return (160, 160, 160)
    return tuple(int(np.clip(c, 0, 1) * 255) for c in (diffuse.Get() or (0.6, 0.6, 0.6)))


@functools.lru_cache(maxsize=None)
def _merged(folder: Path, recolor: tuple, named_parts: tuple = ()) -> list:
    """A library model read once per run from its USD as one mesh per material, (mesh colored its material's color,
    painted): for measuring it, its collider and the viewer's copy. painted is True for the body paint, the decision
    field that colors it for a named part (meta.json "parts", e.g. a hydrant's {"cap": "cap_rgb"}), else False."""
    from pxr import Tf, Usd, UsdGeom, UsdShade

    stage = Usd.Stage.Open(str(_model_usd(folder)))
    paint = {Tf.MakeValidIdentifier(n): True for n in recolor}
    paint.update({Tf.MakeValidIdentifier(n): field for n, field in named_parts})
    cache = UsdGeom.XformCache()
    groups = {}
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        points = np.asarray(mesh.GetPointsAttr().Get() or [], float)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get() or [], int)
        if len(points) < 4 or not len(counts):
            continue
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), int)
        # triangle fans for any polygons the converter left
        starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
        faces = np.array([(indices[s], indices[s + k], indices[s + k + 1]) for s, n in zip(starts, counts) for k in range(1, n - 1)], int)
        M = np.asarray(cache.GetLocalToWorldTransform(prim), float)
        material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        name = material.GetPrim().GetName() if material else ""
        key = (name, paint.get(name, False))
        groups.setdefault(key, []).append((points @ M[:3, :3] + M[3, :3], faces, material))
    merged = []
    for (_, painted), pieces in groups.items():
        offsets = np.cumsum([0] + [len(v) for v, _, _ in pieces[:-1]])
        vertices = np.vstack([v for v, _, _ in pieces])
        faces = np.vstack([f + o for (_, f, _), o in zip(pieces, offsets)])
        color = _material_color(pieces[0][2]) if pieces[0][2] else (160, 160, 160)
        visual = trimesh.visual.ColorVisuals(face_colors=np.tile([*color, 255], (len(faces), 1)).astype(np.uint8))
        merged.append((trimesh.Trimesh(vertices, faces, visual=visual, process=False), painted))
    return merged


class LibraryInstance:
    """A library model placed as a reference to its USD (object_models.write_object writes the reference): the matrix
    from the model's frame, the body color, and its hull's points (what placement and overlap checks look at)."""

    def __init__(self, folder: Path, matrix, body_rgb, points, part_rgbs=None, gains=None, variants=None):
        self.library_folder, self.matrix, self.body_rgb, self.vertices = folder, np.asarray(matrix, float), body_rgb, np.asarray(points, float)
        # named parts' colors by the decision field that sets them ({"lid_rgb": (r, g, b)}): primvar lid_color
        self.part_rgbs = dict(part_rgbs or {})
        # linear colors by primvar ({"bark_color": (r, g, b)}): a tree's bark and leaves (tree_colors)
        self.gains = dict(gains or {})
        # the model's own options selected ({"stakes": "wood"}: meta.json "options", its USD's variant sets)
        self.variants = dict(variants or {})

    def copy(self):
        return LibraryInstance(self.library_folder, self.matrix.copy(), self.body_rgb, self.vertices.copy(), self.part_rgbs, self.gains, self.variants)

    def apply_transform(self, T):
        self.matrix = np.asarray(T, float) @ self.matrix
        self.vertices = trimesh.transform_points(self.vertices, T)
        return self

    def apply_translation(self, t):
        T = np.eye(4)
        T[:3, 3] = t
        return self.apply_transform(T)

    @property
    def bounds(self):
        return np.array([self.vertices.min(0), self.vertices.max(0)])

    def viewer_meshes(self) -> list:
        """The model for the viewer's .glb: its meshes placed, each its material's color, the body and named parts
        painted theirs."""
        meta = json.loads((self.library_folder / "meta.json").read_text())
        out = []
        for mesh, painted in _merged(self.library_folder, tuple(meta.get("recolor", [])), tuple(sorted(meta.get("parts", {}).items()))):
            color = self.part_rgbs.get(painted) if isinstance(painted, str) else (self.body_rgb if painted else None)
            visual = trimesh.visual.ColorVisuals(face_colors=np.tile([*color, 255], (len(mesh.faces), 1)).astype(np.uint8)) if color else mesh.visual.copy()
            out.append(trimesh.Trimesh(trimesh.transform_points(mesh.vertices, self.matrix), mesh.faces, visual=visual, process=False))
        return out


def placed_meshes(meta: dict, folder: Path) -> list:
    """An object's geometry in world coordinates, as its USD draws it: its own code-built parts (<folder>/<id>.glb)
    and each library model it references (meta "library": asset + matrix), read once per model from the scene's
    library (<folder>/../library/<asset>), else the asset cache."""
    out = []
    glb = folder / f"{meta['id']}.glb"
    if glb.exists():
        loaded = trimesh.load(glb, force="scene")
        out += [g for g in loaded.dump()] if len(loaded.geometry) else []
    for ref in meta.get("library", []):
        src = folder.parent / "library" / ref["asset"]
        src = src if (src / "meta.json").exists() else ASSETS / ref["asset"]
        m = json.loads((src / "meta.json").read_text())
        M = np.array(ref["matrix"], float)
        for mesh, _ in _merged(src, tuple(m.get("recolor", [])), tuple(sorted((m.get("parts") or {}).items()))):
            out.append(trimesh.Trimesh(trimesh.transform_points(mesh.vertices, M), mesh.faces, process=False))
    return out


def _post(meshes, height: float):
    """A post with an arm or heads overhead as its collider: only the post is solid (the hull of the arm is a wedge
    over the cars and walls beside it). The post is its cross-section at chest height, above any base plate."""
    cut = []
    for z in (0.2, 0.25, 0.3):
        for mesh in meshes:
            section = mesh.section(plane_origin=(0, 0, z * height), plane_normal=(0, 0, 1))
            if section is not None:
                cut.append(section.vertices[:, :2])
    cut = np.vstack(cut)
    lo, hi = cut.min(0), cut.max(0)
    axis, radius = (lo + hi) / 2, max(0.04, float((hi - lo).max()) / 2)
    post = trimesh.creation.cylinder(radius=radius, height=height, sections=12)
    post.apply_translation((*axis, height / 2))
    return post


POSTS = {"pole", "street_lamp", "traffic_light", "sign_pole"}

# kinds that stand taller than their footprint (a bin, a cone, a post): one lying on its side is refused
TALL = {"pole", "street_lamp", "traffic_light", "sign_pole", "bollard", "hydrant", "traffic_cone", "trash_can", "trash_can_square", "wheelie_bin"}


def check_upright(kind: str, size, folder: Path) -> None:
    """Refuse a library model whose box says it is lying down or turned for its kind (the library frame is +Z up,
    front +X): glTF is +Y up, and a model read as if it were +Z up lies on its side, then gets squashed to fit."""
    x, y, z = (float(v) for v in size)
    problem = None
    if kind in TALL and z < 0.9 * max(x, y):
        problem = f"a {kind} wider than tall"
    elif kind.startswith("car_") and not (x >= y and x > z):
        problem = "a car not longest along +X (front +X)"
    elif kind.startswith("car_") and kind not in ("car_van", "car_box_truck") and y < 0.8 * z:
        problem = "a car much taller than wide (on its side?)"
    elif kind.startswith("bench") and z > x:
        problem = "a bench taller than long"
    if problem:
        raise ValueError(f"library model {folder} is lying down or turned: {problem} (box x {x:.2f}, y {y:.2f}, z {z:.2f} m). "
                         f"Library USDs must be +Z up, front +X: convert with `dtk scene_toolkit mesh-to-usd` (glTF is +Y up), never load a library file directly")


def _trunk(vertices, lo, size, scale, height) -> trimesh.Trimesh:
    """A tree's collider: a cylinder as wide as the model's own trunk (its vertices in the lowest tenth, placed at the
    tree's scale), up to the crown. Collision only: the model draws the trunk."""
    band = vertices[vertices[:, 2] < lo[2] + 0.1 * size[2]]
    radius = float((band[:, :2].max(0) - band[:, :2].min(0)).max() * scale[0] / 2) if len(band) else 0.05
    trunk = trimesh.creation.cylinder(radius=max(radius, 0.05), height=min(2.0, height), sections=10)
    trunk.apply_translation((0, 0, min(2.0, height) / 2))
    return trunk


# a library model is scaled (nearly) uniformly, never squashed or stretched to a box: every axis within ANISOTROPY of
# the scale its most reliable dimension gives (REF_AXES), and the model is used only where its proportions on the
# measured axes (FIT_AXES) are within that too (a squat, wide canopy is not the library's tall tree flattened)
# 1.15 is the measurement noise of proportions (anisotropy_check.py): copies of one make in a scene (aic_loop1's 9
# tapered planters, two sizes) differ in log(side / height) by sigma 0.041, and a model may stray 1.96 sigma (95%)
# each way, exp(2 x 1.96 x 0.041) = 1.17; with 14 degrees of freedom sigma is known to about 20%, 1.13-1.22, so 1.15
# stands. A model further out than that is a different shape, not the same one mismeasured.
ANISOTROPY = 1.15
# kinds whose one library model is stretched to the measured box instead (Jeff: a block bench as the library slab bench)
STRETCHED = {"bench_slab"}
# height: a tree's canopy top and a pole's or bin's top are what the lidar sees best; footprint: a car's length and
# width; a staple bike rack's span and height (its thickness is its tube); everything else (benches, planters, boxes) its three sides together
REF_AXES = {"tree": (2,), "tree_bare": (2,), "tree_young": (2,), "pole": (2,), "street_lamp": (2,), "traffic_light": (2,), "sign_pole": (2,), "bollard": (2,),
            "hydrant": (2,), "trash_can": (2,), "trash_can_square": (2,), "wheelie_bin": (2,), "traffic_cone": (2,),
            "potted_plant": (2,), "car": (0, 1), "bike_rack": (0, 2)}
# the axes measured well enough to refuse a model on: a car's height is often its seen lower half, a lamp's arm reach
# and a bin's or cone's footprint are decided, not measured
FIT_AXES = {"car": (0, 1), "pole": (2,), "street_lamp": (2,), "traffic_light": (2,), "sign_pole": (2,), "bollard": (2,),
            "hydrant": (2,), "trash_can": (2,), "trash_can_square": (2,), "wheelie_bin": (2,), "traffic_cone": (2,),
            "potted_plant": (2,)}


def tree_colors(dec: dict, levels: list) -> dict:
    """A tree's bark_color and leaf_color (linear rgb, read at every level: the textured high bark and leaves as their
    detail x it, the flat low level as its color): the model's own mean color moved toward the photographed one,
    gently for the bark (its geometric mean with the photo at 0.4), the leaves mostly in hue (below)."""
    lum = np.array([0.2126, 0.7152, 0.0722])
    out = {}
    bark = next((np.asarray(m["bark_mean_linear"], float) for m in levels if m.get("bark_mean_linear")), None)
    if bark is not None:
        photo = srgb_linear(dec["bark_rgb"]) if dec.get("bark_rgb") else bark
        out["bark_color"] = tuple(float(v) for v in (bark ** 0.6 * np.maximum(photo, 1e-4) ** 0.4).round(4))
    leaf = next((np.asarray(m["leaf_mean_linear"], float) for m in levels if m.get("leaf_mean_linear")), None)
    if leaf is not None:
        color = leaf
        if dec.get("leaf_rgb"):
            # hue mostly the photo's (its chromaticity at 0.7, the texture's at 0.3), luminance mostly the texture's
            # (0.6; the photo's 0.4): a dark night photo moves a bright lime texture toward its green without making
            # it black (obj0160 was near black multiplied; hue alone kept it lime)
            photo = srgb_linear(dec["leaf_rgb"])
            chroma = (photo / max(float(photo @ lum), 1e-4)) ** 0.7 * (leaf / max(float(leaf @ lum), 1e-4)) ** 0.3
            color = chroma / max(float(chroma @ lum), 1e-6) * float(leaf @ lum) ** 0.6 * max(float(photo @ lum), 1e-4) ** 0.4
        out["leaf_color"] = tuple(float(v) for v in np.clip(color, 0, 1).round(4))
    return out


def srgb_linear(rgb) -> np.ndarray:
    c = np.asarray(rgb, float) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _axes(table: dict, kind: str | None) -> tuple:
    kind = kind or ""
    return table.get(kind, table.get("car") if kind.startswith("car") else (0, 1, 2))


# kinds whose code-built model is not this level's look (a cone-and-ball tree, a bare cylinder among library poles):
# with no variant within ANISOTROPY, the best-proportioned one is used, at its own proportions
# (a two-wheeler's or a sign post's lidar box is too thin to judge its proportions by: its library model, never the code-built one)
ALWAYS_LIBRARY = {"bench_park", "bench_slab", "traffic_cone", "tree", "tree_bare", "tree_young", "pole", "bicycle", "motorcycle", "scooter", "sign_pole", "bike_rack"}


def _fit(folder: Path, kind: str | None, dec: dict, measured: np.ndarray):
    """(folder, meta, meshes, vertices, origin, scale, misfit) for this library model at a (nearly) uniform scale;
    misfit = how far (log ratio) its proportions on the measured axes are from the measured ones."""
    # the detail level being built (low -> medium -> high): meta.json "lod" names that level's own generic model
    level = json.loads((folder / "meta.json").read_text()).get("lod", {}).get(LOD)
    if level and (ASSETS / level / "model.glb").exists():
        folder = ASSETS / level
    meta = json.loads((folder / "meta.json").read_text())
    # the model's meshes as its USD has them (+Z up, meters), one per material: what it is measured and fitted by
    meshes = [(m.copy(), painted) for m, painted in _merged(folder, tuple(meta.get("recolor", [])), tuple(sorted(meta.get("parts", {}).items())))]
    everything = np.vstack([m.vertices for m, _ in meshes])
    lo, hi = everything.min(0), everything.max(0)
    size = np.maximum(hi - lo, 1e-6)
    check_upright(kind or "", size, folder)
    center = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    if kind in STANDS_ON_BASE or (kind in POSTS and not meta.get("mounted")):
        # a tree stands on its trunk, a post on its shaft, not on its box's middle (a street light's arm and head
        # reach 2 m out: obj0021's shaft stood 0.5 m off its lidar shaft, in the walked path)
        center[:2] = base_center(everything)
    if kind in STANDS_ON_BASE:
        sink = float((meta.get("bark") or {}).get("sink", 0.0))
        if -(sink + 0.01) <= lo[2] < 0:
            center[2] = 0.0  # its own ground where its base is sunk below it (bark.py): the sunk cm stay under the scene's
        if "ground_z" in meta:
            center[2] = float(meta["ground_z"])  # roots modelled below its ground (meta.json, looked at)
    if meta.get("mounted"):
        # a part hung on something else (signal heads on a street light's pole): its own true size, at the height
        # above the ground it was modelled at, not stretched from the ground to the decided height
        center[2] = 0.0
        return folder, meta, meshes, everything, center, np.ones(3), 0.0
    wanted = measured / size
    if kind in STRETCHED:
        # stretched to the measured box (a block bench is no library bench's proportions)
        return folder, meta, meshes, everything, center, wanted, 0.0
    ref = float(np.exp(np.mean(np.log(wanted[list(_axes(REF_AXES, kind))]))))
    lo_s, hi_s = ref / np.sqrt(ANISOTROPY), ref * np.sqrt(ANISOTROPY)
    fit = wanted[list(_axes(FIT_AXES, kind))]
    if kind in STANDS_ON_BASE:
        # a crown's width against the height, whichever way it is turned: the canopy's diameter
        fit = np.r_[np.sqrt(wanted[0] * wanted[1]), wanted[2]]
        wanted[:2] = np.sqrt(wanted[0] * wanted[1])
    if kind in STANDS_ON_BASE and dec.get("trunk_d"):
        # a tree's trunk as thick as its points say (build_objects.py measures it): the variant whose trunk at this
        # scale is that thick (vf02's sapling had a 43 cm trunk from a stout model scaled to its height)
        # the model's own trunk at 1.3 m (meta trunk_d_1p3_m: a cross-section of its bark, dbh.py), at the same height
        # the scene measures it; else its width at 8-15% of its height (branches and stakes there read wide)
        band = everything[(everything[:, 2] > lo[2] + 0.08 * size[2]) & (everything[:, 2] < lo[2] + 0.15 * size[2])]
        model_trunk = float(meta["trunk_d_1p3_m"]) if meta.get("trunk_d_1p3_m") else (float((band[:, :2].max(0) - band[:, :2].min(0)).max()) if len(band) else 0.0)
        if model_trunk > 1e-3:
            fit = np.r_[fit, float(np.clip(dec["trunk_d"], 0.04, 1.5)) / model_trunk]
    if kind == "pole" and dec.get("radius"):
        # a plain pole's shaft as wide as its points say (build_objects.py measures it): the variant whose shaft at
        # this height is that wide
        band = everything[np.abs(everything[:, 2] - (lo[2] + 0.3 * size[2])) < 0.1 * size[2]]
        model_shaft = float((band[:, :2].max(0) - band[:, :2].min(0)).max()) if len(band) else float(size[:2].min())
        shaft = float(np.clip(2 * dec["radius"], 0.04, 0.6)) / max(model_shaft, 1e-3)
        fit = np.r_[fit, shaft]
        wanted[:2] = shaft
    misfit = float(np.abs(np.log(fit / ref)).max())
    return folder, meta, meshes, everything, center, np.clip(wanted, lo_s, hi_s), misfit


def shrub_parts(radii, center, rgb, seed: int = 0) -> list:
    """A code-built planter's plants as library shrubs (object_models.planter_variant's plants=), in place of a lumpy
    ellipsoid: a shrub variant (seeded) at one uniform scale, as wide as the plant volume's narrow side and no taller
    than it, copies side by side along its long side (every other one turned 90 degrees, so they don't repeat), standing
    4 cm into the soil (planter_plants.py's planters do the same); their leaves the plant color. None in the library:
    the ellipsoid."""
    import object_models as om

    # the shrubs by their kind (shrub_round, shrub_laurel, ...: named for their plant, not numbered variants)
    folders = sorted(f for f in ASSETS.glob("shrub*") if (f / "model.usda").exists()
                     and (lambda m: m.get("kind") == "shrub" and not m.get("retired"))(json.loads((f / "meta.json").read_text())))
    if not folders:
        return om.lumps(radii, center, rgb, seed)
    folder = folders[seed % len(folders)]
    meta = json.loads((folder / "meta.json").read_text())
    everything = np.vstack([m.vertices for m, _ in _merged(folder, tuple(meta.get("recolor", [])), tuple(sorted(meta.get("parts", {}).items())))])
    lo, hi = everything.min(0), everything.max(0)
    size = np.maximum(hi - lo, 1e-6)
    rx, ry, rz = (float(v) for v in radii)
    long_x = rx >= ry
    scale = min(2 * min(rx, ry) / max(size[0], size[1]), 2 * rz / size[2])
    count = max(1, int(round(2 * max(rx, ry) / (scale * max(size[0], size[1])))))
    leaves = {field: tuple(int(c) for c in rgb) for field in (meta.get("parts") or {}).values() if field == "leaf_rgb"}
    base = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    hull = trimesh.PointCloud(everything).convex_hull.vertices
    out = []
    for k in range(count):
        offset = -max(rx, ry) + (k + 0.5) * 2 * max(rx, ry) / count
        at = np.array(center, float) + (np.array([offset, 0, 0]) if long_x else np.array([0, offset, 0]))
        at[2] = center[2] - rz - 0.04
        T = trimesh.transformations.rotation_matrix(np.pi / 2 * (k % 2), (0, 0, 1))
        S = np.diag([scale, scale, scale, 1.0])
        S[:3, 3] = -base * scale
        M = trimesh.transformations.translation_matrix(at) @ T @ S
        out.append((LibraryInstance(folder, M, None, trimesh.transform_points(hull, M), leaves), tuple(int(c) for c in rgb), False))
    return out


def library_parts(dec: dict, length: float, width: float, height: float, rgb, seed: int = 0):
    """The library mesh for this decision as parts (mesh, rgb, collides) in the object frame, or None."""
    kind = kind_for(dec, length)
    folders = _folders(kind) if kind else []
    if kind == "tree" and dec.get("trunk_d"):
        # a street tree whose trunk is a sapling's (vf02's 9 cm under a 5 m crown) is a young tree's model grown tall,
        # not a mature one shrunk: the young models compete on trunk and height like the rest
        folders = folders + _folders("tree_young")
    # a model picked for this object by eye (model_choice.jsonl) wins over the kind's variants
    if dec.get("asset") and (ASSETS / dec["asset"] / "model.glb").exists():
        folders = [ASSETS / dec["asset"]]
    if not folders:
        return None
    # the seeded pick first (or the one chosen by eye), then the kind's other variants: the first whose proportions
    # fit the measured ones takes it; none fitting, the code-built model (sized to the measurements) does
    order = [folders[seed % len(folders)]] + [f for f in folders if f != folders[seed % len(folders)]]
    # a model chosen by eye (model_choice.jsonl) is the object's model: never swapped for another variant (a red
    # Tacoma became the F-150 whose shells show black), only scaled within the cap
    chosen = bool(dec.get("asset") and (ASSETS / dec["asset"] / "model.glb").exists())
    measured = np.array([length, width, height], float)
    if chosen:
        fitted = _fit(order[0], kind, dec, measured)
    else:
        candidates = [_fit(f, kind, dec, measured) for f in order]
        within = [c for c in candidates if c[-1] <= np.log(np.sqrt(ANISOTROPY)) + 1e-9]
        if within:
            fitted = within[0]  # the seeded pick among those that fit: neighbours vary
        elif kind in ALWAYS_LIBRARY:
            fitted = min(candidates, key=lambda c: c[-1])
        else:
            return None
    folder, meta, meshes, everything, center, scale, _ = fitted
    lo, size = everything.min(0), np.maximum(everything.max(0) - everything.min(0), 1e-6)
    S = np.diag([*scale, 1.0])
    S[:3, 3] = -center * scale
    provenance = {"library": folder.name, "source": meta.get("source"), "source_id": meta.get("source_id"), "license": meta.get("license")}
    # named parts (a bin's lid, a hydrant's cap) are colored by their own primvars on the reference, like the body
    # every level takes the same primvars: a part only a lower level has (a planter's low bush, plant_color; a low
    # tree's bark_color) is set too, so selecting that level keeps the object's photographed colors
    levels = [meta] + [json.loads((ASSETS / n / "meta.json").read_text()) for n in (meta.get("lod") or {}).values() if (ASSETS / n / "meta.json").exists()]
    # a planter's plant color is its shrubs' leaves (a planter decision says plant_rgb; a shrub's leaves read leaf_rgb)
    colors = {"leaf_rgb": dec["plant_rgb"], **dec} if dec.get("plant_rgb") and dec.get("build") == "planter" else dec
    part_rgbs = {field: tuple(int(c) for c in colors[field]) for m in levels for field in (m.get("parts") or {}).values() if colors.get(field)}
    # a tree's bark and leaf colors, read at every level (bark.py): not also as named parts
    gains = tree_colors(dec, levels) if kind in STANDS_ON_BASE else {}
    part_rgbs = {k: v for k, v in part_rgbs.items() if k[:-4] + "_color" not in gains}
    if (folder / "model.usda").exists():
        # the model's own USD (library_usd.py), referenced as it ships: placed and scaled, its body paint the rgb
        hull = trimesh.PointCloud(everything).convex_hull
        # the decision's options the model has (a sapling's stakes and mulched well), as its variant selections
        variants = {k: v for k, v in (dec.get("variants") or {}).items() if v in (meta.get("options") or {}).get(k, [])}
        instance = LibraryInstance(folder, S, tuple(int(c) for c in rgb) if meta.get("recolor") else None, trimesh.transform_points(hull.vertices, S), part_rgbs, gains, variants)
        hull.apply_transform(S)
        if dec["build"] == "tree":
            # a tree collides only up to its trunk: the crown is not solid
            return [(instance, tuple(int(c) for c in rgb), False), (_trunk(everything, lo, size, scale, height), (90, 72, 55), "hull_only")], provenance
        if kind in POSTS and not meta.get("mounted"):
            hull = _post([m.copy().apply_transform(S) for m, _ in meshes], height)
        return [(instance, tuple(int(c) for c in rgb), False), (hull, (128, 128, 128), "hull_only")], provenance
    # an asset without its model.usda yet: its meshes in their materials' colors, the paint the object's
    parts = []
    for mesh, painted in meshes:
        mesh.apply_transform(S)
        # a named part (a hydrant's cap) takes its own decision field's color, the body paint the object's
        paint_rgb = tuple(int(c) for c in (dec.get(painted, rgb) if isinstance(painted, str) else rgb))
        color = paint_rgb if painted else tuple(int(c) for c in mesh.visual.face_colors[0, :3])
        parts.append((mesh, color, False))
    # collision: one convex hull of the whole thing (a tree's only up to its trunk: the crown is not solid)
    solid = trimesh.PointCloud(np.vstack([m.vertices for m, _, _ in parts]))
    if dec["build"] == "tree":
        parts.append((_trunk(everything, lo, size, scale, height), (90, 72, 55), "hull_only"))
    elif kind in POSTS and not meta.get("mounted"):
        parts.append((_post([m for m, _, _ in parts], height), (128, 128, 128), "hull_only"))
    else:
        parts.append((solid.convex_hull, (128, 128, 128), "hull_only"))
    return parts, provenance
