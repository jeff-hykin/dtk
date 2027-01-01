"""The low level of detail, and the model of a kind the library had none of, from an existing low-poly asset library
(World Builder's library, Quaternius, Kenney, Poly Pizza, Objaverse's low-poly Sketchfab models): never built from primitives or measured off the high model.
A kind no library has a model of is reported, not built.

Each low is the library model as shipped, its materials flat colors (a textured one split per clearly different color), turned into its high's
frame (its front where the high's meta.json arm_dir/front says, else +X: one frame for every level, which facing.py
turns), its footprint's center on the ground at the origin (+Z up), scaled to the high's size the way library_usd.py fits
a level (uniform, each axis within ANISOTROPY), written to <low>/ (model.glb, its source as downloaded in source.glb,
meta.json "level": "low" with source, url, license, author) and converted by library_usd.py; the high's meta.json "lod"
{"low": ...} names it and its model.usda is rewritten (--lod-only). A model for a kind with no high (a bicycle) is
written to <kind>/ the same way, as that kind's model at every level. Then `scene_ws.py WS model-sync` each (the low
first) puts them in a live scene, and `gen objects` for the zones of a kind that had no model.

usage: python lod_low.py NAME [NAME ...] | --all      (NAME: a key of LOWS or MODELS; a python with pxr and trimesh)
"""

import json
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np
import trimesh

from library import ANISOTROPY, ASSETS, STANDS_ON_BASE, base_center

SCRIPTS = Path(__file__).resolve().parent
WB_LIBRARY = Path.home() / ".dimos" / "apps" / "dim-world-builder" / "assets" / "library"
QUATERNIUS = "https://raw.githubusercontent.com/trebeljahr/quaternius-showcase/HEAD/public/glb/"
# two colors this far apart (CIE76 delta E) are different paints, not one paint's shading: ~2 is just noticeable
DISTINCT = 10.0
OBJAVERSE = "https://huggingface.co/datasets/allenai/objaverse/resolve/main/"
QUATERNIUS_NOTE = "Quaternius (CC0 per its pack page; file from the github.com/trebeljahr/quaternius-showcase mirror)"


def quaternius(path: str, pack_url: str, title: str) -> dict:
    return {"glb": QUATERNIUS + path, "url": pack_url, "library": QUATERNIUS_NOTE, "title": title, "license": "CC0-1.0",
            "author": "Quaternius"}


def poly_pizza(model_id: str, glb: str, title: str, license: str, author: str) -> dict:
    return {"glb": glb, "url": f"https://poly.pizza/m/{model_id}", "library": "Poly Pizza", "title": title, "license": license,
            "author": author}


def objaverse(uid: str, shard: str, title: str, license: str, author: str) -> dict:
    return {"glb": f"{OBJAVERSE}glbs/{shard}/{uid}.glb", "url": f"https://sketchfab.com/3d-models/{uid}",
            "library": "Objaverse (Sketchfab)", "title": title, "license": license, "author": author}


# high asset -> its low: low asset name, the library model (front: the way it faces as shipped, +Z up: a lamp's arm, a
# signal's lenses, a bench's seat, a vehicle's nose, default +X; body: its materials body_color paints; parts: material
# -> the decision field that colors it)
LOWS = {
    "tree_bare": {"low": "tree_bare_lod_low", **quaternius("nature_pack/CommonTree_Dead_1.glb", "https://quaternius.com/packs/ultimatenature.html", "CommonTree_Dead_1"), "bark": ["Wood"]},
    "traffic_light": {"low": "traffic_light_lod_low", **quaternius("street_pack/TrafficLight.glb", "https://quaternius.com/packs/modularstreets.html", "TrafficLight"), "front": [1, 0]},
    "bench_park": {"low": "bench_park_lod_low", **quaternius("medieval_village_pack/Bench_1.glb", "https://quaternius.com/packs/medievalvillage.html", "Bench_1"), "front": [0, 1], "body": ["Wood"]},
    "hydrant": {"low": "hydrant_lod_low", **poly_pizza("DKkMQbEklp", "https://static.poly.pizza/0e892859-5ccd-4f9a-aa56-c7a9adb6f3de.glb", "Fire Hydrant", "CC0-1.0", "Quaternius"), "body": ["Atlas_042"]},
    "litter_can_sf": {"low": "litter_can_sf_lod_low", **quaternius("house_interior_pack/Trashcan_Large.glb", "https://quaternius.com/packs/houseinterior.html", "Trashcan_Large"), "body": ["LightMetal"]},
    "traffic_signal_head": {"low": "traffic_signal_head_lod_low", **poly_pizza("6gOuXOKCD7b", "https://static.poly.pizza/d8ab77f5-8337-4225-9f8e-b6435dcbbc75.glb", "Traffic light", "CC-BY-3.0", "Poly by Google"), "front": [0, -1]},
    # straight shaft, rising arm, cobra head like the high (Quaternius' was a shepherd's crook); the model pole is cut from
    "street_lamp": {"low": "street_lamp_lod_low", **objaverse("17e2bc2ec7de42d08d98e3a6c886a8b2", "000-065", "Street lamp (low poly)", "CC-BY-4.0", "pinokio21"), "front": [-1, 0], "body": ["01_-_Default"]},
    "trash_can_square": {"low": "trash_can_square_lod_low", **poly_pizza("i7HDuYDLkx", "https://static.poly.pizza/2e578103-ce2b-4b31-af0b-af507a52ebc2.glb", "Trashcan Small", "CC0-1.0", "Quaternius"), "body": ["LightMetal"]},
    "bollard": {"low": "bollard_lod_low", **poly_pizza("JSQJ07PFj2", "https://static.poly.pizza/e9ce4d5e-4110-43a6-93ca-9a72ee631b72.glb", "Bollard", "CC-BY-3.0", "J-Toastie"), "body": ["bollard_1", "bollard_3"]},
    "car_box_truck": {"low": "car_box_truck_lod_low", **poly_pizza("41Rsh7ds1om", "https://static.poly.pizza/ea3c177a-296d-438b-bcca-26bfdad66046.glb", "Truck", "CC-BY-3.0", "Poly by Google"), "front": [0, -1], "body": ["Cube_3"]},
    "car_box_truck_2": {"low": "car_box_truck_2_lod_low", **poly_pizza("41Rsh7ds1om", "https://static.poly.pizza/ea3c177a-296d-438b-bcca-26bfdad66046.glb", "Truck", "CC-BY-3.0", "Poly by Google"), "front": [0, -1], "body": ["Cube_3"]},
    "planter_box": {"low": "planter_lod_low_box", **poly_pizza("wn85Xr9lM3", "https://static.poly.pizza/e08a12c0-cd18-4906-8558-a64c07671646.glb", "Planter & Bushes", "CC-BY-3.0", "J-Toastie"), "body": ["wood"], "parts": {"plant": "plant_rgb"}},
    "planter_tapered": {"low": "planter_lod_low_tapered", **poly_pizza("wn85Xr9lM3", "https://static.poly.pizza/e08a12c0-cd18-4906-8558-a64c07671646.glb", "Planter & Bushes", "CC-BY-3.0", "J-Toastie"), "body": ["wood"], "parts": {"plant": "plant_rgb"}},
}
# aic_loop1's staple racks' tube, measured in keyframe 1797564631.170109 (obj0138 at 2.76 m, sharp): the near leg is
# 12 px wide at half contrast; 613 px focal / 2.76 m gives 0.054 m (its 228 px leg against the 0.84 m rack gives 0.044)
BIKE_RACK_TUBE_D = 0.054
# a kind with no model in the cache: the library model is its model at every level
MODELS = {
    "bicycle": poly_pizza("19VoUuA2pcN", "https://static.poly.pizza/6048701b-fa87-426b-9242-c786ca25fa3a.glb", "Bicycle", "CC-BY-3.0", "Poly by Google") | {"body": ["Bike_mat1_1", "Bike_mat1_2", "Bike_mat1_5"]},
    "motorcycle": poly_pizza("1yfyze7uGxS", "https://static.poly.pizza/79a4ebfd-e89c-4bdb-a1ac-fdf6c9adf839.glb", "Motorcycle, Suzuki SV650", "CC-BY-3.0", "Paul Spooner") | {"front": [0, -1], "body": ["Blue"]},
    "bench_slab": poly_pizza("UFhTqUnoUn", "https://static.poly.pizza/ac89c23b-2f78-451f-a80d-3bfd2922046f.glb", "Bench", "CC0-1.0", "Kay Lousberg") | {"body": ["HalloweenBits"]},
    # an inverted-U staple, as aic_loop1's racks are (Poly Pizza's only bike rack is a row of loops on rails)
    "bike_rack": objaverse("47d617c09d244c8e99e55e521bea56b3", "000-072", "Bike Rack #1", "CC-BY-4.0", "aecoviz") | {"body": ["Material_832"], "tube_d": BIKE_RACK_TUBE_D},
    "sign_pole": quaternius("street_pack/Sign_NoParking.glb", "https://quaternius.com/packs/modularstreets.html", "Sign_NoParking") | {"body": ["Pole_002"]},
    "scooter": poly_pizza("aQ_Us04oiz1", "https://static.poly.pizza/6591ba78-bf7c-4ba0-87e2-ff283e466dc3.glb", "Scooter", "CC-BY-3.0", "jeremy") | {"front": [0, 1], "body": ["009688"]},
}


# ---------------------------------------------------------------------- the library model, flat colored
def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def lab(rgb_linear: np.ndarray) -> np.ndarray:
    """CIE L*a*b* (D65) of linear sRGB colors."""
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = np.atleast_2d(rgb_linear) @ M.T / np.array([0.9505, 1.0, 1.089])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.c_[116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])]


def face_colors(mesh) -> np.ndarray:
    """Each face's linear color: its vertex colors, else its material's texture at its centroid times the factor."""
    vis = mesh.visual
    if isinstance(vis, trimesh.visual.ColorVisuals) and vis.kind in ("vertex", "face"):
        return srgb_to_linear(np.asarray(vis.face_colors, float)[:, :3] / 255)
    mat = getattr(vis, "material", None)
    factor, image = np.ones(3), None
    if isinstance(mat, trimesh.visual.material.PBRMaterial):
        if mat.baseColorFactor is not None:
            f = np.asarray(mat.baseColorFactor, float)
            factor = f[:3] / (255 if f.max() > 1 else 1)
        image = mat.baseColorTexture
    elif isinstance(mat, trimesh.visual.material.SimpleMaterial):
        factor, image = srgb_to_linear(np.asarray(mat.diffuse[:3], float) / 255), mat.image
    uv = getattr(vis, "uv", None)
    if image is None or uv is None:
        return np.tile(factor, (len(mesh.faces), 1))
    texel = trimesh.visual.color.uv_to_color(uv[mesh.faces].mean(1), image)[:, :3] / 255
    return srgb_to_linear(texel) * factor


def library_meshes(glb: Path) -> tuple[dict, dict]:
    """material name -> [mesh] (+Z up as the scene has it) and material name -> linear color; a material whose faces
    are several clearly different colors (vertex colors, a palette texture) is split, one material per color."""
    scene = trimesh.load(glb)
    meshes, colors = {}, {}
    for node in scene.graph.nodes_geometry:
        T, g = scene.graph[node]
        mesh = scene.geometry[g].copy()
        mesh.apply_transform(T)
        mesh.vertices = np.c_[mesh.vertices[:, 0], -mesh.vertices[:, 2], mesh.vertices[:, 1]]  # glTF +Y up -> +Z up
        name = (getattr(getattr(mesh.visual, "material", None), "name", None) or g).replace(".", "_").replace(" ", "_")
        rgb = face_colors(mesh)
        # faces whose colors are one paint (within DISTINCT of the group's first) share one material
        lab_faces = lab(rgb)
        groups = np.full(len(rgb), -1)
        while (groups < 0).any():
            seed = np.flatnonzero(groups < 0)[0]
            groups[(groups < 0) & (np.linalg.norm(lab_faces - lab_faces[seed], axis=1) < DISTINCT)] = groups.max() + 1
        for k in range(groups.max() + 1):
            part = mesh.submesh([np.flatnonzero(groups == k)], append=True)
            key = name if groups.max() == 0 else f"{name}_{k + 1}"
            meshes.setdefault(key, []).append(part)
            colors[key] = np.median(rgb[groups == k], 0)
    return meshes, colors


def placed(meshes: dict, turn_deg: float, kind: str, size=None) -> None:
    """Turned (degrees about +Z), its base on the ground at the origin, and (with a high's size) scaled to it as library_usd.py
    fits a level: a tree by its height, else all three sides, each axis within ANISOTROPY of uniform."""
    R = trimesh.transformations.rotation_matrix(np.radians(turn_deg), (0, 0, 1))
    for ms in meshes.values():
        for m in ms:
            m.apply_transform(R)
    allv = np.vstack([m.vertices for ms in meshes.values() for m in ms])
    lo, hi = allv.min(0), allv.max(0)
    base = base_center(allv) if kind in STANDS_ON_BASE else (lo[:2] + hi[:2]) / 2
    scale = np.ones(3)
    if size is not None:
        wanted = np.asarray(size, float) / np.maximum(hi - lo, 1e-9)
        ref = wanted[2] if kind in STANDS_ON_BASE else float(np.exp(np.log(wanted).mean()))
        scale = np.clip(wanted, ref / np.sqrt(ANISOTROPY), ref * np.sqrt(ANISOTROPY))
    for ms in meshes.values():
        for m in ms:
            m.vertices = (m.vertices - [*base, lo[2]]) * scale


def high_parts(meshes: dict, colors: dict, asset: str, covered: set) -> dict:
    """The high's named parts (a hydrant's bonnet, a can's hood) the library model has no material of its own for, so a
    placed object's part color reaches the low too: each smooth-shaded patch of the low whose faces are mostly nearest
    (both in their own unit boxes) that part's material on the high moves to a material named after the part, keeping the library's own color
    as its fallback; returns {material: decision field}."""
    wanted = {m: f for m, f in (json.loads((ASSETS / asset / "meta.json").read_text()).get("parts") or {}).items() if f not in covered}
    if not wanted:
        return {}
    high = trimesh.load(ASSETS / asset / "model.glb")
    verts, faces, field = [], [], []
    for node in high.graph.nodes_geometry:
        T, g = high.graph[node]
        m = high.geometry[g].copy()
        m.apply_transform(T)
        name = getattr(getattr(m.visual, "material", None), "name", None) or g
        faces.append(m.faces + sum(len(v) for v in verts))
        verts.append(np.c_[m.vertices[:, 0], -m.vertices[:, 2], m.vertices[:, 1]])  # glTF +Y up -> +Z up
        field += [wanted.get(name) or wanted.get(name.replace(".", "_").replace(" ", "_"))] * len(m.faces)
    hv = np.vstack(verts)
    hlo, hhi = hv.min(0), hv.max(0)
    high_unit = trimesh.Trimesh((hv - hlo) / np.maximum(hhi - hlo, 1e-9), np.vstack(faces), process=False)
    field = np.array(field, dtype=object)
    lv = np.vstack([m.vertices for ms in meshes.values() for m in ms])
    llo, lhi = lv.min(0), lv.max(0)
    parts = {}
    for key in list(meshes):
        kept = []
        for m in meshes[key]:
            at = field[trimesh.proximity.closest_point(high_unit, (m.triangles_center - llo) / np.maximum(lhi - llo, 1e-9))[2]]
            # each smooth-shaded patch (faces sharing vertices, split where the model has a hard edge) takes its faces' majority part
            patch = trimesh.graph.connected_component_labels(m.face_adjacency, node_count=len(m.faces))
            nearest = np.empty(len(m.faces), dtype=object)
            for k in np.unique(patch):
                votes = list(at[patch == k])
                nearest[patch == k] = max(set(votes), key=votes.count)
            for f in {f for f in nearest if f}:
                part = f[: -len("_rgb")] if f.endswith("_rgb") else f
                meshes.setdefault(part, []).append(m.submesh([np.flatnonzero(nearest == f)], append=True))
                colors.setdefault(part, colors[key])
                parts[part] = f
            rest = np.flatnonzero(nearest == None)  # noqa: E711 (object array: faces no part claims)
            if len(rest):
                kept.append(m if len(rest) == len(m.faces) else m.submesh([rest], append=True))
        if kept:
            meshes[key] = kept
        else:
            del meshes[key]
    return parts


def thickened(meshes: dict, tube_d: float) -> None:
    """A bent-tube model (a staple rack: as thick as its tube) given a tube tube_d across, each surface point moved out
    along its smoothed normal, so the bends and length stay as the library shaped them."""
    allv = np.vstack([m.vertices for ms in meshes.values() for m in ms])
    grow = (tube_d - float((allv.max(0) - allv.min(0)).min())) / 2
    for ms in meshes.values():
        for i, m in enumerate(ms):
            welded = m.copy()
            welded.merge_vertices(merge_tex=True, merge_norm=True)
            # each original vertex takes its welded twin's normal (seams split for UVs would otherwise tear open)
            twin = welded.kdtree.query(m.vertices)[1]
            ms[i] = trimesh.Trimesh(m.vertices + welded.vertex_normals[twin] * grow, m.faces, visual=m.visual, process=False)


def write_glb(meshes: dict, colors: dict, out: Path) -> int:
    """One glTF node per material, flat colored, its name the material's; returns the triangles written."""
    scene = trimesh.Scene()
    tris = 0
    for name, ms in meshes.items():
        m = trimesh.util.concatenate(ms)
        tris += len(m.faces)
        rgb = np.clip(colors.get(name, np.full(3, 0.5)), 0, 1)
        m.visual = trimesh.visual.TextureVisuals(material=trimesh.visual.material.PBRMaterial(
            name=name, baseColorFactor=[*(np.round(np.asarray(rgb) * 255).astype(int)), 255], metallicFactor=0.0, roughnessFactor=0.8))
        m.apply_transform(np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], float))  # +Z up -> glTF +Y up
        scene.add_geometry(m, node_name=name, geom_name=name)
    out.parent.mkdir(parents=True, exist_ok=True)
    scene.export(out)
    return tris


def high_size(asset: str) -> np.ndarray:
    """The high model's box size (+Z up, meters), from its model.glb."""
    b = trimesh.load(ASSETS / asset / "model.glb").bounds
    return np.abs(np.array([b[1][0] - b[0][0], b[1][2] - b[0][2], b[1][1] - b[0][1]]))


def fetch(spec: dict, folder: Path) -> Path:
    """The library file as downloaded (source.glb), once; a World Builder library id is its cooked visual.glb."""
    src = folder / "source.glb"
    meta = folder / "meta.json"
    # a spec naming another library file than the one downloaded (the model was swapped) downloads it again
    swapped = meta.exists() and json.loads(meta.read_text()).get("file") not in (spec.get("glb"), f"World Builder library: {spec.get('wb_id')}")
    if not src.exists() or swapped:
        folder.mkdir(parents=True, exist_ok=True)
        if spec.get("wb_id"):
            src.write_bytes((WB_LIBRARY / spec["wb_id"] / "visual.glb").read_bytes())
        else:
            req = urllib.request.Request(spec["glb"], headers={"User-Agent": "Mozilla/5.0"})
            src.write_bytes(urllib.request.urlopen(req, timeout=60).read())
    return src


def turn_onto_high(spec: dict, extra: dict | None) -> float:
    """Degrees about +Z that put the library model's front (spec "front") where its high's front is (the high's
    meta.json arm_dir or front), else on +X."""
    want = [1, 0]
    if extra and extra.get("lod_of"):
        high = json.loads((ASSETS / extra["lod_of"] / "meta.json").read_text())
        want = high.get("arm_dir") or high.get("front") or want
    have = spec.get("front", [1, 0])
    return float(np.degrees(np.arctan2(want[1], want[0]) - np.arctan2(have[1], have[0])))


def write_model(name: str, spec: dict, kind: str, size=None, extra: dict | None = None) -> int:
    """The library model written to the cache as <name>/ (model.glb, meta.json), converted; returns its triangles."""
    folder = ASSETS / name
    meshes, colors = library_meshes(fetch(spec, folder))
    if spec.get("tube_d"):
        thickened(meshes, spec["tube_d"])
    placed(meshes, turn_onto_high(spec, extra), kind, size)
    taken = high_parts(meshes, colors, extra["lod_of"], set((spec.get("parts") or {}).values())) if extra and extra.get("lod_of") else {}
    tris = write_glb(meshes, colors, folder / "model.glb")
    names = set(meshes)
    body = matching(names, spec.get("body", []))
    parts = {n: f for b, f in (spec.get("parts") or {}).items() for n in matching(names, [b])} | taken
    if extra and extra.get("bark"):
        extra = {**extra, "bark": {**extra["bark"], "material": matching(names, spec.get("bark", []))}, "leaf_materials": []}
    meta = {"kind": name if extra and extra.get("level") else kind, **(extra or {}),
            "source": f"{spec['library']}: {spec['title']}", "url": spec["url"], "file": spec.get("glb") or f"World Builder library: {spec['wb_id']}",
            "license": spec["license"], "author": spec["author"], "recolor": body, "parts": parts,
            "note": f"{spec['title']} as the library ships it ({tris} triangles), its materials flat colors; {len(names)} materials"}
    (folder / "meta.json").write_text(json.dumps(meta, indent=1))
    run_library_usd(folder)
    return tris


def matching(names, wanted) -> list:
    """The written materials that are one of the wanted source materials (a split one: <name>_<k>)."""
    return sorted(n for n in names if any(n == w or n.startswith(w + "_") for w in wanted))


def run_library_usd(*args) -> None:
    subprocess.run([sys.executable, str(SCRIPTS / "library_usd.py"), *map(str, args)], check=True)


def make_low(asset: str) -> tuple[str, int]:
    """The asset's low (a library model) written and named in its meta.json; (low asset, its triangles)."""
    spec = LOWS[asset]
    folder = ASSETS / asset
    meta = json.loads((folder / "meta.json").read_text())
    kind = meta.get("kind") or asset.rstrip("_0123456789")
    low = spec["low"]
    extra = {"level": "low", "lod_of": asset}
    if spec.get("bark") and meta.get("bark"):
        # a tree's trunk: one flat bark_color at this level, its fallback the high bark's mean
        extra["bark"] = {**meta["bark"], "material": [], "flat": True, "fallback": meta.get("bark_mean_linear", [0.1, 0.07, 0.04])}
    if meta.get("mounted"):
        extra["mounted"] = True
    tris = write_model(low, spec, kind, high_size(asset), extra)
    meta["lod"] = {**(meta.get("lod") or {}), "low": low}
    meta.pop("lod_note", None)
    (folder / "meta.json").write_text(json.dumps(meta, indent=1))
    # every high this low is shared by (planter_box_2 shares planter_box's) refits it
    for other in sorted(ASSETS.glob("*/meta.json")):
        if other.parent == folder or (json.loads(other.read_text()).get("lod") or {}).get("low") == low:
            run_library_usd(other.parent, "--lod-only")
    return low, tris


if __name__ == "__main__":
    todo = [*LOWS, *MODELS] if sys.argv[1:] == ["--all"] else sys.argv[1:]
    for a in todo:
        if a in MODELS:
            print(f"{a}: model {MODELS[a]['title']} ({write_model(a, MODELS[a], a)} triangles)")
        else:
            low, tris = make_low(a)
            print(f"{a}: low = {low} ({tris} triangles)")
