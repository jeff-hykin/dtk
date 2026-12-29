"""Generic PBR materials for the ground and walls (ambientCG, CC0), cached once under
~/.cache/recording2sim/materials/<name>/ (color.png, normal.png, roughness.png at 1024 px, meta.json: source, license,
asset, the real-world size one texture repeat covers). The photos only choose WHICH material and its tint; the pixels
come from here, tiled at real scale, never from the photos.

    from materials import material, tinted, write_maps
    m = material("brick")          # downloads on first use
    m["tile_m"]                    # (width, height) in m that one repeat of the texture covers
    write_maps(m, out_dir, tint=(150, 70, 50))   # -> {"color": "brick_96462f.png", "normal": ..., "roughness": ...}

usage (prefetch all + a contact sheet): python materials.py [--sheet out.jpg]
"""

import argparse
import io
import json
from pathlib import Path
import sys
import urllib.request
import zipfile

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "verify"))
from labels import put_label  # noqa: E402

CACHE = Path.home() / ".cache" / "recording2sim" / "materials"
SIDE = 1024
# name: ambientCG asset, metres one repeat covers (w, h), how it was sized, roughness override, extras
CATALOG = {
    "asphalt": {"asset": "Asphalt025C", "tile_m": (3.0, 3.0), "why": "fine-grained dark asphalt, no paint (lanes come from the labels)"},
    "sidewalk": {"asset": "Concrete042A", "tile_m": (3.0, 3.0), "joints_m": 1.5, "contrast": 0.45, "why": "worn grey concrete, its blotches toned down to 45%, scored joints baked in every 1.5 m (SF poured slabs)"},
    "curb": {"asset": "Concrete034", "tile_m": (1.1, 1.1), "why": "smooth light concrete"},
    "brick": {"asset": "Bricks059", "tile_m": (1.05, 1.05), "relief": 0.3, "why": "running-bond red-brown brick, light mortar (as the SF brick in the photos); ambientCG size 1.05 m: 7 bricks across, 14 courses of 7.5 cm"},
    "concrete": {"asset": "Concrete034", "tile_m": (1.1, 1.1), "why": "smooth painted/cast concrete wall; ambientCG size 1.1 m"},
    "stucco": {"asset": "Plaster002", "tile_m": (2.5, 2.5), "why": "smooth painted plaster/stucco (Plaster001 had big trowel swirls)"},
    "rollup": {"asset": "CorrugatedSteel005", "tile_m": (1.5, 1.5), "rotate": True, "relief": 0.6, "why": "corrugated steel, slats turned horizontal like a roll-up door"},
    # objects (scene_looks.py gives these to code-built and flat-colored meshes at medium/high, tinted to their color)
    "painted_metal": {"asset": "Metal055A", "tile_m": (1.0, 1.0), "contrast": 0.6, "why": "brushed steel, tinted: painted poles, boxes, dumpsters, frames"},
    "plastic": {"asset": "Plastic013A", "tile_m": (1.0, 1.0), "why": "matte plastic, tinted: bins, cones, signs, generic parts"},
    "rubber": {"asset": "Rubber004", "tile_m": (0.75, 0.75), "why": "tires, black trim"},
    "wood": {"asset": "Wood051", "tile_m": (1.0, 1.0), "why": "bench slats, planter boxes, wooden parts"},
    "bark": {"asset": "Bark012", "tile_m": (1.0, 1.0), "why": "tree trunks, stakes"},
    "foliage": {"asset": "Moss002", "tile_m": (1.0, 1.0), "why": "dense green clumps (moss read at crown scale): tree crowns, hedges, plants"},
    "glass": {"procedural": "glass", "tile_m": (1.5, 1.5), "roughness": 0.08, "why": "dark glass with a thin frame each 1.5 m (window panes)"},
    "opening": {"procedural": "opening", "tile_m": (2.0, 2.0), "roughness": 0.95, "why": "the dark inside of an opening"},
}


def _get(url: str) -> bytes:
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=120).read()


def _procedural(kind: str) -> dict:
    rng = np.random.default_rng(0)
    if kind == "glass":
        y = np.linspace(0, 1, SIDE)[:, None]
        color = np.dstack([np.full((SIDE, SIDE), v, np.float32) for v in (52, 58, 68)])
        color += (1 - y)[..., None] * np.array([18, 20, 24])  # a faint sky reflection toward the top of each pane
        frame = max(4, SIDE // 40)
        color[:frame], color[-frame:], color[:, :frame], color[:, -frame:] = 70, 70, 70, 70
        rough = np.full((SIDE, SIDE), 0.08 * 255, np.float32)
        rough[:frame], rough[-frame:], rough[:, :frame], rough[:, -frame:] = (0.5 * 255,) * 4
    else:
        color = np.full((SIDE, SIDE, 3), 22, np.float32) + cv2.GaussianBlur(rng.normal(0, 4, (SIDE, SIDE)).astype(np.float32), (0, 0), 3)[..., None]
        rough = np.full((SIDE, SIDE), 0.95 * 255, np.float32)
    normal = np.zeros((SIDE, SIDE, 3), np.float32) + np.array([128, 128, 255])
    return {"color": color.clip(0, 255).astype(np.uint8), "normal": normal.astype(np.uint8), "roughness": rough.clip(0, 255).astype(np.uint8)}


def material(name: str) -> dict:
    """The cached material (downloaded on first use): {"name", "dir", "tile_m", "mean_rgb", ...}."""
    spec = CATALOG[name]
    folder = CACHE / name
    meta_path = folder / "meta.json"
    if not meta_path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        if "procedural" in spec:
            maps = _procedural(spec["procedural"])
            source = {"source": "procedural (materials.py)", "license": "CC0"}
        else:
            zf = zipfile.ZipFile(io.BytesIO(_get(f"https://ambientcg.com/get?file={spec['asset']}_1K-JPG.zip")))
            pick = lambda suffix: next(n for n in zf.namelist() if n.endswith(f"_{suffix}.jpg"))
            read = lambda n, flag: cv2.imdecode(np.frombuffer(zf.read(n), np.uint8), flag)
            maps = {
                "color": cv2.cvtColor(read(pick("Color"), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB),
                "normal": cv2.cvtColor(read(pick("NormalGL"), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB),
                "roughness": read(pick("Roughness"), cv2.IMREAD_GRAYSCALE),
            }
            source = {"source": f"https://ambientcg.com/a/{spec['asset']}", "license": "CC0 1.0 (ambientCG)", "asset": spec["asset"]}
        maps = {k: cv2.resize(v, (SIDE, SIDE), interpolation=cv2.INTER_AREA) for k, v in maps.items()}
        if spec.get("rotate"):
            maps = {k: np.ascontiguousarray(np.rot90(v)) for k, v in maps.items()}
            if maps["normal"].ndim == 3:  # a rotated normal map swaps its x and y
                n = maps["normal"].astype(np.int16)
                maps["normal"] = np.dstack([255 - n[..., 1], n[..., 0], n[..., 2]]).clip(0, 255).astype(np.uint8)
        if spec.get("contrast"):
            c = maps["color"].astype(np.float32)
            mean = c.reshape(-1, 3).mean(0)
            maps["color"] = (mean + (c - mean) * spec["contrast"]).clip(0, 255).astype(np.uint8)
        if spec.get("relief"):
            # MuJoCo draws no normal maps: bake the relief into the color (lit from above-front), so corrugations and
            # mortar joints still read there
            n = maps["normal"].astype(np.float32) / 127.5 - 1
            light = np.array([0.0, 0.5, 0.85]) / np.linalg.norm([0.0, 0.5, 0.85])
            shade = (n @ light).clip(0, 1)
            shade = 1 + spec["relief"] * (shade - shade.mean())
            maps["color"] = (maps["color"].astype(np.float32) * shade[..., None]).clip(0, 255).astype(np.uint8)
        if spec.get("joints_m"):
            # scored joints: a darker 1 cm groove every joints_m across the tile
            per = spec["joints_m"] / spec["tile_m"][0] * SIDE
            groove = max(2, int(round(0.012 / spec["tile_m"][0] * SIDE)))
            c = maps["color"].astype(np.float32)
            for k in np.arange(0, SIDE, per).astype(int):
                c[max(0, k - groove // 2) : k + groove // 2 + 1] *= 0.7
                c[:, max(0, k - groove // 2) : k + groove // 2 + 1] *= 0.7
            maps["color"] = c.clip(0, 255).astype(np.uint8)
        for k, v in maps.items():
            cv2.imwrite(str(folder / f"{k}.png"), cv2.cvtColor(v, cv2.COLOR_RGB2BGR) if v.ndim == 3 else v)
        meta = {"name": name, **source, "tile_m": list(spec["tile_m"]), "why": spec["why"],
                "mean_rgb": [float(x) for x in maps["color"].reshape(-1, 3).mean(0)]}
        meta_path.write_text(json.dumps(meta, indent=1))
    meta = json.loads(meta_path.read_text())
    return {**meta, "dir": folder, "roughness_value": spec.get("roughness")}


def write_maps(m: dict, out: Path, tint=None, strength: float = 0.7) -> dict:
    """Copy a material's maps into `out` (a layer's folder: textures sit beside the layer that names them), its color
    shifted toward `tint` (rgb 0-255; `strength` of the way, per channel, keeping the texture's own variation).
    Returns the file names written."""
    out.mkdir(parents=True, exist_ok=True)
    color = cv2.cvtColor(cv2.imread(str(m["dir"] / "color.png")), cv2.COLOR_BGR2RGB).astype(np.float32)
    tag = m["name"]
    rgb = np.array(m["mean_rgb"], np.float32)
    if tint is not None:
        mean = np.array(m["mean_rgb"], np.float32)
        target = mean + (np.array(tint, np.float32) - mean) * strength
        color = color * (target / np.maximum(mean, 1.0))
        tag += "_" + "".join(f"{int(v):02x}" for v in np.clip(target, 0, 255))
        rgb = np.clip(target, 0, 255)
    names = {"color": f"{tag}.png", "normal": f"mat_{m['name']}_normal.png", "roughness": f"mat_{m['name']}_roughness.png"}
    if not (out / names["color"]).exists():
        cv2.imwrite(str(out / names["color"]), cv2.cvtColor(color.clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    for k in ("normal", "roughness"):
        if not (out / names[k]).exists():
            (out / names[k]).write_bytes((m["dir"] / f"{k}.png").read_bytes())
    names["rgb"] = [float(v) for v in rgb]  # the texture's average color after the tint: the low level's flat color
    return names


# color maps keep the default color space ("auto"), as the photo textures did: MuJoCo then uses their bytes as they are
# (an explicit "sRGB" made it decode them to linear, and the classic renderer showed them twice as dark)
RAW = '                token inputs:sourceColorSpace = "raw"\n'


DETAIL = CACHE / "detail"  # one shared texture set per material, referenced by every layer that uses it


def srgb_to_linear(rgb) -> tuple:
    """An sRGB color (0-255) as the linear tint a shared detail texture is multiplied by."""
    return tuple(((c / 255 + 0.055) / 1.055) ** 2.4 if c / 255 > 0.04045 else c / 255 / 12.92 for c in rgb)


def shared_maps(name: str, beside: Path | None = None) -> dict:
    """The material's shared texture set, made once into the asset cache (materials/detail/<name>_*.png) and
    referenced by absolute path, never copied: its color as detail (luma at mean 0.85, so detail x tint is about the
    tint), its normal and roughness maps. Per-surface color is a tint primvar multiplied in (`tinted_material`), not
    a re-tinted copy of the texture per color (write_maps' copies made one dock layer 153 MB). beside: the folder of
    the layer that will name them: the set is cloned there and named relative (a served scene names no file outside
    its folder), else the cache's absolute paths."""
    m = material(name)
    DETAIL.mkdir(parents=True, exist_ok=True)
    files = {k: DETAIL / f"{name}_{k}.png" for k in ("detail", "normal", "roughness")}
    # written once, each file atomically (a temp file renamed over it): live layers reference these paths while other
    # agents render, so a half-written or missing file breaks their render; never delete one a layer references
    import os

    for k in ("normal", "roughness"):
        if not files[k].exists():
            tmp = files[k].with_name(f".{files[k].name}.{os.getpid()}.tmp")
            tmp.write_bytes((m["dir"] / f"{k}.png").read_bytes())
            os.replace(tmp, files[k])
    if not files["detail"].exists():
        color = cv2.cvtColor(cv2.imread(str(m["dir"] / "color.png")), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        luma = color @ np.array([0.299, 0.587, 0.114], np.float32)
        detail = np.clip(luma / max(float(luma.mean()), 1e-3) * 0.85, 0, 1)
        # RGB, color space left to the reader (declared raw, the camera took the bytes as linear: near white)
        tmp = files["detail"].with_name(f".{files['detail'].stem}.{os.getpid()}.tmp.png")
        cv2.imwrite(str(tmp), cv2.cvtColor((detail * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR))
        os.replace(tmp, files["detail"])
    files = {k: str(v) for k, v in files.items()}
    if beside is not None:
        # a served scene carries every file it names: the set cloned (APFS, no extra disk) into <beside>/shared_maps/,
        # once per folder, and named relative to it (a layer in that folder writes "shared_maps/<file>")
        import shutil
        import subprocess

        folder = Path(beside) / "shared_maps"
        folder.mkdir(parents=True, exist_ok=True)
        for k, src in list(files.items()):
            dst = folder / Path(src).name
            # re-cloned when the cache's file is newer (a material set re-made: surface_sets.py --wear)
            if not dst.exists() or Path(src).stat().st_mtime > dst.stat().st_mtime:
                tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
                if subprocess.run(["cp", "-c", src, str(tmp)]).returncode:
                    shutil.copy2(src, tmp)
                os.replace(tmp, dst)
            files[k] = f"shared_maps/{dst.name}"
    return {**files, "tile_m": m["tile_m"], "roughness_value": m.get("roughness_value")}


def tinted_material(prim_path: str, name: str, look: str, primvar: str = "tint", fallback=(0.5, 0.5, 0.5), beside: Path | None = None) -> str:
    """Looks/<name> (the shared texture of `look`, times the mesh's `primvar` color through the texture's scale) and
    Looks/<name>_flat (that color alone, the `low` level). Bind the meshes through lod_variants; each mesh sets
    `color3f primvars:<primvar>` = srgb_to_linear(its color). beside: the layer's folder (see shared_maps)."""
    maps = shared_maps(look, beside)
    p = f"{prim_path}/{name}"
    fb = "({:.4f}, {:.4f}, {:.4f})".format(*fallback)
    rough = (f"float inputs:roughness = {maps['roughness_value']}" if maps.get("roughness_value") is not None
             else f"float inputs:roughness.connect = <{p}/roughness.outputs:r>")
    tex = lambda key, file, extra, out_type: f"""            def Shader "{key}"
            {{
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @{file}@
{extra}                token inputs:wrapS = "repeat"
                token inputs:wrapT = "repeat"
                float2 inputs:st.connect = <{p}/uv.outputs:result>
                {out_type}
            }}
"""
    reader = lambda path: f"""            def Shader "tint"
            {{
                uniform token info:id = "UsdPrimvarReader_float3"
                string inputs:varname = "{primvar}"
                float3 inputs:fallback = {fb}
                float3 outputs:result
            }}
"""
    return f"""        def Material "{name}"
        {{
            token outputs:surface.connect = <{p}/surface.outputs:surface>
            def Shader "surface"
            {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor.connect = <{p}/color.outputs:rgb>
                normal3f inputs:normal.connect = <{p}/normal.outputs:rgb>
                {rough}
                float inputs:metallic = 0
                token outputs:surface
            }}
{reader(p)}{tex("color", maps["detail"], f"                float4 inputs:scale.connect = <{p}/tint.outputs:result>" + chr(10), "float3 outputs:rgb")}{tex("normal", maps["normal"], RAW + "                float4 inputs:scale = (2, 2, 2, 1)" + chr(10) + "                float4 inputs:bias = (-1, -1, -1, 0)" + chr(10), "float3 outputs:rgb")}{tex("roughness", maps["roughness"], RAW, "float outputs:r")}            def Shader "uv"
            {{
                uniform token info:id = "UsdPrimvarReader_float2"
                string inputs:varname = "st"
                float2 outputs:result
            }}
        }}
        def Material "{name}_flat"
        {{
            token outputs:surface.connect = <{p}_flat/surface.outputs:surface>
            def Shader "surface"
            {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor.connect = <{p}_flat/tint.outputs:result>
                float inputs:roughness = 0.9
                token outputs:surface
            }}
{reader(p + "_flat")}        }}
"""


def tint_target(name: str, tint=None, strength: float = 0.7) -> tuple:
    """The color (sRGB 0-255) a surface of material `name` shows when tinted toward `tint`: `strength` of the way
    from the material's own mean, as write_maps tinted its copies; no tint = the mean."""
    mean = np.array(material(name)["mean_rgb"], np.float32)
    target = mean if tint is None else mean + (np.array(tint, np.float32) - mean) * strength
    return tuple(float(v) for v in np.clip(target, 0, 255))


def tinted_look(prim_path: str, name: str, look: str, tint=None, strength: float = 0.7, beside: Path | None = None) -> tuple[str, tuple]:
    """tinted_material with the color in the material itself (its tint reader's fallback; primvars:looks_tint, which
    no mesh sets): for a layer that binds one material per color and authors no per-mesh tint. Returns the material
    text (Looks/<name> textured, Looks/<name>_flat for `low`) and the target color."""
    target = tint_target(look, tint, strength)
    return tinted_material(prim_path, name, look, primvar="looks_tint", fallback=srgb_to_linear(target), beside=beside), target


def usd_material(prim_path: str, name: str, maps: dict, roughness: float | None = None, metallic: float = 0.0) -> str:
    """A UsdPreviewSurface material reading color, normal and roughness textures through primvars:st (the st are in
    texture repeats already, so wrap = repeat tiles them)."""
    p = f"{prim_path}/{name}"
    tex = lambda key, file, out_type, space: f"""            def Shader "{key}"
            {{
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @{file}@
{space}                token inputs:wrapS = "repeat"
                token inputs:wrapT = "repeat"
                float2 inputs:st.connect = <{p}/uv.outputs:result>
                {out_type}
            }}
"""
    rough_in = (f"float inputs:roughness = {roughness}" if roughness is not None
                else f"float inputs:roughness.connect = <{p}/roughness.outputs:r>")
    return f"""        def Material "{name}"
        {{
            token outputs:surface.connect = <{p}/surface.outputs:surface>
            def Shader "surface"
            {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor.connect = <{p}/color.outputs:rgb>
                normal3f inputs:normal.connect = <{p}/normal.outputs:rgb>
                {rough_in}
                float inputs:metallic = {metallic}
                token outputs:surface
            }}
{tex("color", maps["color"], "float3 outputs:rgb", "")}{tex("normal", maps["normal"], "float4 inputs:scale = (2, 2, 2, 1)\n                float4 inputs:bias = (-1, -1, -1, 0)\n                float3 outputs:rgb", RAW)}{tex("roughness", maps["roughness"], "float outputs:r", RAW)}            def Shader "uv"
            {{
                uniform token info:id = "UsdPrimvarReader_float2"
                string inputs:varname = "st"
                float2 outputs:result
            }}
        }}
"""


def flat_material(prim_path: str, name: str, rgb, roughness: float = 0.85) -> str:
    """A UsdPreviewSurface material of one flat color (rgb 0-255), no texture: the `low` level's look."""
    p = f"{prim_path}/{name}"
    r, g, b = (float(v) / 255 for v in rgb)
    return f"""        def Material "{name}"
        {{
            token outputs:surface.connect = <{p}/surface.outputs:surface>
            def Shader "surface"
            {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = ({r:.4f}, {g:.4f}, {b:.4f})
                float inputs:roughness = {roughness}
                token outputs:surface
            }}
        }}
"""


def lod_variants(root: str, bindings: list) -> tuple[str, str]:
    """The `lod` variant set of a ground or facade layer: (prim metadata, variantSet block) for the root prim `root`.
    bindings = [(mesh path under the root, e.g. "visuals/wall", textured material path, flat material path)]. The
    meshes carry no binding of their own (a local opinion would beat the variant's): `low` binds the flat colors,
    `medium` and `high` the PBR materials. assemble_scene.py picks one level for every prim (RECORDING2SIM_LOD)."""

    def overs(which: int) -> str:
        tree: dict = {}
        for path, textured, flat in bindings:
            node = tree
            for part in path.split("/"):
                node = node.setdefault(part, {})
            node["__binding__"] = (textured, flat)[which]
        def emit(node, depth):
            text = ""
            for key, child in node.items():
                if key == "__binding__":
                    continue
                pad = "    " * depth
                text += f'{pad}over "{key}"\n{pad}{{\n'
                if "__binding__" in child:
                    text += f"{pad}    rel material:binding = <{child['__binding__']}>\n"
                text += emit(child, depth + 1) + f"{pad}}}\n"
            return text
        return emit(tree, 4)

    meta = '    variants = {\n        string lod = "high"\n    }\n    prepend variantSets = "lod"\n'
    block = f"""    variantSet "lod" = {{
        "low" {{
{overs(1)}        }}
        "medium" {{
{overs(0)}        }}
        "high" {{
{overs(0)}        }}
    }}
"""
    return meta, block


def gltf_material(m: dict, out: Path, tint=None, roughness: float | None = None, strength: float = 0.7):
    """A trimesh PBRMaterial with the tinted color and the normal map (the viewer's glTF, which embeds them): tinted
    in memory, nothing written to `out` (kept for callers)."""
    import trimesh
    from PIL import Image

    color = cv2.cvtColor(cv2.imread(str(m["dir"] / "color.png")), cv2.COLOR_BGR2RGB).astype(np.float32)
    mean = np.array(m["mean_rgb"], np.float32)
    color *= np.array(tint_target(m["name"], tint, strength), np.float32) / np.maximum(mean, 1.0)
    return trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(color.clip(0, 255).astype(np.uint8)),
        normalTexture=Image.open(m["dir"] / "normal.png").convert("RGB"),
        roughnessFactor=roughness if roughness is not None else 0.85,
        metallicFactor=0.0,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sheet", type=Path, help="write a contact sheet of every material (color maps) here")
    args = parser.parse_args()
    tiles = []
    for name in CATALOG:
        m = material(name)
        print(f"{name:10s} {m.get('asset', 'procedural'):20s} {m['tile_m']} m  mean rgb {[round(v) for v in m['mean_rgb']]}")
        img = cv2.resize(cv2.imread(str(m["dir"] / "color.png")), (300, 300))
        img = put_label(img, f"{name} {m['tile_m'][0]} m", (6, 8), size=18, color=(255, 80, 80))
        tiles.append(img)
    if args.sheet:
        while len(tiles) % 5:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(args.sheet), np.vstack([np.hstack(tiles[i : i + 5]) for i in range(0, len(tiles), 5)]))
