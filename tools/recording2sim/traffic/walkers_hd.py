"""People who walk, realistic: Microsoft Rocketbox avatars (MIT licence; rigged, photo-textured, ~7.5k triangles) as
traffic looks in rigid parts on hinges, the same walk format walkers.py writes (the Quaternius walkers' docstring has
the dimos:walk:* attributes), with three levels of detail for the renderers.

The renderers (usdcam, World Builder) draw rigid bodies, so each avatar is posed standing (its idle clip's first frame)
and cut into the torso and the upper and lower legs and arms, a triangle to the part whose bones weigh on it most
(walkers_hd_blender.py, run in Blender). Its walk is Rocketbox's own neutral walk clip (male or female), per part.

Every part is a model of its own (parts/<part>.usda) with a `lod` variant set, so a hinged limb switches level with its
body (usdcam draws a prim with a `lod` variant set a level coarser each time it halves on screen):
    high  the avatar's own mesh (~7-9k triangles), its 2048 px colour and normal maps as they come
    mid   decimated to MID_TRIS, 1024 px colour and normal maps
    low   decimated to LOW_TRIS, 256 px colour only
Colour maps are JPEG at quality 95 with full-resolution chroma (4:4:4). Subdividing the mesh for a denser high level
made it no sharper: it smeared the UVs and the hair cards, so the high level is the source mesh.
Hair cards (the avatar's opacity material) are drawn opaque, as usdcam has no alpha cutout: their colour is bled into
the transparent texels and a card that is mostly transparent is left out.

Written to ~/.cache/recording2sim/assets/walker_rb_<avatar>/ (model.usda, parts/, textures/, meta.json, LICENSE.md,
check.png); `scene_ws.py WS model-sync walker_rb_<avatar>` (lease model:<asset>) puts each in live/library, and
traffic_layer.py takes the most detailed walkers the library has as the people looks.

usage: python walkers_hd.py [AVATAR ...]    (the dimos venv's python: numpy, pxr, cv2, PIL; `blender` on PATH)
"""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

SCRIPTS = Path(__file__).resolve().parent
ASSETS = Path.home() / ".cache" / "recording2sim" / "assets"
SOURCES = Path.home() / ".cache" / "recording2sim" / "sources" / "rocketbox"
REPO = "microsoft/Microsoft-Rocketbox"
RAW = f"https://raw.githubusercontent.com/{REPO}/master/Assets"
# avatar: (folder under Assets/Avatars, idle clip, walk clip, what they wear)
AVATARS = {
    "Business_Female_01": ("Professions", "f", "dark suit"),
    "Business_Male_02": ("Professions", "m", "navy suit and tie"),
    "Female_Adult_01": ("Adults", "f", "pink top, jeans"),
    "Female_Adult_04": ("Adults", "f", "leather jacket, khakis"),
    "Female_Adult_13": ("Adults", "f", "grey top, jeans"),
    "Female_Adult_17": ("Adults", "f", "green t-shirt, light jeans"),
    "Male_Adult_03": ("Adults", "m", "grey jacket, older man"),
    "Male_Adult_04": ("Adults", "m", "black jacket, blue shirt"),
    "Male_Adult_06": ("Adults", "m", "red sweater, jeans"),
    "Male_Adult_12": ("Adults", "m", "denim jacket, jeans"),
}
# the walk: Rocketbox's fast walk (~1.5 m/s at its own pace, as the traffic's people walk 1.1-1.5 m/s; its neutral walk,
# ~1.0 m/s, had them stepping 15-50% faster than it with a short stride)
CLIPS = {"f": ("f_idle_neutral_01", "static", "f_walk_fast_01", "xy"),
         "m": ("m_idle_neutral_01", "static", "m_walk_fast_01", "xy")}
MID_TRIS, LOW_TRIS = 4000, 1500
# texture size per level (the sources are 2048 px)
SIZES = {"high": 2048, "mid": 1024, "low": 256}
# the colour maps' grade, per level after resizing (normal maps untouched): contrast and saturation (1 = as scanned),
# and an unsharp mask (radius in px of a 2048 map, scaled with the map; amount in %); Rocketbox's scans are flat-lit
GRADE = {"contrast": 1.25, "saturation": 1.15, "sharpen_radius": 2.0, "sharpen_amount": 100}  # "medium" of mild/medium/strong tried
LEVELS = ("high", "mid", "low")
# a hair card is kept when at least this share of it is opaque (sampled at 7 points)
CARD_KEEP = 0.35
HEIGHT_RANGE = (1.55, 1.9)


def fetch(url: str, path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        tmp.write_bytes(urllib.request.urlopen(url.replace(" ", "%20"), timeout=120).read())
        tmp.rename(path)
    return path


def sources(avatar: str) -> tuple[Path, Path, Path, Path]:
    group, sex, _ = AVATARS[avatar]
    base = SOURCES / avatar
    fbx = fetch(f"{RAW}/Avatars/{group}/{avatar}/Export/{avatar}.fbx", base / f"{avatar}.fbx")
    listing = json.loads(urllib.request.urlopen(f"https://api.github.com/repos/{REPO}/contents/Assets/Avatars/{group}/{avatar}/Textures", timeout=60).read()) \
        if not (base / "textures.json").exists() else json.loads((base / "textures.json").read_text())
    (base / "textures.json").write_text(json.dumps(listing))
    for item in listing:
        if item["name"].lower().endswith((".tga", ".png", ".jpg")) and "specular" not in item["name"]:
            fetch(item["download_url"], base / "Textures" / item["name"])
    idle, idle_kind, walk, walk_kind = CLIPS[sex]
    clips = SOURCES / "animations"
    idle_fbx = fetch(f"{RAW}/Animations/all_animations_max_motextr_{idle_kind}/{idle}.max.fbx", clips / f"{idle}_{idle_kind}.fbx")
    walk_fbx = fetch(f"{RAW}/Animations/all_animations_max_motextr_{walk_kind}/{walk}.max.fbx", clips / f"{walk}_{walk_kind}.fbx")
    return fbx, idle_fbx, walk_fbx, base / "Textures"


def bleed(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """``rgb`` with its transparent texels given the colour of the opaque ones around them (a card drawn opaque)."""
    a = alpha.astype(np.float32)[..., None] / 255.0
    base = rgb.astype(np.float32)
    fill, have = np.zeros_like(base), np.zeros(a.shape, bool)
    for sigma in (3, 12, 48, 160):  # the nearest opaque colour: the narrowest blur that reaches the texel
        num = cv2.GaussianBlur(base * a, (0, 0), sigma)
        den = cv2.GaussianBlur(a, (0, 0), sigma)[..., None]
        ok = (den > 0.05) & ~have
        fill = np.where(ok, num / (den + 1e-6), fill)
        have |= ok
    fill = np.where(have, fill, (base * a).sum((0, 1)) / max(float(a.sum()), 1e-6))
    return np.clip(a * base + (1 - a) * fill, 0, 255).astype(np.uint8)


def textures(material_textures: list[str], tex_dir: Path, out: Path, key: str) -> tuple[dict, np.ndarray | None]:
    """One material's maps written to ``out``, per level (SIZES; normal maps at high and mid); its alpha if a card."""
    color = next((t for t in material_textures if "_color" in t), None)
    normal = next((t for t in material_textures if "_normal" in t), None)
    files, alpha = {}, None
    if color and (tex_dir / color).exists():
        im = Image.open(tex_dir / color)
        rgb = np.array(im.convert("RGB"))
        if im.mode == "RGBA" and "opacity" in color:
            alpha = np.array(im.split()[3])
            rgb = bleed(rgb, alpha)
        for lv, size in SIZES.items():
            name = f"{key}_color_{lv}.jpg"
            grade(Image.fromarray(rgb).resize((size, size), Image.LANCZOS), size).save(out / name, quality=95, subsampling=0)
            files[f"color_{lv}"] = name
    if normal and (tex_dir / normal).exists():
        n = Image.open(tex_dir / normal).convert("RGB")
        for lv in ("high", "mid"):
            n.resize((SIZES[lv], SIZES[lv]), Image.LANCZOS).save(out / f"{key}_normal_{lv}.png")
            files[f"normal_{lv}"] = f"{key}_normal_{lv}.png"
    return files, alpha


def grade(im: Image.Image, size: int) -> Image.Image:
    """A colour map with GRADE applied."""
    im = ImageEnhance.Color(ImageEnhance.Contrast(im).enhance(GRADE["contrast"])).enhance(GRADE["saturation"])
    radius = GRADE["sharpen_radius"] * size / 2048
    if GRADE["sharpen_amount"] and radius >= 0.3:
        im = im.filter(ImageFilter.UnsharpMask(radius=radius, percent=int(GRADE["sharpen_amount"]), threshold=2))
    return im


def card_coverage(uv: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Per triangle (uv: (T, 3, 2)), the share of 7 sample points whose texel is opaque."""
    bary = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1 / 3] * 3, [.5, .5, 0], [0, .5, .5], [.5, 0, .5]])
    pts = np.einsum("sk,tkd->tsd", bary, uv)
    h, w = alpha.shape
    x = np.clip((pts[..., 0] % 1.0) * w, 0, w - 1).astype(int)
    y = np.clip((1 - pts[..., 1] % 1.0) * h, 0, h - 1).astype(int)
    return (alpha[y, x] > 127).mean(1)


def weld(points, normals, uv):
    """Corner arrays (T, 3, k) as indexed vertices: (points, normals, st, indices)."""
    rows = np.concatenate([points.reshape(-1, 3), normals.reshape(-1, 3), uv.reshape(-1, 2)], 1)
    keys = np.round(rows, 5)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    r = rows[first]
    return r[:, :3], r[:, 3:6], r[:, 6:8], inverse.reshape(-1)


def _vecs(a) -> str:
    return ", ".join("(" + ", ".join(f"{v:.5g}" for v in row) + ")" for row in np.asarray(a))


def _material(name: str, files: dict, lv: str) -> list[str]:
    path = f"/part/Looks/{name}"
    lines = [f'        def Material "{name}"', "        {",
             f"            token outputs:surface.connect = <{path}/surface.outputs:surface>",
             '            def Shader "surface"', "            {", '                uniform token info:id = "UsdPreviewSurface"',
             "                float inputs:roughness = 0.75", "                float inputs:metallic = 0"]
    if f"color_{lv}" in files:
        lines.append(f"                color3f inputs:diffuseColor.connect = <{path}/color.outputs:rgb>")
    if f"normal_{lv}" in files:
        lines.append(f"                normal3f inputs:normal.connect = <{path}/normal.outputs:rgb>")
    lines += ["                token outputs:surface", "            }",
              '            def Shader "st"', "            {", '                uniform token info:id = "UsdPrimvarReader_float2"',
              '                string inputs:varname = "st"', "                float2 outputs:result", "            }"]
    if f"color_{lv}" in files:
        lines += ['            def Shader "color"', "            {", '                uniform token info:id = "UsdUVTexture"',
                  f'                asset inputs:file = @../textures/{files[f"color_{lv}"]}@',
                  f"                float2 inputs:st.connect = <{path}/st.outputs:result>",
                  '                token inputs:sourceColorSpace = "sRGB"', '                token inputs:wrapS = "repeat"',
                  '                token inputs:wrapT = "repeat"', "                float3 outputs:rgb", "            }"]
    if f"normal_{lv}" in files:
        lines += ['            def Shader "normal"', "            {", '                uniform token info:id = "UsdUVTexture"',
                  f'                asset inputs:file = @../textures/{files[f"normal_{lv}"]}@',
                  f"                float2 inputs:st.connect = <{path}/st.outputs:result>",
                  '                token inputs:sourceColorSpace = "raw"', "                float4 inputs:scale = (2, 2, 2, 1)",
                  "                float4 inputs:bias = (-1, -1, -1, 0)", "                float3 outputs:rgb", "            }"]
    return lines + ["        }"]


def write_part(path: Path, part: str, meshes: dict, mat_names: list[str], mat_files: list[dict], title: str, extent) -> None:
    """parts/<part>.usda: the part's materials, and its meshes per level in a `lod` variant set (high selected). Its
    extentsHint is the whole body's, so every part of a person changes level together (usdcam sizes a lod prim by it)."""
    lines = ["#usda 1.0", "(", '    defaultPrim = "part"', "    metersPerUnit = 1", '    upAxis = "Z"',
             f'    doc = "{title}: the {part}, three levels of detail (walkers_hd.py)"', ")", "",
             'def Xform "part" (', '    kind = "component"', '    variants = {', '        string lod = "high"', "    }",
             '    prepend variantSets = "lod"', ")", "{", f"    float3[] extentsHint = [{_vecs(extent)}]",
             '    def Scope "Looks"', "    {"]
    for m, files in zip(mat_names, mat_files, strict=True):
        lines += [x for lv in LEVELS for x in _material(f"{m}_{lv}", files, lv)]
    lines += ["    }", '    variantSet "lod" = {']
    for lv in LEVELS:
        lines += [f'        "{lv}" {{']
        for k, (pts, nrm, st, idx) in enumerate(meshes.get(lv, [])):
            m = f"{mat_names[k]}_{lv}"
            if len(idx) == 0:
                continue
            lo, hi = pts.min(0), pts.max(0)
            lines += [f'            def Mesh "{mat_names[k]}"', "            (", '                prepend apiSchemas = ["MaterialBindingAPI"]', "            )", "            {",
                      f"                float3[] extent = [{_vecs([lo, hi])}]",
                      f"                int[] faceVertexCounts = [{', '.join(['3'] * (len(idx) // 3))}]",
                      f"                int[] faceVertexIndices = [{', '.join(map(str, idx))}]",
                      f"                rel material:binding = </part/Looks/{m}>",
                      f"                point3f[] points = [{_vecs(pts)}]",
                      f'                normal3f[] normals = [{_vecs(nrm)}] (', '                    interpolation = "vertex"', "                )",
                      f'                texCoord2f[] primvars:st = [{_vecs(st)}] (', '                    interpolation = "vertex"', "                )",
                      '                uniform token subdivisionScheme = "none"', "            }"]
        lines += ["        }"]
    lines += ["    }", "}", ""]
    path.write_text("\n".join(lines))


def write_model(path: Path, d, title: str) -> None:
    parts = [str(p) for p in d["parts"]]
    lines = ["#usda 1.0", "(", '    defaultPrim = "model"', "    metersPerUnit = 1", '    upAxis = "Z"',
             f'    doc = "{title} (Microsoft Rocketbox, MIT) in rigid parts with its walk cycle, each part with high/mid/low levels of detail (recording2sim_traffic walkers_hd.py)"',
             ")", "", 'def Xform "model" (', '    kind = "component"', ")", "{",
             f"    custom token[] dimos:walk:parts = [{', '.join(json.dumps(p) for p in parts)}]",
             f"    custom token[] dimos:walk:parents = [{', '.join(json.dumps(str(p)) for p in d['parents'])}]",
             f"    custom point3f[] dimos:walk:pivots = [{_vecs(d['pivots'])}]",
             f"    custom float[] dimos:walk:angles = [{', '.join(f'{v:.5g}' for v in np.asarray(d['angles']).ravel())}]",
             f"    custom float dimos:walk:stride = {float(d['stride']):.4f}",
             f"    custom float dimos:walk:seconds = {float(d['seconds']):.4f}"]
    for part in ["torso"] + parts:
        lines += [f'    def Xform "{part}" (', f"        prepend references = @parts/{part}.usda@", "    )", "    {", "    }"]
    lines += ["}", ""]
    path.write_text("\n".join(lines))


def posed(points_by_part: dict, d, row) -> list:
    """Each part's corner points with walk row ``row`` applied (None: standing), for the check image."""
    parts, parents = [str(p) for p in d["parts"]], [str(p) for p in d["parents"]]
    world = {"torso": np.eye(4)}
    for k, p in enumerate(parts):
        a = 0.0 if row is None else row[k]
        c, s = np.cos(a), np.sin(a)
        r, t, ti = np.eye(4), np.eye(4), np.eye(4)
        r[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
        t[:3, 3], ti[:3, 3] = d["pivots"][k], -d["pivots"][k]
        world[p] = world[parents[k]] @ t @ r @ ti
    return [(world[p][:3, :3] @ pts.reshape(-1, 3).T).T.reshape(-1, 3, 3) + world[p][:3, 3] for p, pts in points_by_part.items()]


def check(path: Path, d, keep: dict) -> None:
    """The three levels standing from the front, then 6 walk frames of the high level from the side."""
    names = [str(n) for n in d["names"]]
    by_level = {lv: {n: d[f"{lv}_points"][keep[lv] & (d[f"{lv}_part"] == i)] for i, n in enumerate(names)} for lv in LEVELS}
    frames = len(d["angles"])
    views = [(lv, None, "front") for lv in LEVELS] + [("high", d["angles"][i], "side") for i in range(0, frames, frames // 6)][:6]
    w, h, s = 200, 420, 200
    img = np.full((h, w * len(views), 3), 255, np.uint8)
    for k, (lv, row, view) in enumerate(views):
        for tris in posed(by_level[lv], d, row):
            x = tris[..., 1] * -s if view == "front" else tris[..., 0] * s
            px = np.stack([w * k + w / 2 + x, h - 20 - tris[..., 2] * s], -1).astype(np.int32)
            cv2.polylines(img, list(px), True, (90, 90, 90), 1)
        cv2.putText(img, f"{lv} {view}", (w * k + 5, 15), 0, 0.45, (0, 0, 200), 1)
    cv2.imwrite(str(path), img)


def bake(avatar: str, folder: Path | None = None) -> Path:
    group, sex, wears = AVATARS[avatar]
    fbx, idle_fbx, walk_fbx, tex_dir = sources(avatar)
    npz = SOURCES / avatar / "baked.npz"
    subprocess.run(["blender", "-b", "--factory-startup", "--python", str(SCRIPTS / "walkers_hd_blender.py"), "--",
                    str(fbx), str(idle_fbx), str(walk_fbx), str(npz), str(MID_TRIS), str(LOW_TRIS)],
                   check=True, stdout=subprocess.DEVNULL)
    d = dict(np.load(npz))
    name = f"walker_rb_{avatar.lower()}"
    folder = folder or ASSETS / name
    shutil.rmtree(folder, ignore_errors=True)
    (folder / "parts").mkdir(parents=True)
    (folder / "textures").mkdir()
    height = float(d["high_points"][..., 2].max())
    if not HEIGHT_RANGE[0] <= height <= HEIGHT_RANGE[1]:
        scale = float(np.clip(height, *HEIGHT_RANGE)) / height
        for lv in LEVELS:
            d[f"{lv}_points"] = d[f"{lv}_points"] * scale
        d["pivots"], d["stride"], height = d["pivots"] * scale, d["stride"] * scale, height * scale
    mat_names = [str(m).split("_")[-1] for m in d["materials"]]
    mat_files, alphas = [], []
    for m, tex in zip(mat_names, d["textures"], strict=True):
        files, alpha = textures(str(tex).split(";"), tex_dir, folder / "textures", m)
        mat_files.append(files)
        alphas.append(alpha)
    # hair cards: those mostly transparent are left out (drawn opaque, they would be solid sheets)
    keep = {}
    for lv in LEVELS:
        k = np.ones(len(d[f"{lv}_part"]), bool)
        for mi, alpha in enumerate(alphas):
            if alpha is not None:
                sel = d[f"{lv}_material"] == mi
                k[sel] = card_coverage(d[f"{lv}_uv"][sel], alpha) >= CARD_KEEP
        keep[lv] = k
    names = [str(n) for n in d["names"]]
    every = d["high_points"][keep["high"]].reshape(-1, 3)
    extent = [every.min(0), every.max(0)]
    tris = {lv: 0 for lv in LEVELS}
    for pi, part in enumerate(names):
        meshes = {}
        for lv in LEVELS:
            sel = keep[lv] & (d[f"{lv}_part"] == pi)
            meshes[lv] = []
            for mi in range(len(mat_names)):
                s = sel & (d[f"{lv}_material"] == mi)
                tris[lv] += int(s.sum())
                meshes[lv].append(weld(d[f"{lv}_points"][s], d[f"{lv}_normals"][s], d[f"{lv}_uv"][s]))
        write_part(folder / "parts" / f"{part}.usda", part, meshes, mat_names, mat_files, avatar, extent)
    write_model(folder / "model.usda", d, avatar)
    pts = d["high_points"][keep["high"]].reshape(-1, 3)
    url = f"https://github.com/{REPO}/tree/master/Assets/Avatars/{group}/{avatar}"
    meta = {"kind": "person", "level": "high", "source": f"Microsoft Rocketbox: {avatar} ({wears})", "url": url,
            "license": "MIT", "author": "Microsoft (Rocketbox Avatar Library)", "size_m": [round(float(v), 3) for v in np.ptp(pts, 0)],
            "height_m": round(height, 3), "tris": tris,
            "grade": GRADE, "textures": {"high": "2048 px colour + normal", "mid": "1024 px colour + normal", "low": "256 px colour"},
            "walk": {"clip": CLIPS[sex][2], "frames": len(d["angles"]), "cycle_s": round(float(d["seconds"]), 3),
                     "stride_m": round(float(d["stride"]), 3), "speed_mps": round(float(d["stride"] / d["seconds"]), 3),
                     "parts": [str(p) for p in d["parts"]]},
            "note": "rigid parts cut from the skinned mesh in the idle clip's first frame, each part a lod variant set (walkers_hd.py)"}
    (folder / "meta.json").write_text(json.dumps(meta, indent=1))
    (folder / "LICENSE.md").write_text(
        f"# {name}\n\n{avatar} from the Microsoft Rocketbox Avatar Library, {url}\n"
        f"Walk and idle clips: {RAW}/Animations/ ({CLIPS[sex][0]}, {CLIPS[sex][2]}).\n"
        "Converted by recording2sim_traffic/scripts/walkers_hd.py (posed, cut into rigid parts, decimated, textures resized).\n\n"
        "MIT License\n\nCopyright (c) 2020 Microsoft\n\n"
        "Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files "
        "(the \"Software\"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, "
        "publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, "
        "subject to the following conditions:\n\nThe above copyright notice and this permission notice shall be included in all copies or "
        "substantial portions of the Software.\n\nTHE SOFTWARE IS PROVIDED \"AS IS\", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, "
        "INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT "
        "SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR "
        "OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.\n")
    check(folder / "check.png", d, keep)
    print(f"{name}: {height:.2f} m, tris {tris}, cycle {float(d['seconds']):.2f} s, stride {float(d['stride']):.2f} m")
    return folder


if __name__ == "__main__":
    for avatar in sys.argv[1:] or AVATARS:
        bake(avatar)
