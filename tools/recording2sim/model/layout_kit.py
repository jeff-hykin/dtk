"""The modular kit that layout.py lays the ground and the walls with: a few solid pieces, each its own USD in the asset
cache (~/.cache/recording2sim/assets/kit_<piece>/model.usda), referenced instanceably by the scene like any library
model. Every piece is a closed solid (no flat surfaces); its look is an ambientCG PBR material (materials.py) whose
color is the texture's detail times primvars:tint (set per placed copy), and the `lod` variant set picks the look:
low = the flat tint, medium/high = the textured material. Wall pieces add a `finish` variant set (brick, concrete,
stucco, rollup) that swaps their texture and its real-scale st. Each piece carries a guide-purpose `collider` Cube
(its box); layout.py writes the colliders the sim uses as world-space Cubes.

Local frame of every piece: +X along the line it is laid on, +Z up, meters.
- ground slabs (kit_sidewalk_slab 1.5 x 1.5 x 0.12, kit_road_slab 3 x 3 x 0.2): centered in x/y, top at z = 0.
- kit_curb (1 m long, 0.15 m wide top, 0.45 m deep, 2 cm chamfer on the street edge): y = 0 is the street face, +y
  toward the sidewalk, top at z = 0.
- wall bays (3 m wide, 3.2 m tall, 0.3 m thick: kit_wall_solid, _window, _storefront, _door, _garage, _open): x
  centered, y = 0 the street face and +y into the building, z = 0 the foot. kit_wall_corner: a 0.3 m column, 1 m tall.

usage: python layout_kit.py [--force]   (writes the cache; layout.py calls build_kit() itself)
"""

import argparse
import json
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import materials  # noqa: E402
import surface_sets  # noqa: E402
from scene_assets import relative_maps  # noqa: E402

ASSETS = Path.home() / ".cache" / "recording2sim" / "assets"
# a slab's own concrete: the sidewalk concrete without the baked joints (a slab is one pour; the joints are the gaps
# between slabs)
materials.CATALOG.setdefault("slab", {"asset": "Concrete042A", "tile_m": (1.5, 1.5), "contrast": 0.45, "why": "worn grey concrete, blotches toned to 45%, one 1.5 m slab per repeat (no baked joints: the joints are the gaps between slab pieces)"})
FINISHES = ("brick", "concrete", "stucco", "rollup")
VERSION = 13  # bump when a piece's geometry or look changes: build_kit() rewrites stale pieces


def box(lo, hi):
    """A closed box as 6 quads: (points, faces, normals) with each face's own 4 corners (for per-face st)."""
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    c = np.array([(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], float)
    quads = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (1, 2, 6, 5), (3, 0, 4, 7)]  # outward
    return [c[list(q)] for q in quads]


def slab(lx, ly, t, c):
    """A slab lx x ly, t thick, top at z = 0, its top edges chamfered c (the tooled joint between two slabs)."""
    a, b = lx / 2, ly / 2
    top = np.array([(-a + c, -b + c, 0), (a - c, -b + c, 0), (a - c, b - c, 0), (-a + c, b - c, 0)], float)
    mid = np.array([(-a, -b, -c), (a, -b, -c), (a, b, -c), (-a, b, -c)], float)
    bot = np.array([(-a, -b, -t), (a, -b, -t), (a, b, -t), (-a, b, -t)], float)
    faces = [top, bot[::-1]]
    for i in range(4):
        j = (i + 1) % 4
        faces.append(np.array([mid[i], mid[j], top[j], top[i]]))
        faces.append(np.array([bot[i], bot[j], mid[j], mid[i]]))
    return faces


def disc(r, z0, z1, sides=24):
    """A closed upright n-gon prism (a cover, a disc), radius r, from z0 to z1."""
    a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    ring = np.c_[r * np.cos(a), r * np.sin(a)]
    top = np.c_[ring, np.full(sides, z1)]
    bot = np.c_[ring, np.full(sides, z0)]
    faces = [top, bot[::-1]]
    for i in range(sides):
        j = (i + 1) % sides
        faces.append(np.array([bot[i], bot[j], top[j], top[i]]))
    return faces


def prism(profile_yz, x0, x1):
    """A closed extrusion along x of a convex (y, z) profile listed counter-clockwise seen from +x."""
    p = np.array(profile_yz, float)
    n = len(p)
    a = np.c_[np.full(n, x0), p]
    b = np.c_[np.full(n, x1), p]
    faces = [a[::-1], b]  # caps: -x face reversed, +x face as listed
    for i in range(n):
        j = (i + 1) % n
        faces.append(np.array([a[i], a[j], b[j], b[i]]))  # outward for a counter-clockwise profile
    return faces


def st_of(poly):
    """Real-scale st (m) of one planar face: its two in-plane axes, the more vertical one as v."""
    poly = np.asarray(poly, float)
    normal = np.cross(poly[1] - poly[0], poly[2] - poly[0])
    normal /= np.linalg.norm(normal) + 1e-12
    if abs(normal[2]) > 0.7:  # a top or bottom: x and y
        return poly[:, [0, 1]]
    u = np.cross([0, 0, 1.0], normal)
    u /= np.linalg.norm(u)
    return np.c_[poly @ u, poly[:, 2]]


def mesh_text(name, polys, st_scale, with_st=True, st_origin=(0.0, 0.0)):
    """A Mesh prim of planar polygons, st in texture repeats (m / st_scale); with_st=False leaves st to a variant (a
    local opinion would beat the variant's)."""
    counts, indices, points, st = [], [], [], []
    for poly in polys:
        base = len(points)
        s = st_of(poly)
        for k in range(len(poly)):
            points.append(poly[k])
            st.append((s[k] - np.asarray(st_origin)) / np.asarray(st_scale))
        counts.append(len(poly))
        indices += list(range(base, base + len(poly)))
    f3 = lambda p: f"({p[0]:.4f}, {p[1]:.4f}, {p[2]:.4f})"
    st_line = f'            texCoord2f[] primvars:st = [{", ".join(f"({a:.4f}, {b:.4f})" for a, b in st)}] (interpolation = "faceVarying")\n'
    return f"""        def Mesh "{name}" (
            prepend apiSchemas = ["MaterialBindingAPI"]
        )
        {{
            int[] faceVertexCounts = [{", ".join(map(str, counts))}]
            int[] faceVertexIndices = [{", ".join(map(str, indices))}]
            point3f[] points = [{", ".join(map(f3, points))}]
{st_line if with_st else ""}            uniform token subdivisionScheme = "none"
        }}
""", st


def detail_maps(mat_name: str, folder: Path) -> dict:
    """The material's color as detail (luma at mean 0.85, so detail x tint is about the tint), plus its normal and
    roughness maps, into folder/textures/. Returns file names and the texture's mean color."""
    m = materials.material(mat_name)
    tex = folder / "textures"
    tex.mkdir(parents=True, exist_ok=True)
    color = cv2.cvtColor(cv2.imread(str(m["dir"] / "color.png")), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    luma = color @ np.array([0.299, 0.587, 0.114], np.float32)
    detail = np.clip(luma / max(float(luma.mean()), 1e-3) * 0.85, 0, 1)
    if mat_name == "slab":
        # one repeat is one slab: its tooled joint, a faint groove (5 mm each side: 1 cm where two slabs meet, 80% as
        # bright, softened over 2 px). The real joints are hairlines; 1.5 cm at 45% read as thick black lines (r8)
        side = detail.shape[0]
        edge = max(1, int(round(0.005 / m["tile_m"][0] * side)))
        dist = np.minimum.reduce(np.meshgrid(np.arange(side), np.arange(side)[::-1]) + np.meshgrid(np.arange(side)[::-1], np.arange(side)))
        shade = 1 - 0.2 * np.clip(1 - (dist - edge) / 2.0, 0, 1)
        detail *= shade.astype(np.float32)
    # RGB, color space left to the reader (auto), as library_usd.py writes a recolorable body's detail: declared raw,
    # the camera took the bytes as linear and the ground came out near white
    cv2.imwrite(str(tex / f"{mat_name}_detail.png"), cv2.cvtColor((detail * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR))
    for k in ("normal", "roughness"):
        shutil.copy2(m["dir"] / f"{k}.png", tex / f"{mat_name}_{k}.png")
    return {"detail": f"textures/{mat_name}_detail.png", "normal": f"textures/{mat_name}_normal.png",
            "roughness": f"textures/{mat_name}_roughness.png", "mean": [float(v) for v in color.reshape(-1, 3).mean(0)],
            "tile_m": m["tile_m"], "source": m.get("source"), "license": m.get("license"), "roughness_value": m.get("roughness_value")}


def shared_set(mat_name: str) -> dict:
    """A kit look's maps: the material's shared 2K set (surface_sets.py), absolute cache paths (a caller names them
    by relative_maps, never as they are); a variation atlas carries its grid and cell size. Materials without one keep detail_maps."""
    if mat_name not in surface_sets.CATALOG:
        return None
    m = surface_sets.get(mat_name)
    out = {k: m["files"][k] for k in ("detail", "normal", "roughness", "ao")}
    out.update(mean=[v / 255 for v in m["mean_rgb"]], source=m["source"], license=m["license"], roughness_value=None)
    if "grid" in m:
        out.update(grid=m["grid"], cell_m=m["cell_m"], tile_m=(m["cell_m"], m["cell_m"]))
    else:
        out["tile_m"] = tuple(m["tile_m"])
    return out


def cell_variants(polys, cell_m, origin, grid, rotate):
    """The `tile` variants of a piece laid on a variation atlas: {variant name: st list}, one per cell (and per
    quarter turn when `rotate`), the piece's own st (metres from `origin`, one cell = cell_m) mapped into that cell."""
    _, st = mesh_text("x", polys, (cell_m, cell_m), st_origin=origin)
    st = np.clip(np.array(st), 0.004, 0.996)
    out = {}
    for k in range(grid * grid):
        row, col = divmod(k, grid)
        for r in range(4 if rotate else 1):
            u, v = st[:, 0] - 0.5, st[:, 1] - 0.5
            for _ in range(r):
                u, v = -v, u
            out[f"c{k:02d}r{r}"] = np.c_[(col + u + 0.5) / grid, (grid - 1 - row + v + 0.5) / grid]
    return out


RAW = '                token inputs:sourceColorSpace = "raw"\n'


def look_text(name, maps, primvar, fallback, with_files=True, root="/model"):
    """Looks/<name>: textured (detail x primvar color via the texture's scale) and Looks/<name>_flat (the primvar
    color alone). Both read `primvar` (fallback when a copy sets none)."""
    p = f"{root}/Looks/{name}"
    fb = "({:.4f}, {:.4f}, {:.4f})".format(*fallback)
    rough = (f"float inputs:roughness = {maps['roughness_value']}" if maps.get("roughness_value") is not None
             else f"float inputs:roughness.connect = <{p}/roughness.outputs:r>")
    tex = lambda key, file, extra, out_type: f"""            def Shader "{key}"
            {{
                uniform token info:id = "UsdUVTexture"
{f"                asset inputs:file = @{file if file.startswith(('/', '.')) else './' + file}@{chr(10)}" if with_files else ""}{extra}                token inputs:wrapS = "repeat"
                token inputs:wrapT = "repeat"
                float2 inputs:st.connect = <{p}/uv.outputs:result>
                {out_type}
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
            def Shader "tint"
            {{
                uniform token info:id = "UsdPrimvarReader_float3"
                string inputs:varname = "{primvar}"
                float3 inputs:fallback = {fb}
                float3 outputs:result
            }}
{tex("color", maps["detail"], f"                float4 inputs:scale.connect = <{p}/tint.outputs:result>" + chr(10), "float3 outputs:rgb")}{tex("normal", maps["normal"], RAW + "                float4 inputs:scale = (2, 2, 2, 1)\n                float4 inputs:bias = (-1, -1, -1, 0)\n", "float3 outputs:rgb")}{tex("roughness", maps["roughness"], RAW, "float outputs:r")}            def Shader "uv"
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
            def Shader "tint"
            {{
                uniform token info:id = "UsdPrimvarReader_float3"
                string inputs:varname = "{primvar}"
                float3 inputs:fallback = {fb}
                float3 outputs:result
            }}
        }}
"""


# piece -> (parts: [(mesh name, polys, look)], collider box (lo, hi), doc)
W, H, D = 3.0, 3.2, 0.3  # wall bay


def wall_parts(kind):
    """A wall bay's solids: the wall around its opening, and what fills the opening (glass, a door, a shutter)."""
    body, fill = [], []
    hole = None
    if kind == "solid":
        body += box((-W / 2, 0, 0), (W / 2, D, H))
    elif kind == "window":
        hole = (-0.7, 0.7, 0.9, 2.5)
    elif kind == "storefront":
        hole = (-1.35, 1.35, 0.45, 2.75)
    elif kind == "door":
        hole = (-0.5, 0.5, 0.0, 2.2)
    elif kind == "garage":
        hole = (-1.3, 1.3, 0.0, 2.7)
    elif kind == "open":
        # parking under the building: only the beam over the opening, so a run of open bays is one span; the pillars
        # stand where the points show them (columns from build_objects.py, dock.py's pillars). A post at each bay's
        # ends put a white column every 3 m along f006 (vf11) where the photo has a few
        body += box((-W / 2, 0, H - 0.5), (W / 2, D, H))
    if hole:
        a, b, z0, z1 = hole
        body += box((-W / 2, 0, 0), (a, D, H)) + box((b, 0, 0), (W / 2, D, H)) + box((a, 0, z1), (b, D, H))
        if z0 > 0:
            body += box((a, 0, 0), (b, D, z0))
        depth = {"window": (0.10, 0.12), "storefront": (0.06, 0.08), "door": (0.12, 0.16), "garage": (0.08, 0.12)}[kind]
        fill += box((a, depth[0], z0), (b, depth[1], z1))
        # the back of the recess: the building behind the opening (dark), so nothing shows through the wall
        fill_kind = "glass" if kind in ("window", "storefront") else "panel"
        return [("body", body, "wall"), ("fill", fill, fill_kind), ("back", box((a, D - 0.02, z0), (b, D, z1)), "dark")]
    return [("body", body, "wall")]


PIECES = {
    "sidewalk_slab": {"parts": [("body", slab(1.5, 1.5, 0.12, 0.003), "slab")], "collider": ((-0.75, -0.75, -0.12), (0.75, 0.75, 0)), "st_origin": (-0.75, -0.75),
                      "doc": "one poured sidewalk slab, 1.5 x 1.5 m, 12 cm thick, 3 mm chamfer on its top edges (the joint is mostly in its texture), top at z = 0"},
    "road_slab": {"parts": [("body", box((-1.5, -1.5, -0.2), (1.5, 1.5, 0)), "asphalt")], "collider": ((-1.5, -1.5, -0.2), (1.5, 1.5, 0)),
                  "doc": "a 3 x 3 m piece of asphalt road, 20 cm thick, top at z = 0"},
    "road_slab_concrete": {"parts": [("body", box((-1.5, -1.5, -0.2), (1.5, 1.5, 0)), "concrete_road")], "collider": ((-1.5, -1.5, -0.2), (1.5, 1.5, 0)),
                           "doc": "a 3 x 3 m piece of concrete paving (a driveway, a concrete street), 20 cm thick, top at z = 0"},
    "curb_rolled": {"parts": [("body", prism([(0, -0.45), (0.15, -0.45), (0.15, 0), (0.10, 0), (0, -0.10)], -0.5, 0.5), "curb")], "collider": ((-0.5, 0, -0.45), (0.5, 0.15, 0)),
                    "doc": "1 m of rolled (mountable) curb or a flush edge: its street face slopes 10 cm down over 10 cm; y = 0 the street face, top at z = 0"},
    "curb": {"parts": [("body", prism([(0, -0.45), (0.15, -0.45), (0.15, 0), (0.02, 0), (0, -0.02)], -0.5, 0.5), "curb")], "collider": ((-0.5, 0, -0.45), (0.5, 0.15, 0)), "cell_origin": (-0.5, -0.45),
             "doc": "1 m of concrete curb: 15 cm top, 45 cm deep, 2 cm chamfer on the street edge; y = 0 the street face"},
    "paint": {"parts": [("body", box((-0.5, -0.5, -0.01), (0.5, 0.5, 0.006)), "paint")], "collider": None,
              "doc": "a road marking: a 1 x 1 m block of paint 1.6 cm thick whose top is 6 mm over z = 0 (scaled to the stripe)"},
    "cover": {"parts": [("body", disc(0.5, -0.06, 0.004), "cover")], "collider": None,
              "doc": "a round utility or manhole cover, 1 m across (scaled to its size), set into the slab: its top 4 mm over z = 0 (the slab's top)"},
    "wall_corner": {"parts": [("body", box((-0.15, -0.15, 0), (0.15, 0.15, 1.0)), "wall")], "collider": ((-0.15, -0.15, 0), (0.15, 0.15, 1.0)),
                    "doc": "a 0.3 m square corner column, 1 m tall (scaled to the wall), where two walls meet"},
}
for _k in ("solid", "window", "storefront", "door", "garage", "open"):
    PIECES[f"wall_{_k}"] = {"parts": wall_parts(_k), "collider": ((-W / 2, 0, 0), (W / 2, D, H)) if _k != "open" else None,
                            "doc": (f"a {_k} wall bay, 3 m wide, 3.2 m tall, 0.3 m thick; y = 0 the street face" if _k != "open" else "an open bay (parking under the building): the 0.5 m beam over a 3 m opening, no posts; y = 0 the street face")}
# per-piece variation: a look on a variation atlas picks a cell per placed copy (the `tile` variant set); its cell size
# where the piece differs from the atlas's own, and whether the cell may turn (a curb's gutter line may not)
CELL_M = {"concrete_road": 3.0}
NO_TURN = {"curb"}
# the look of each part: (material, primvar, fixed tint or None)
LOOKS = {"slab": ("slab", "tint"), "asphalt": ("asphalt", "tint"), "curb": ("curb", "tint"), "paint": ("concrete", "tint"), "cover": ("rollup", "tint"), "concrete_road": ("slab", "tint"),
         "glass": ("glass", "glass_color"), "panel": ("rollup", "panel_color"), "dark": ("opening", "dark_color")}


def write_piece(name: str, spec: dict) -> Path:
    folder = ASSETS / f"kit_{name}"
    folder.mkdir(parents=True, exist_ok=True)
    looks_used = sorted({look for _, _, look in spec["parts"]})
    finishes = FINISHES if "wall" in looks_used else (None,)
    maps = {}
    for look in looks_used:
        if look == "wall":
            for f in FINISHES:
                maps[f] = relative_maps(shared_set(f), ASSETS, folder) or detail_maps(f, folder)
        else:
            maps[look] = relative_maps(shared_set(LOOKS[look][0]), ASSETS, folder) or detail_maps(LOOKS[look][0], folder)
    tile_overs = {}  # variant -> st overs of the parts on an atlas
    meshes, overs_low, overs_high, finish_overs = "", "", "", {f: "" for f in finishes if f}
    for mesh, polys, look in spec["parts"]:
        key = FINISHES[0] if look == "wall" else look
        celled = look != "wall" and "grid" in maps[key]
        text, _ = mesh_text(mesh, polys, maps[key]["tile_m"], with_st=look != "wall" and not celled, st_origin=spec.get("st_origin", (0.0, 0.0)))
        if celled:
            cm = CELL_M.get(look, maps[key]["cell_m"])
            origin = spec.get("cell_origin", spec.get("st_origin", (-cm / 2, -cm / 2)))
            for var, st in cell_variants(polys, cm, origin, maps[key]["grid"], look not in NO_TURN).items():
                tile_overs.setdefault(var, "")
                tile_overs[var] += f'                over "{mesh}"\n                {{\n                    texCoord2f[] primvars:st = [{", ".join(f"({a:.4f}, {b:.4f})" for a, b in st)}] (interpolation = "faceVarying")\n                }}\n'
        meshes += text
        mat = "wall" if look == "wall" else look
        overs_low += f'                over "{mesh}"\n                {{\n                    rel material:binding = </model/Looks/{mat}_flat>\n                }}\n'
        overs_high += f'                over "{mesh}"\n                {{\n                    rel material:binding = </model/Looks/{mat}>\n                }}\n'
        if look == "wall":
            for f in FINISHES:
                _, st = mesh_text(mesh, polys, maps[f]["tile_m"])
                finish_overs[f] += f'                over "{mesh}"\n                {{\n                    texCoord2f[] primvars:st = [{", ".join(f"({a:.4f}, {b:.4f})" for a, b in st)}] (interpolation = "faceVarying")\n                }}\n'
    looks_text = ""
    for look in looks_used:
        if look == "wall":
            looks_text += look_text("wall", maps[FINISHES[0]], "tint", np.array(maps[FINISHES[0]]["mean"]) / 0.85, with_files=False)
        else:
            looks_text += look_text(look, maps[look], LOOKS[look][1], np.array(maps[look]["mean"]) / 0.85)
    lod = f"""    variantSet "lod" = {{
        "low" {{
            over "geom"
            {{
{overs_low}            }}
        }}
        "medium" {{
            over "geom"
            {{
{overs_high}            }}
        }}
        "high" {{
            over "geom"
            {{
{overs_high}            }}
        }}
    }}
"""
    rel = lambda f: f if f.startswith(("/", ".")) else "./" + f
    tile_block, tile_meta = "", ""
    if tile_overs:
        names = sorted(tile_overs)
        tile_meta = f'        string tile = "{names[len(names) // 3]}"\n'
        tile_block = '    variantSet "tile" = {\n' + "".join(
            f'        "{v}" {{\n            over "geom"\n            {{\n{tile_overs[v]}            }}\n        }}\n' for v in names) + "    }\n"
    finish_block, finish_meta = "", ""
    if "wall" in looks_used:
        finish_meta = '        string finish = "brick"\n'
        finish_block = '    variantSet "finish" = {\n'
        for f in FINISHES:
            finish_block += f"""        "{f}" {{
            over "geom"
            {{
{finish_overs[f]}            }}
            over "Looks"
            {{
                over "wall"
                {{
                    over "color"
                    {{
                        asset inputs:file = @{rel(maps[f]["detail"])}@
                    }}
                    over "normal"
                    {{
                        asset inputs:file = @{rel(maps[f]["normal"])}@
                    }}
                    over "roughness"
                    {{
                        asset inputs:file = @{rel(maps[f]["roughness"])}@
                    }}
                }}
            }}
        }}
"""
        finish_block += "    }\n"
    collider = ""
    if spec["collider"]:
        lo, hi = np.array(spec["collider"][0]), np.array(spec["collider"][1])
        c, s = (lo + hi) / 2, hi - lo
        collider = f"""    def Cube "collider"
    {{
        uniform token purpose = "guide"
        double size = 1
        double3 xformOp:translate = ({c[0]:.4f}, {c[1]:.4f}, {c[2]:.4f})
        float3 xformOp:scale = ({s[0]:.4f}, {s[1]:.4f}, {s[2]:.4f})
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
    }}
"""
    sets = ", ".join(['"lod"'] + (['"finish"'] if finish_block else []) + (['"tile"'] if tile_block else []))
    (folder / "model.usda").write_text(f"""#usda 1.0
(
    defaultPrim = "model"
    doc = "kit_{name}: {spec['doc']}"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "model" (
    kind = "component"
    variants = {{
        string lod = "high"
{finish_meta}{tile_meta}    }}
    prepend variantSets = [{sets}]
)
{{
{collider}    def Scope "geom"
    {{
{meshes}    }}

    def Scope "Looks"
    {{
{looks_text}    }}
{lod}{finish_block}{tile_block}}}
""")
    sources = sorted({(v["source"], v["license"]) for v in maps.values() if v.get("source")})
    (folder / "meta.json").write_text(json.dumps({
        "kind": f"kit_{name}", "kit_version": VERSION, "source": "recording2sim layout_kit.py (geometry); materials from ambientCG",
        "materials": [{"source": s, "license": lic} for s, lic in sources], "license": "CC0 1.0", "doc": spec["doc"],
        "primvars": sorted({"tint"} | {LOOKS[look][1] for _, _, look in spec["parts"] if look in LOOKS}),
        "variants": {"lod": ["low", "medium", "high"], **({"finish": list(FINISHES)} if finish_block else {}),
                     **({"tile": sorted(tile_overs)} if tile_overs else {})},
    }, indent=1))
    return folder


def build_kit(force: bool = False) -> dict:
    """Every kit piece in the cache (rewritten when missing, older than VERSION, or forced): name -> folder."""
    out = {}
    for name, spec in PIECES.items():
        folder = ASSETS / f"kit_{name}"
        meta = folder / "meta.json"
        stale = not meta.exists() or json.loads(meta.read_text()).get("kit_version") != VERSION
        out[name] = write_piece(name, spec) if force or stale else folder
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    for name, folder in build_kit(args.force).items():
        print(f"{name:16s} {folder / 'model.usda'}")
