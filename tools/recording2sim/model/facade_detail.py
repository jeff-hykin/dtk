"""Facade relief on top of the layout's wall bays: what the lidar shows standing out of, or set into, each building face,
built as solid kit pieces with bevelled edges and baked ambient occlusion, in its own owner layer (facade_detail), so
the layout regenerates independently and this is rerun after it.

Per wall line (model/layout/walls.json), the map points within 0.6 m of the street face, minus those inside detected
objects (bins, bikes, cars at the wall), are put on a 0.1 m grid along the face (s) and up from the ground under it
(the layout bays' feet, so a tilted map keeps its features parallel to its bays); each cell holds the median distance
out from the face (d). Then:
- pilasters: columns proud (d > 5 cm) over most of their seen height, 0.2-1.5 m wide, 2.5 m tall or more;
- downspouts: the same, one cell (<= 0.15 m) wide;
- ledges: proud runs along the face 2 m or longer, at most 0.8 m tall: a plinth at the foot, a cornice at the top, a
  string course or sill band between (proud of the wall both below and above it: an edge of a plane change is not one);
- windows: cells set back (d < -8 cm) in a filled rectangle 0.4-5 m wide, 0.5-4 m tall, starting 0.3 m or more over
  the ground (one reaching the ground is a door: build_objects/dock handle those): a frame, mullions and transoms
  where the lidar saw the glass interrupted, a dark glass pane and a sill. At night some panes are lit (primvar glow,
  the glass's emissiveColor): LIT_SHARE of them, warm or cool and of a brightness fixed by the window's id.
Only the lines the layout keeps are read (walls.json, after its duplicate cut), and the foot is the lower of the
bays' feet and the drawn ground (layout + dock, 0.1-0.6 m in front), so a base relief stands on the sidewalk; a run
that still stands over it fails the run (meta.json "floating", exit 1: scene_ws does not publish it). A stretch of a
line that carries a dropped duplicate's look (walls.json duplicates_carried) is its own building for the colours.
Colours are the colored voxels' median on the feature (the camera only saw the lower ~2 m), else the wall's own proud
trim colour, else the bay's tint; window frames dark unless measured.

Kit pieces (~/.cache/recording2sim/assets/kit_fd_*/model.usda, one USD each, copied to <out>/library/): unit
profiles extruded along one axis, scaled per placed copy, with 1-2 cm chamfers on every exposed edge. Each carries
- `primvars:ao` (faceVarying float, every level): ambient occlusion baked against the piece itself and the wall plane
  behind it (an extrusion's AO is exact in its profile: a 3D ray hits it iff its projection does), so any renderer can
  multiply it in;
- a 256 px AO lightmap (st = position around the profile) that its medium/high material multiplies into the diffuse
  (texture x primvars:tint), so a renderer that ignores primvars:ao shows it too. Low = the flat tint, AO only as the
  primvar (one look per level: no textures at low).
Pieces are visual only (no colliders: none stands out more than 0.4 m, and the bays' box colliders already hold the
wall).

Writes <out>/facade_detail/{facade_detail.usda, features.json, openings.json} and <out>/library/kit_fd_*.
openings.json: every window found with its measured recess depth, for the layout to cut its window bays to.

usage: python facade_detail.py <sim_build> <out> [--walls f008 f017] [--region x0 y0 x1 y1]
"""

import argparse
import json
from pathlib import Path
import re
import shutil
import sys
import zlib

import cv2
import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
import vehicle_space  # noqa: E402
import layout_kit  # noqa: E402

ASSETS = layout_kit.ASSETS
KIT_VERSION = 3
LIT_SHARE = 0.25  # windows lit at night (the night photos: a few panes per facade)
LIT_COLORS = {"warm": (1.6, 1.05, 0.5), "cool": (0.85, 1.05, 1.4)}  # linear emission at brightness 1 (bloom starts at 1.5)
R = 0.1  # grid (m)
PROUD, DEEP = 0.05, -0.08


# ---------------------------------------------------------------- kit: profiles, AO, USD
def chamfer_rect(w, d, c, y0=0.0):
    """A w x d rectangle in (a, b), a centered, b from y0 to y0 + d, every corner cut c (counter-clockwise)."""
    a, b0, b1 = w / 2, y0, y0 + d
    return [(-a + c, b0), (a - c, b0), (a, b0 + c), (a, b1 - c), (a - c, b1), (-a + c, b1), (-a, b1 - c), (-a, b0 + c)]


def ngon(r, cy, n=16):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return [(r * np.cos(x), cy + r * np.sin(x)) for x in t]


# Profiles are lists of convex polygons in the piece's cross-section plane (a, b): b is OUT from the wall (b > 0 stands
# proud of the street face), a the other cross axis. Extruded along the piece's long axis over [0, 1].
# (long axis, a axis, b axis) in the piece's local frame (+x along the wall, +y into the building, +z up); b -> -y.
def rect(a0, a1, b0, b1, c):
    """An a0..a1 x b0..b1 rectangle, the two front (b1) corners cut c."""
    return [(a0, b0), (a1, b0), (a1, b1 - c), (a1 - c, b1), (a0 + c, b1), (a0, b1 - c)]


PROFILES = {
    # along x; a = z (up)
    "ledge": ("x", [[(-0.5, 0.0), (-0.5, 0.9), (-0.4, 1.0), (0.3, 1.0), (0.5, 0.0)]], "a string course / sill band: unit tall, unit deep, its top a wash sloping back to the face"),
    "plinth": ("x", [[(0.0, 0.0), (0.0, 1.0), (0.85, 1.0), (1.0, 0.6), (1.0, 0.0)]], "a plinth (water table) at the wall's foot: unit tall from z = 0, unit deep, a sloped top"),
    "cornice": ("x", [rect(-0.5, -0.15, 0.0, 0.45, 0.06), rect(-0.15, 0.2, 0.0, 0.75, 0.08), rect(0.2, 0.5, 0.0, 1.0, 0.1)],
                "a cornice: three bands corbelled out, unit tall around z = 0, unit deep"),
    "bar": ("x", [chamfer_rect(1.0, 1.0, 0.15)], "a frame bar / mullion: unit square section, chamfered"),
    # along z; a = x
    "pilaster": ("z", [chamfer_rect(1.0, 1.0, 0.06)], "a pilaster shaft: unit wide, unit deep, along z from 0 to 1"),
    "downspout": ("z", [ngon(0.5, 0.75, 16)], "a downspout: a 16-gon pipe of unit diameter, standing a quarter of its diameter off the wall"),
    # flat
    "glass": ("x", [[(-0.5, 0.005), (0.5, 0.005), (0.5, 0.015), (-0.5, 0.015)]], "a glass pane: unit tall, 1 cm thick, 5-15 mm out from the face (its frame stands 7 cm out)"),
}
for _k, (_ax, _polys, _doc) in PROFILES.items():
    # counter-clockwise (outward normals for the AO)
    PROFILES[_k] = (_ax, [p if sum(p[i][0] * p[(i + 1) % len(p)][1] - p[(i + 1) % len(p)][0] * p[i][1] for i in range(len(p))) > 0 else p[::-1] for p in _polys], _doc)


def ray_hits(p, r, polys, wall, skip, max_d):
    """Does a 2D ray from p along r hit a polygon edge (not edge `skip`) or the wall (b < 0) within max_d?"""
    if wall and r[1] < -1e-9 and -p[1] / r[1] < max_d:
        return True
    for k, poly in enumerate(polys):
        n = len(poly)
        for i in range(n):
            if (k, i) == skip:
                continue
            a, b = np.asarray(poly[i]), np.asarray(poly[(i + 1) % n])
            e = b - a
            den = r[0] * (-e[1]) - r[1] * (-e[0])
            if abs(den) < 1e-12:
                continue
            q = a - p
            t = (q[0] * (-e[1]) - q[1] * (-e[0])) / den
            u = (r[0] * q[1] - r[1] * q[0]) / den
            if 1e-6 < t < max_d and 0 <= u <= 1:
                return True
    return False


def ao_profile(polys, scale_ab, n_rays=96, max_d=0.6, strength=0.85, step=0.02, seed=1):
    """AO along each polygon's edges (sampled every `step` m at the piece's typical size `scale_ab`): cosine-weighted
    hemisphere rays in 3D; an extrusion is hit iff the ray's projection onto the profile hits it (3D length = 2D
    length / |projection|). Returns per polygon per edge a list of (t along the edge 0..1, ao)."""
    rng = np.random.default_rng(seed)
    sc = np.asarray(scale_ab, float)
    P = [[np.asarray(v) * sc for v in poly] for poly in polys]
    u1, u2 = rng.random(n_rays), rng.random(n_rays)
    # cosine-weighted around +z' (the normal): (x', y' in the tangent plane, z' along n); y' is the extrusion axis
    rr, th = np.sqrt(u1), 2 * np.pi * u2
    tx, ty, tz = rr * np.cos(th), rr * np.sin(th), np.sqrt(1 - u1)
    out = []
    for k, poly in enumerate(P):
        edges = []
        for i in range(len(poly)):
            a, b = poly[i], poly[(i + 1) % len(poly)]
            e = b - a
            L = float(np.linalg.norm(e))
            tang = e / max(L, 1e-9)
            nrm = np.array([tang[1], -tang[0]])  # outward for a counter-clockwise polygon
            ns = max(2, int(np.ceil(L / step)) + 1)
            samples = []
            for t in np.linspace(0, 1, ns):
                p = a + e * t + nrm * 1e-4
                occ = 0
                for j in range(n_rays):
                    d2 = tx[j] * tang + tz[j] * nrm  # the projection onto the profile plane
                    m = np.linalg.norm(d2)
                    if m < 1e-6:
                        continue
                    if ray_hits(p, d2 / m, P, True, (k, i), max_d * m):
                        occ += 1
                samples.append((float(t), 1 - strength * occ / n_rays))
            edges.append(samples)
        out.append(edges)
    return out


def piece_mesh(name):
    """(points, counts, indices, st, ao) of a kit piece: its profile polygons extruded along the long axis, edges split
    at the AO samples; st.u = position around all perimeters (the lightmap), caps at u in the last 4%."""
    axis, polys, _ = PROFILES[name]
    typical = {"ledge": (0.25, 0.12), "plinth": (0.5, 0.1), "cornice": (0.5, 0.3), "bar": (0.06, 0.06), "pilaster": (0.5, 0.15),
               "downspout": (0.1, 0.1), "glass": (1.0, 1.0)}[name]
    sc = np.array(typical)
    ao = ao_profile(polys, sc)
    perim = sum(np.linalg.norm(np.subtract(poly[(i + 1) % len(poly)], poly[i]) * sc) for poly in polys for i in range(len(poly)))
    lut = []  # (u, ao) for the lightmap
    pts, counts, idx, st, aov = [], [], [], [], []

    def to3(a, b, along):
        # (a, b, along) -> local (x, y, z); b out of the wall = -y
        return (along, -b, a) if axis == "x" else (a, -b, along)

    u0, owner = 0.0, []
    for k, poly in enumerate(polys):
        for i in range(len(poly)):
            A, B = np.asarray(poly[i]), np.asarray(poly[(i + 1) % len(poly)])
            L = np.linalg.norm((B - A) * sc)
            samples = ao[k][i]
            for (t0, a0), (t1, a1) in zip(samples[:-1], samples[1:]):
                p0, p1 = A + (B - A) * t0, A + (B - A) * t1
                ua, ub = (u0 + t0 * L) / perim * 0.95, (u0 + t1 * L) / perim * 0.95
                quad = [to3(*p0, 0.0), to3(*p1, 0.0), to3(*p1, 1.0), to3(*p0, 1.0)]
                base = len(pts)
                pts += quad
                counts.append(4)
                owner.append(k)
                idx += [base, base + 1, base + 2, base + 3]
                st += [(ua, 0.5), (ub, 0.5), (ub, 0.5), (ua, 0.5)]
                aov += [a0, a1, a1, a0]
                lut += [(ua, a0), (ub, a1)]
            u0 += L
        # caps
        for along in (0.0, 1.0):
            base = len(pts)
            ring = [to3(a, b, along) for a, b in poly]
            pts += ring
            counts.append(len(ring))
            o = list(range(len(ring)))
            idx += [base + j for j in o]
            owner.append(k)
            st += [(0.975, 0.5)] * len(ring)
            aov += [0.9] * len(ring)
    lut.sort()
    pts = np.array(pts)
    # wind every face outward: away from its own (convex) block's centre
    centres = {k: np.mean([to3(a, b, 0.5) for a, b in polys[k]], 0) for k in range(len(polys))}
    s = 0
    for f, n in enumerate(counts):
        q = pts[idx[s:s + n]]
        nrm = np.cross(q[1] - q[0], q[2] - q[0])
        if nrm @ (q.mean(0) - centres[owner[f]]) < 0:
            idx[s:s + n] = idx[s:s + n][::-1]
        s += n
    return pts, counts, idx, st, aov, lut


def write_kit_piece(name, force=False):
    folder = ASSETS / f"kit_fd_{name}"
    meta = folder / "meta.json"
    if not force and meta.exists() and json.loads(meta.read_text()).get("kit_version") == KIT_VERSION:
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    pts, counts, idx, st, aov, lut = piece_mesh(name)
    # the lightmap: 256 x 4, AO along u (cap strip at the end)
    us = np.linspace(0, 1, 256)
    lu = np.array(lut)
    order = np.argsort(lu[:, 0])
    row = np.interp(us, lu[order, 0], lu[order, 1])
    row[us > 0.95] = 0.9
    (folder / "textures").mkdir(exist_ok=True)
    img = np.repeat((np.clip(row, 0, 1) * 255).astype(np.uint8)[None, :], 4, 0)
    cv2.imwrite(str(folder / "textures" / "ao.png"), cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    glass = name == "glass"
    f3 = lambda p: f"({p[0]:.5f}, {p[1]:.5f}, {p[2]:.5f})"
    fallback = "(0.02, 0.025, 0.03)" if glass else "(0.5, 0.5, 0.5)"
    rough = "0.06" if glass else "0.8"
    spec = '                color3f inputs:specularColor = (0.35, 0.37, 0.4)\n                int inputs:useSpecularWorkflow = 1\n' if glass else ""
    # a pane glows by its placement's primvar glow (dark where unset): lit_window picks which
    glow = lambda nm: f'''                color3f inputs:emissiveColor.connect = </model/Looks/{nm}/glow.outputs:result>
''' if glass else ""
    glow_reader = '''            def Shader "glow"
            {
                uniform token info:id = "UsdPrimvarReader_float3"
                string inputs:varname = "glow"
                float3 inputs:fallback = (0, 0, 0)
                float3 outputs:result
            }
''' if glass else ""
    mat = lambda nm, textured: f"""        def Material "{nm}"
        {{
            token outputs:surface.connect = </model/Looks/{nm}/surface.outputs:surface>
            def Shader "surface"
            {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor.connect = </model/Looks/{nm}/{"ao" if textured else "tint"}.outputs:{"rgb" if textured else "result"}>
                float inputs:roughness = {rough}
{spec}{glow(nm)}                float inputs:metallic = 0
                token outputs:surface
            }}
{glow_reader}            def Shader "tint"
            {{
                uniform token info:id = "UsdPrimvarReader_float3"
                string inputs:varname = "tint"
                float3 inputs:fallback = {fallback}
                float3 outputs:result
            }}
{f'''            def Shader "ao"
            {{
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @./textures/ao.png@
                token inputs:sourceColorSpace = "raw"
                float4 inputs:scale.connect = </model/Looks/{nm}/tint.outputs:result>
                token inputs:wrapS = "clamp"
                token inputs:wrapT = "clamp"
                float2 inputs:st.connect = </model/Looks/{nm}/uv.outputs:result>
                float3 outputs:rgb
            }}
            def Shader "uv"
            {{
                uniform token info:id = "UsdPrimvarReader_float2"
                string inputs:varname = "st"
                float2 outputs:result
            }}
''' if textured else ""}        }}
"""
    axis, _, doc = PROFILES[name]
    lod = "".join(f'''        "{lv}" {{
            over "geom"
            {{
                over "body"
                {{
                    rel material:binding = </model/Looks/{"flat" if lv == "low" else "lit"}>
                }}
            }}
        }}
''' for lv in ("low", "medium", "high"))
    (folder / "model.usda").write_text(f"""#usda 1.0
(
    defaultPrim = "model"
    doc = "kit_fd_{name}: {doc}. Local frame: +x along the wall, +y into the building (the street face at y = 0), +z up; extruded along {axis} over [0, 1]. primvars:ao = baked ambient occlusion (self + the wall plane)."
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "model" (
    kind = "component"
    variants = {{
        string lod = "high"
    }}
    prepend variantSets = "lod"
)
{{
    def Scope "geom"
    {{
        def Mesh "body" (
            prepend apiSchemas = ["MaterialBindingAPI"]
        )
        {{
            int[] faceVertexCounts = [{", ".join(map(str, counts))}]
            int[] faceVertexIndices = [{", ".join(map(str, idx))}]
            point3f[] points = [{", ".join(map(f3, pts))}]
            texCoord2f[] primvars:st = [{", ".join(f"({a:.4f}, {b:.4f})" for a, b in st)}] (interpolation = "faceVarying")
            float[] primvars:ao = [{", ".join(f"{v:.3f}" for v in aov)}] (interpolation = "faceVarying")
            uniform token subdivisionScheme = "none"
        }}
    }}
    def Scope "Looks"
    {{
{mat("lit", True)}{mat("flat", False)}    }}
    variantSet "lod" = {{
{lod}    }}
}}
""")
    meta.write_text(json.dumps({"kind": f"kit_fd_{name}", "kit_version": KIT_VERSION, "source": "recording2sim facade_detail.py (geometry, baked AO)",
                                "license": "CC0 1.0", "doc": doc, "primvars": ["tint", "ao"], "variants": {"lod": ["low", "medium", "high"]}}, indent=1))
    return folder


# ---------------------------------------------------------------- features from the points
def median_grid(si, zi, d, ns, nz):
    key = zi * ns + si
    order = np.lexsort((d, key))
    k, dd = key[order], d[order]
    u, start, cnt = np.unique(k, return_index=True, return_counts=True)
    g = np.full(nz * ns, np.nan)
    g[u] = dd[start + cnt // 2]
    n = np.zeros(nz * ns, int)
    n[u] = cnt
    return g.reshape(nz, ns), n.reshape(nz, ns)


def runs(mask, gap=0):
    """(start, end exclusive) of True runs in a 1D mask, bridging gaps of up to `gap` False."""
    m = mask.copy()
    if gap:
        m = ndimage.binary_closing(m, np.ones(2 * gap + 1, bool)) | m
    lab, n = ndimage.label(m)
    return [(int(np.nonzero(lab == i)[0][0]), int(np.nonzero(lab == i)[0][-1]) + 1) for i in range(1, n + 1)]


def wall_features(w, pts, cols, foot_fn, L, excl, segment_of=lambda s: 0):
    f0, nrm = np.asarray(w["f0"]), np.asarray(w["normal"])
    along = (np.asarray(w["f1"]) - f0) / L
    lo, hi = np.minimum(f0, w["f1"]) - 1, np.maximum(f0, w["f1"]) + 1
    sel = np.all((pts[:, :2] >= lo) & (pts[:, :2] <= hi), 1)
    p = pts[sel]
    rel = p[:, :2] - f0
    s, d = rel @ along, rel @ nrm
    keep = (s >= 0) & (s < L) & (np.abs(d) < 0.6)
    if excl is not None:
        keep[keep] = ~excl(p[keep])
    s, d, z = s[keep], d[keep], p[keep, 2]
    zr = z - foot_fn(s)
    H = w["top"] - w["bottom"] + 0.5
    ns, nz = int(np.ceil(L / R)), int(np.ceil(H / R))
    ok = (zr >= 0.12) & (zr < H)  # the lowest 12 cm is the sidewalk's own points
    D, N = median_grid((s[ok] / R).astype(int), (zr[ok] / R).astype(int), d[ok], ns, nz)
    # the lidar's scatter on this wall: within each 0.1 m cell (too small for relief), the points' spread about the
    # cell's median, as a standard deviation (1.4826 x the median absolute deviation), the median over the cells with
    # 5+ points
    key = ((zr[ok] / R).astype(int) * ns + (s[ok] / R).astype(int))
    order = np.argsort(key, kind="stable")
    ks, dv = key[order], d[ok][order]
    cuts = np.flatnonzero(np.diff(ks)) + 1
    spreads = [1.4826 * np.median(np.abs(g - np.median(g))) for g in np.split(dv, cuts) if len(g) >= 5]
    noise = float(np.median(spreads)) if spreads else 0.0
    w["_noise"] = noise
    seen = N >= 2
    D[~seen] = np.nan
    # relief is measured from the real face where it is (the layout's straight wall line is up to 0.3 m off it along a
    # long wall: f008's face is 14 cm in front of it at s = 80 m and 33 cm behind at s = 105 m) and built on the bays'
    # face: the face here = the median over each column's height, then a running median over 4 m along the wall
    col = np.array([np.nanmedian(D[int(0.3 / R):, i]) if np.isfinite(D[int(0.3 / R):, i]).sum() >= 5 else np.nan for i in range(ns)])
    k = int(2.0 / R)
    face = np.array([np.nanmedian(col[max(0, i - k):i + k + 1]) if np.isfinite(col[max(0, i - k):i + k + 1]).any() else 0.0 for i in range(ns)])
    D = D - face[None, :]
    # (a relief whose front is within two of the lidar's standard deviations, noise above, of a surface it should
    # stand out of is not measurably out of it)
    proud = seen & (D > PROUD) & (D < 0.45)
    deep = seen & (D < DEEP)
    # the wall's own top above its foot, per column (the line's top is one height)
    top_rel = (w["top"] - foot_fn((np.arange(ns) + 0.5) * R)) if ns else np.array([])
    feats = []
    # vertical: pilasters and downspouts
    zlo = int(0.3 / R)
    colfrac = np.array([proud[zlo:, i][seen[zlo:, i]].mean() if seen[zlo:, i].sum() >= 10 else 0 for i in range(ns)])
    vert = np.zeros(ns, bool)
    for a, b in runs(colfrac >= 0.55, gap=1):
        wid = (b - a) * R
        cells = proud[:, a:b]
        rows = np.nonzero(cells.mean(1) >= 0.5)[0]
        if not len(rows):
            continue
        z1 = (rows.max() + 1) * R
        if z1 < 2.5:
            continue
        depth = float(np.nanmedian(D[:, a:b][cells]))
        sm = (a + b) / 2 * R
        if z1 > top_rel[min(int(sm / R), ns - 1)] - 0.8:
            z1 = float(top_rel[min(int(sm / R), ns - 1)])
        if 0.2 <= wid <= 1.5:
            feats.append({"type": "pilaster", "s": sm, "w": wid, "depth": float(np.clip(depth, 0.05, 0.4)), "z0": 0.0, "z1": float(z1)})
            vert[a:b] = True
        elif wid < 0.2 and depth < 0.25 and colfrac[a:b].max() >= 0.7:
            feats.append({"type": "downspout", "s": sm, "w": 0.1, "depth": float(depth), "z0": 0.0, "z1": float(z1)})
            vert[a:b] = True
    # horizontal: ledges, plinths, cornices
    pm = proud.copy()
    pm[:, ndimage.binary_dilation(vert, iterations=1)] = False
    rowrun = np.zeros_like(pm)
    for j in range(nz):
        for a, b in runs(pm[j], gap=2):
            if (b - a) * R >= 2.0:
                rowrun[j, a:b] = True
    lab, n = ndimage.label(rowrun)
    for i in range(1, n + 1):
        jj, ii = np.nonzero(lab == i)
        z0, z1 = jj.min() * R, (jj.max() + 1) * R
        a, b = ii.min(), ii.max() + 1
        if z1 - z0 > 0.8 or (b - a) * R < 2.0:
            continue
        vals = D[lab == i]
        if np.isfinite(vals).mean() < 0.6:
            continue
        depth = float(np.nanmedian(vals))
        if np.nanstd(vals) > 0.08 or not 0.04 <= depth <= 0.35:
            continue  # ragged: not one ledge
        tr = float(np.median(top_rel[a:b]))
        kind = "plinth" if z0 < 0.3 else "cornice" if z1 > tr - 1.0 else "ledge"
        if kind == "plinth":
            z0 = 0.0
            if depth > 0.15:
                continue  # 15 cm+ out at the foot: a step or a planter box, not a plinth
            # no prouder than the line's pilasters: the face plane they stand on, panels set back above it (vf23, kf0097)
            pil = [f["depth"] for f in feats if f["type"] == "pilaster"]
            if pil and depth - float(np.median(pil)) < 2 * noise:
                continue
        elif kind == "ledge":
            # a ledge stands out of the wall both below and above it. Proud of one side only it is an edge of a change in
            # the wall's plane: the top of a base band whose face runs on down to the ground, or the foot of a proud
            # panel above (vf23: f008's cream base under recessed brick panels was built as a 20 cm tan board at knee
            # height), which the layout's bands draw. (Furniture at the wall, a bench or a planter, is a detected object: its points
            # are left out before this)
            below = D[max(0, int((z0 - 0.5) / R)):max(0, int((z0 - 0.1) / R)), a:b]
            above = D[int((z1 + 0.1) / R):int((z1 + 0.5) / R), a:b]
            sides = [float(np.nanmedian(x)) for x in (below, above) if np.isfinite(x).sum() >= 10]
            # both sides measured: without the wall below it (the lowest 12 cm are the sidewalk's points) a ledge can't
            # be told from a step or a bench against the wall
            if len(sides) < 2 or any(depth - x < 2 * noise for x in sides):
                continue
        feats.append({"type": kind, "s0": a * R, "s1": b * R, "z0": float(z0), "z1": float(z1), "depth": float(np.clip(depth, 0.04, 0.4))})
    # windows: set-back rectangles off the ground
    dm = ndimage.binary_closing(deep, np.ones((3, 3), bool))
    lab, n = ndimage.label(dm)
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        zz, ss = sl
        hgt, wid = (zz.stop - zz.start) * R, (ss.stop - ss.start) * R
        fill = (lab[sl] == i).mean()
        z0 = zz.start * R
        if not (0.4 <= wid <= 5.0 and 0.5 <= hgt <= 4.0 and fill >= 0.45 and z0 >= 0.3):
            continue
        sub = deep[sl]
        colf, rowf = sub.mean(0), sub.mean(1)
        mull = [((a + b) / 2) * R + ss.start * R for a, b in runs(colf < 0.3) if a > 0 and b < len(colf) and (b - a) * R <= 0.3]
        tran = [((a + b) / 2) * R + z0 for a, b in runs(rowf < 0.3) if a > 0 and b < len(rowf) and (b - a) * R <= 0.3]
        depth = float(np.nanmedian(np.where(deep[sl], D[sl], np.nan)))
        feats.append({"type": "window", "s0": ss.start * R, "s1": ss.stop * R, "z0": z0, "z1": zz.stop * R, "depth": float(np.clip(-depth, 0.08, 0.4)),
                      "mullions": mull[:6], "transoms": tran[:3]})
    # a proud relief is built out from the layout's wall line, not from the real face it was measured from: its front
    # stands at face + depth from that line (vf23: f008's line is on the pilasters' plane, the brick panels 0.2 m behind
    # it, so a sill band measured 0.3 m out of the brick stuck 0.3 m out of the bays). One whose front is within two
    # standard deviations of the lidar's scatter (noise, above) of the line, or behind it, is in the bays' face already:
    # not built
    keep = []
    for f in feats:
        if f["type"] != "window":
            s0_, s1_ = (f["s"] - f["w"] / 2, f["s"] + f["w"] / 2) if "s" in f else (f["s0"], f["s1"])
            fc = float(np.mean(face[max(0, int(s0_ / R)):max(int(s0_ / R) + 1, int(s1_ / R))]))
            f["depth_from_face"] = f["depth"]
            f["depth"] = float(min(0.4, f["depth"] + fc))
            if f["depth"] < 2 * noise:
                continue
        keep.append(f)
    feats = keep
    # colours from the colored voxels on each feature
    cx, crgb = cols
    sel = np.all((cx[:, :2] >= lo) & (cx[:, :2] <= hi), 1)
    cp, cc = cx[sel], crgb[sel]
    rel = cp[:, :2] - f0
    cs, cd = rel @ along, rel @ nrm
    cd = cd - np.interp(cs, (np.arange(ns) + 0.5) * R, face)
    czr = cp[:, 2] - foot_fn(np.clip(cs, 0, L))
    proud_c = cc[(cd > PROUD) & (cd < 0.45) & (cs >= 0) & (cs < L)]
    trim = np.median(proud_c, 0).tolist() if len(proud_c) > 50 else None
    for f in feats:
        s0, s1 = (f["s"] - f["w"] / 2, f["s"] + f["w"] / 2) if "s" in f else (f["s0"], f["s1"])
        f["s0_"], f["s1_"] = s0, s1
        m = (cs >= s0) & (cs < s1) & (czr >= f["z0"] - 0.05) & (czr <= f["z1"] + 0.05)
        m &= (cd > PROUD - 0.02) if f["type"] != "window" else (cd < DEEP)
        f["rgb"] = np.median(cc[m], 0).tolist() if m.sum() >= 20 else None
    # one colour per kind of trim per building (a building's pilasters are one paint): the median of those measured on
    # the same stretch of the line (a stretch carrying a dropped duplicate's look is another building's front)
    for kind, seg in {(f["type"], segment_of((f["s0_"] + f["s1_"]) / 2)) for f in feats}:
        same = [f for f in feats if f["type"] == kind and segment_of((f["s0_"] + f["s1_"]) / 2) == seg]
        got = [f["rgb"] for f in same if f["rgb"] is not None]
        for f in same:
            f["rgb"] = np.median(got, 0).tolist() if got else None
    return feats, trim


# ---------------------------------------------------------------- write
def clear_doorways(feats, doorways, f0, along, foot_fn):
    """No relief in a doorway (dock.py's docks.json doorways: its width on the face, sill to the opening's top): a run
    (plinth, ledge, cornice) is cut around it, a pilaster, downspout or window in it is dropped (vf23: obj0062's
    doorway was 12% blocked by f008's plinth)."""
    out = list(feats)
    for dw in doorways:
        sc = float((np.asarray(dw["base"][:2]) - f0) @ along)
        half = (dw["s"][1] - dw["s"][0]) / 2
        d0, d1 = sc - half, sc + half
        z0w, z1w = dw["sill"], dw["sill"] + dw["opening"]
        kept = []
        for f in out:
            s0, s1 = (f["s"] - f["w"] / 2, f["s"] + f["w"] / 2) if "s" in f else (f["s0"], f["s1"])
            over = s0 < d1 and d0 < s1 and float(foot_fn(sc)) + f["z1"] > z0w and float(foot_fn(sc)) + f["z0"] < z1w
            if not over:
                kept.append(f)
            elif "s0" in f and f["type"] != "window":
                kept += [{**f, "s0": a, "s1": b} for a, b in ((s0, d0), (d1, s1)) if b > a]
        out = kept
    return out


def linear(rgb):
    c = np.asarray(rgb, float) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def lit_window(window_id: str):
    """A window's night light, fixed by its id: None (dark) for most, else a warm or cool emission of its own brightness."""
    h = zlib.crc32(window_id.encode())
    if (h & 0xFFFF) / 0x10000 >= LIT_SHARE:
        return None
    tone = LIT_COLORS["warm" if (h >> 16) % 10 < 7 else "cool"]
    k = 0.5 + ((h >> 20) % 100) / 100
    return tuple(v * k for v in tone)


def inst(name, piece, M, rgb, glow=None):
    rows = ", ".join("(" + ", ".join(f"{v:.6f}" for v in r) + ")" for r in M)
    c = linear(rgb)
    lit = f"\n            color3f primvars:glow = ({glow[0]:.3f}, {glow[1]:.3f}, {glow[2]:.3f})" if glow else ""
    return f"""        def Xform "{name}" (
            instanceable = true
            prepend references = @../library/kit_fd_{piece}/model.usda@
        )
        {{
            matrix4d xformOp:transform = ( {rows} )
            uniform token[] xformOpOrder = ["xformOp:transform"]
            color3f primvars:tint = ({c[0]:.4f}, {c[1]:.4f}, {c[2]:.4f}){lit}
        }}
"""


def matrix(x_axis, y_axis, z_axis, scale, origin):
    M = np.eye(4)
    M[0, :3], M[1, :3], M[2, :3] = np.asarray(x_axis) * scale[0], np.asarray(y_axis) * scale[1], np.asarray(z_axis) * scale[2]
    M[3, :3] = origin
    return M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sim_build", type=Path)
    ap.add_argument("out", type=Path, help="the model folder (sim_build/model)")
    ap.add_argument("--walls", nargs="*", help="only these wall ids (quick looks)")
    ap.add_argument("--region", type=float, nargs=4)
    ap.add_argument("--force-kit", action="store_true")
    args = ap.parse_args()
    SB, OUT = args.sim_build, args.out / "facade_detail"
    OUT.mkdir(parents=True, exist_ok=True)
    for name in PROFILES:
        folder = write_kit_piece(name, args.force_kit)
        dst = args.out / "library" / f"kit_fd_{name}"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(folder, dst)
    walls_json = json.loads((args.out / "layout" / "walls.json").read_text())
    walls = walls_json["walls"]
    carried = walls_json.get("duplicates_carried", [])
    index_path = args.out / "facades" / "index.json"
    front0_of = {e["id"]: e["box"]["front0"] for e in json.loads(index_path.read_text())} if index_path.exists() else {}
    from ground_surface import GroundSurface

    ground_layers = [q for q in (args.out / "layout" / "layout.usda", args.out / "dock" / "dock.usda") if q.exists()]
    ground = GroundSurface.from_layers(ground_layers) if ground_layers else None
    pieces = json.loads((args.out / "layout" / "pieces.json").read_text())["pieces"]
    docks_json = args.out / "dock" / "docks.json"
    doorways = json.loads(docks_json.read_text()).get("doorways", []) if docks_json.exists() else []
    # recorded vehicles (vehicle_space.py): relief over a car's body was the car's own points
    VEHICLES = vehicle_space.load_for(SB, args.out / "objects")
    vehicle_cleared = []
    # bays a dock cut out of the layout (dock/layout_cut.usda deactivates them by number)
    cut = set()
    lc = args.out / "dock" / "layout_cut.usda"
    if lc.exists():
        idx = {p.get("name", f"k{i:05d}"): i for i, p in enumerate(pieces)}
        cut = {idx[m] for m in re.findall(r'over "(k[0-9a-f_]+)"\s*\(\s*active = false', lc.read_text()) if m in idx}
    pts = np.load(SB / "map_points.npz")["xyz"]
    cv = np.load(SB / "colored_voxels.npz")
    cols = (cv["xyz"], cv["rgb"].astype(float))
    # points inside detected things standing at the wall (not the wall's own openings)
    boxes = []
    for o in json.loads((SB / "detect" / "objects.json").read_text())["objects"]:
        if o.get("family") in ("window", "door", "garage door", "storefront"):
            continue
        b = o["box"] if isinstance(o["box"], dict) else json.loads(o["box"].replace("'", '"'))
        boxes.append((np.array(b["center"]), np.array(b["size"]) / 2 + 0.15, float(b["yaw"])))

    def excl(p):
        m = np.zeros(len(p), bool)
        if not len(p):
            return m
        lo, hi = p[:, :2].min(0), p[:, :2].max(0)
        for c, h, yaw in boxes:
            r_ = np.linalg.norm(h[:2])
            if np.any(c[:2] + r_ < lo) or np.any(c[:2] - r_ > hi):
                continue
            q = p - c
            ca, sa = np.cos(yaw), np.sin(yaw)
            u, v = q[:, 0] * ca + q[:, 1] * sa, -q[:, 0] * sa + q[:, 1] * ca
            m |= (np.abs(u) <= h[0]) & (np.abs(v) <= h[1]) & (np.abs(q[:, 2]) <= h[2])
        return m

    bays = [(i, p) for i, p in enumerate(pieces) if p["kind"].startswith("wall_") and p["kind"] != "wall_corner"]
    text, feats_all, openings, counts, floating = "", {}, [], {}, []
    n_inst = 0
    seen_ids = {}
    for w in walls:
        # the layout may cut one facade's line into several stretches with the same id: each is its own line here
        k_ = seen_ids[w["id"]] = seen_ids.get(w["id"], -1) + 1
        line = w["id"] if k_ == 0 else f"{w['id']}_{k_}"
        if args.walls and w["id"] not in args.walls:
            continue
        f0, f1, nrm = np.asarray(w["f0"]), np.asarray(w["f1"]), np.asarray(w["normal"])
        L = float(np.linalg.norm(f1 - f0))
        if L < 1.5:
            continue
        along = (f1 - f0) / L
        if args.region and not any(args.region[0] <= x <= args.region[2] and args.region[1] <= y <= args.region[3] for x, y in (f0, f1, (f0 + f1) / 2)):
            continue
        # this wall's bays: on its line, parallel
        mine, mine_i, bays_h = [], [], []
        for i, p in bays:
            a = np.asarray(p["anchor"])
            rel = a[:2] - f0
            xa = np.asarray(p["rot"])[:2, 0]
            if abs(rel @ nrm) < 0.05 and -0.1 <= rel @ along <= L + 0.1 and abs(xa @ along) > 0.99:
                half = 1.5 * p["scale"][0]
                mine.append((float(rel @ along), half, a[2], p["kind"], i in cut, p["tint"]))
                mine_i.append(len(bays_h))
                bays_h.append(p["scale"][2] * layout_kit.H - (0.5 if p["kind"] == "wall_open" else 0.0))
        if not mine:
            continue
        order_ = sorted(range(len(mine)), key=lambda j: mine[j][0])
        mine, mine_i = [mine[j] for j in order_], [mine_i[j] for j in order_]
        # the foot under the wall: the ground-storey bays' feet (+ the 0.15 m they sink), interpolated between bay centers
        lowest = {}
        for sm, half, z, kind, *_ in mine:
            k = round(sm, 1)
            lowest[k] = min(lowest.get(k, 1e9), z + 0.15)
        # ... and no higher than the drawn ground in front of it (the lowest top of the laid ground and the dock 0.1-0.6 m
        # out, as layout.py lays a bay's foot): a base relief stands on the sidewalk, never over it (vf16: f017's
        # plinth stood 17 cm over the ground at the facade's old bottom)
        ks = np.array(sorted(lowest))
        zs = np.array([lowest[k] for k in ks])
        if ground is not None:
            # every 0.5 m along the wall (the ground dips between bay centres too)
            fine = np.arange(0.0, L + 0.5, 0.5)
            zf = np.interp(fine, ks, zs)
            for j, s_ in enumerate(fine):
                xy = np.array([f0 + along * (s_ + t_) + nrm * o for t_ in (-0.25, 0.0, 0.25) for o in (0.1, 0.3, 0.6)])
                g = ground.top(xy, below=zf[j] + 1.0)
                if np.isfinite(g).any():
                    zf[j] = min(zf[j], float(np.nanmin(g)))
            ks, zs = fine, zf
        foot_fn = lambda s, ks=ks, zs=zs: np.interp(s, ks, zs)

        def ground_low(s0_, s1_):
            """The lowest of the foot and the drawn ground in front (0.1-0.6 m out) along [s0_, s1_], every 0.25 m: what a
            piece standing on the ground there reaches down to (the ground can step within a bay: a light well)."""
            ss = np.linspace(s0_, s1_, max(2, int((s1_ - s0_) / 0.25) + 1))
            low = float(np.min(foot_fn(ss)))
            if ground is not None:
                xy = np.array([f0 + along * s_ + nrm * o for s_ in ss for o in (0.1, 0.3, 0.6)])
                g = ground.top(xy, below=float(np.max(foot_fn(ss))) + 1.0)
                if np.isfinite(g).any():
                    low = min(low, float(np.nanmin(g)))
            return low
        # the stretches of this line that carry a dropped duplicate's look (layout.py's duplicates_carried, in s from the
        # facade's index front0): each its own building for the relief's colours
        shift = float((np.asarray(front0_of.get(w["id"], f0)) - f0) @ along)
        bounds = sorted({round(x + shift, 2) for c in carried if c["kept"] == w["id"] for x in c["span"]})
        segment_of = lambda s, b=bounds: int(np.searchsorted(b, s))
        # stretches where the wall is not there (open bays, dock cuts): no relief there
        # (s0, s1, top over the foot): an open bay is open up to its beam, a dock cut up to the bay's top
        gone = [(sm - half, sm + half, z - foot_fn(sm) + bays_h[i_])
                for (sm, half, z, kind, was_cut, _), i_ in zip(mine, mine_i) if kind == "wall_open" or was_cut]
        covered = [(sm - half, sm + half) for sm, half, *_ in mine]

        def clear_from(s0, s1):
            """Height over the foot below which the wall is not there (0: it stands from the ground), None: not at all."""
            if not any(a <= (s0 + s1) / 2 <= b for a, b in covered):
                return None
            return max([top for a, b, top in gone if a < s1 - 0.05 and s0 + 0.05 < b], default=0.0)
        feats, trim = wall_features(w, pts, cols, foot_fn, L, excl if boxes else None, segment_of)
        feats = clear_doorways(feats, [dw for dw in doorways if dw["facade"] == w["id"]], f0, along, foot_fn)
        # the bays' own tint where nothing was measured
        bay_tint = np.median([m[5] for m in mine], 0)
        inward = -nrm
        x_axis = along if along[0] * inward[1] - along[1] * inward[0] > 0 else -along
        X3, Y3, Z3 = np.r_[x_axis, 0], np.r_[inward, 0], np.array([0, 0, 1.0])
        sgn = 1.0 if x_axis @ along > 0 else -1.0
        kept = []
        for fi, f in enumerate(feats):
            s0, s1 = (f["s"] - f["w"] / 2, f["s"] + f["w"] / 2) if "s" in f else (f["s0"], f["s1"])
            clear = clear_from(s0, s1)
            if clear is None:
                continue
            if clear > 0:
                if f["type"] in ("pilaster", "downspout"):
                    if f["z1"] - clear < 1.5:
                        continue
                    f["z0"] = clear  # over an open ground storey: from its beam up
                elif f["z0"] < clear:
                    continue
            # nothing through a recorded vehicle: its face s0..s1, out to its depth, foot + z0..z1
            fq = np.array([f0 + along * s0, f0 + along * s1, f0 + along * s1 + nrm * f.get("depth", 0.1), f0 + along * s0 + nrm * f.get("depth", 0.1)])
            if VEHICLES and (hit := vehicle_space.footprint_hits(fq, min(foot_fn(s0), foot_fn(s1)) + f["z0"], max(foot_fn(s0), foot_fn(s1)) + f["z1"], VEHICLES)):
                vehicle_cleared.append((f"{line}_{fi:03d}", f["type"], hit))
                continue
            kept.append(f)
            rgb = f["rgb"] or trim or bay_tint.tolist()
            pid = f"{line}_{fi:03d}"

            def at(s, zr):
                return np.r_[f0 + along * s, foot_fn(s) + zr]

            def run_piece(name, s_a, s_b, zr, scale_yz, rgb_, sub="", glow=None):
                # a piece extruded along x from s_a to s_b, following the foot's slope (tilted about the inward axis)
                nonlocal text, n_inst
                pa, pb = at(s_a, zr), at(s_b, zr)
                xd = pb - pa
                Lx = np.linalg.norm(xd)
                xd = xd / Lx
                zd = np.cross(xd, Y3)
                zd = zd / np.linalg.norm(zd) * (1 if zd[2] > 0 else -1)
                origin = pa if sgn > 0 else pb
                xdir = xd if sgn > 0 else -xd
                text += inst(f"{pid}{sub}", name, matrix(xdir, Y3, zd, (Lx, scale_yz[0], scale_yz[1]), origin), rgb_, glow)
                n_inst += 1

            t = f["type"]
            counts[t] = counts.get(t, 0) + 1
            if t in ("pilaster", "downspout"):
                lift = 0.15 if f["z0"] == 0 else 0.0
                base = at(f["s"], f["z0"]) - np.r_[0, 0, lift]
                if f["z0"] == 0:
                    # its whole width on the ground: down to the lowest foot under it
                    low = ground_low(s0, s1)
                    lift += float(foot_fn(f["s"])) - low
                    base[2] = low - 0.15
                    f["_base"] = ("const", low - 0.15)
                h = f["z1"] - f["z0"] + lift
                if t == "pilaster":
                    text += inst(pid, "pilaster", matrix(X3, Y3, Z3, (f["w"], f["depth"], h), base), rgb)
                else:
                    text += inst(pid, "downspout", matrix(X3, Y3, Z3, (0.1, 0.1, h), base), f["rgb"] or (70, 72, 74))
                n_inst += 1
            elif t == "plinth":
                # its underside follows the chord between its ends' feet: lowered by the deepest dip of the ground under it
                ss = np.linspace(s0, s1, max(2, int((s1 - s0) / 0.25) + 1))
                chord = foot_fn(s0) + (foot_fn(s1) - foot_fn(s0)) * (ss - s0) / max(s1 - s0, 1e-6)
                dip = float(max(0.0, np.max(chord - np.array([ground_low(a_, b_) for a_, b_ in zip(ss[:-1], ss[1:])] + [ground_low(s1, s1)]))))
                run_piece("plinth", s0, s1, -0.15 - dip, (f["depth"], f["z1"] + 0.15 + dip), rgb)
                f["_base"] = ("chord", float(foot_fn(s0)) - 0.15 - dip, float(foot_fn(s1)) - 0.15 - dip)
            elif t == "ledge":
                run_piece("ledge", s0, s1, (f["z0"] + f["z1"]) / 2, (f["depth"], f["z1"] - f["z0"]), rgb)
            elif t == "cornice":
                run_piece("cornice", s0, s1, (f["z0"] + f["z1"]) / 2, (f["depth"], max(0.25, f["z1"] - f["z0"])), rgb)
            elif t == "window":
                fr = (48, 50, 54)  # dark frames: the voxels on a window are its glass and what is behind it, not its frame
                z0, z1 = f["z0"], f["z1"]
                bw, bd = 0.07, 0.07
                run_piece("glass", s0, s1, (z0 + z1) / 2, (1.0, z1 - z0), (18, 22, 26), "g", lit_window(pid))
                run_piece("bar", s0 - bw / 2, s1 + bw / 2, z1 + bw / 2, (bd, bw), fr, "t")
                run_piece("bar", s0 - bw / 2, s1 + bw / 2, z0 - bw / 2, (bd, bw), fr, "b")
                for j, sm in enumerate([s0 - bw / 2, s1 + bw / 2] + f["mullions"]):
                    # a vertical bar: the bar piece turned up (its x along z)
                    edge = j < 2
                    base = at(sm, z0 - (bw if edge else 0))
                    hh = z1 - z0 + (2 * bw if edge else 0)
                    ww = bw if edge else 0.045
                    text += inst(f"{pid}v{j}", "bar", matrix(Z3, Y3, -X3, (hh, bd if edge else 0.05, ww), base), fr)
                    n_inst += 1
                for j, zm in enumerate(f["transoms"]):
                    run_piece("bar", s0, s1, zm, (0.05, 0.045), fr, f"h{j}")
                # the sill under it: proud 8 cm, 6 cm tall, 5 cm past each side
                run_piece("ledge", s0 - 0.05, s1 + 0.05, z0 - bw - 0.03, (0.08, 0.06), trim or (200, 196, 186), "s")
                openings.append({"wall": w["id"], "line": line, "s": [s0, s1], "z": [z0, z1], "recess_m": f["depth"], "mullions": f["mullions"], "transoms": f["transoms"]})
        feats_all[line] = {"trim_rgb": trim, "features": kept}
        # the gate: a relief standing on the ground (a plinth, a pilaster or downspout from the foot) reaches the drawn
        # ground in front of it along all its width; its base is the foot less the 0.15 m it sinks
        if ground is not None:
            for f in kept:
                if f["z0"] != 0:
                    continue
                s0, s1 = (f["s"] - f["w"] / 2, f["s"] + f["w"] / 2) if "s" in f else (f["s0"], f["s1"])
                kind_, *zz = f.get("_base", ("const", None))
                ss = np.linspace(s0, s1, max(2, int((s1 - s0) / 0.5) + 1))
                for a_, b_ in zip(ss[:-1], ss[1:]):
                    # the piece's underside over this stretch (its lowest point there) against the drawn ground there
                    if kind_ == "chord":
                        base = zz[0] + (zz[1] - zz[0]) * (min(a_, b_) - s0) / max(s1 - s0, 1e-6)
                        base = min(base, zz[0] + (zz[1] - zz[0]) * (max(a_, b_) - s0) / max(s1 - s0, 1e-6))
                    else:
                        base = zz[0] if zz[0] is not None else float(np.min(foot_fn(np.array([a_, b_])))) - 0.15
                    g = ground_low(a_, b_)
                    if base - g > 0.02:
                        floating.append({"line": line, "type": f["type"], "s": round(float(a_), 2), "gap_m": round(base - g, 3)})
                        break
        print(f"{line}: {len(kept)} features ({', '.join(sorted({k['type'] for k in kept}))})", flush=True)
    (OUT / "facade_detail.usda").write_text(f"""#usda 1.0
(
    defaultPrim = "facade_detail"
    doc = "facade_detail.py: the relief the lidar shows on each wall (pilasters, downspouts, plinths, ledges, cornices, windows), kit_fd_* pieces with baked AO, over the layout's wall bays"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "facade_detail"
{{
{text}}}
""")
    for v in feats_all.values():
        for f in v["features"]:
            f.pop("_base", None)
    (OUT / "features.json").write_text(json.dumps({"how": "facade_detail.py: per wall, features in s (m along the wall from f0) and z (m over its foot)", "walls": feats_all}, indent=1))
    (OUT / "openings.json").write_text(json.dumps({"how": "windows found set into each wall (s along it from f0, z over its foot, recess_m measured from the lidar): for the layout's window bays", "windows": openings}, indent=1))
    (OUT / "meta.json").write_text(json.dumps({"counts": counts, "instances": n_inst, "kit_version": KIT_VERSION, "floating": floating}, indent=1))
    print(f"facade detail: {n_inst} pieces; " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    print(f"facade detail not built through recorded vehicles: {len(vehicle_cleared)} " + ", ".join(f"{p_} {t_} ({'/'.join(h_)})" for p_, t_, h_ in vehicle_cleared))
    if floating:
        for x in floating[:20]:
            print(f"  FLOATING {x['type']} on {x['line']} at s {x['s']}: {x['gap_m'] * 100:.0f} cm over the ground")
        raise SystemExit(f"{len(floating)} reliefs stand over the ground (meta.json floating): not published")


if __name__ == "__main__":
    main()
