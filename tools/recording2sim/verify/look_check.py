"""One fidelity level, one look: list every visible mesh of a scene whose look breaks its level's rule.

    python look_check.py SCENE.usda --level low|medium|high [--json out.json]
    python look_check.py --consistency ASSET_CACHE_OR_LIVE_DIR --level high [--json out.json]   (matching detail)

low: no visible mesh may have a texture (every material flat). medium/high: every visible mesh must have a textured
material, except glass, chrome and lights (opacity < 1, metallic >= 0.5, emissive, or named glass/window/vitre/lens/light/
lamp: a texture is not what those lack), or explicitly authored `dimos:preserveMaterial` materials (e.g. automotive clearcoat), which are listed as exempt. Collision meshes (under a "collision" scope, or displayOpacity 0) and guides are
not visible. Instance proxies are checked too (library models are instanced). Exit code 1 when anything breaks.
"""

import argparse
import collections
import json
import re
from pathlib import Path
import sys

from pxr import Usd, UsdGeom, UsdShade


def _reaches_texture(inp: UsdShade.Input, depth: int = 0) -> bool:
    """Does this input's connection lead (through any shaders) to a UsdUVTexture with a file?"""
    if depth > 8 or not inp.HasConnectedSource():
        return False
    for src in inp.GetConnectedSources()[0]:
        shader = UsdShade.Shader(src.source.GetPrim())
        if not shader:
            continue
        if shader.GetIdAttr().Get() == "UsdUVTexture":
            f = shader.GetInput("file").Get() if shader.GetInput("file") else None
            if f is not None and str(f.path):
                return True
        if any(_reaches_texture(i, depth + 1) for i in shader.GetInputs()):
            return True
    return False


def material_info(material: UsdShade.Material) -> dict:
    """textured (the surface's color, roughness or normal is wired to a texture), opacity, metallic, emissive."""
    info = {"textured": False, "opacity": 1.0, "metallic": 0.0, "emissive": False,
            "preserve": bool(material.GetPrim().GetAttribute("dimos:preserveMaterial").Get())}
    for prim in Usd.PrimRange(material.GetPrim(), Usd.TraverseInstanceProxies()):
        shader = UsdShade.Shader(prim)
        if not shader or shader.GetIdAttr().Get() != "UsdPreviewSurface":
            continue
        if any(_reaches_texture(i) for i in shader.GetInputs()):
            info["textured"] = True
        for name in ("opacity", "metallic"):
            inp = shader.GetInput(name)
            if inp and not inp.HasConnectedSource() and inp.Get() is not None:
                info[name] = float(inp.Get())
        em = shader.GetInput("emissiveColor")
        if em and (em.HasConnectedSource() or (em.Get() is not None and max(em.Get()) > 0.05)):
            info["emissive"] = True
    return info


def is_glass_or_light(prim, mat) -> bool:
    """Glass and lights by name (car models ship opaque dark glass and lamp materials): they keep their own look.
    "lightgray" and the like are colors, not lights."""
    names = (prim.GetName() + " " + (mat.GetPrim().GetName() if mat else "")).lower()
    names = re.sub(r"light_?(gr[ae]y|blue|green|brown|wood)", "", names)
    return any(k in names for k in ("glass", "window", "vitre", "windshield", "lens", "light", "lamp"))


def visible_meshes(stage):
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        path = str(prim.GetPath())
        if "/collision/" in path or path.endswith("/collider") or "/collider/" in path:
            continue
        img = UsdGeom.Imageable(prim)
        if img.ComputeVisibility() == UsdGeom.Tokens.invisible or img.ComputePurpose() in (UsdGeom.Tokens.guide, UsdGeom.Tokens.proxy):
            continue
        op = UsdGeom.Gprim(prim).GetDisplayOpacityAttr().Get()
        if op is not None and len(op) and max(op) == 0:
            continue
        yield prim


def check(scene: Path, level: str) -> dict:
    stage = Usd.Stage.Open(str(scene))
    cache = {}
    broken, exempt, ok = [], [], 0
    for prim in visible_meshes(stage):
        # a mesh with subsets is judged by each subset's binding, else its own
        subsets = [s.GetPrim() for s in UsdGeom.Subset.GetAllGeomSubsets(UsdGeom.Imageable(prim))]
        for target in subsets or [prim]:
            mat, _ = UsdShade.MaterialBindingAPI(target).ComputeBoundMaterial()
            if not mat and target is not prim:
                mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
            key = str(mat.GetPath()) if mat else None
            if key not in cache:
                cache[key] = material_info(mat) if mat else {"textured": False, "opacity": 1.0, "metallic": 0.0, "emissive": False}
            info = cache[key]
            row = {"prim": str(target.GetPath()), "material": key}
            if level == "low":
                if info["textured"]:
                    broken.append({**row, "why": "textured"})
                else:
                    ok += 1
            elif info["textured"]:
                ok += 1
            elif info.get("preserve", False) or info["opacity"] < 1 or info["metallic"] >= 0.5 or info["emissive"] or is_glass_or_light(prim, mat):
                exempt.append(row)
            else:
                broken.append({**row, "why": "no material" if not mat else "flat material"})
    return {"scene": str(scene), "level": level, "ok": ok, "broken": broken, "exempt": exempt}


def _texture_px(mat) -> int:
    """The pixel count of the texture behind a material's diffuseColor (0 = untextured)."""
    import cv2

    if not mat:
        return 0
    surf = mat.ComputeSurfaceSource()[0]
    inp = surf.GetInput("diffuseColor") if surf else None
    for _ in range(4):
        if not inp or not inp.HasConnectedSource():
            return 0
        sh = UsdShade.Shader(inp.GetConnectedSources()[0][0].source.GetPrim())
        if sh.GetIdAttr().Get() == "UsdUVTexture":
            f = sh.GetInput("file").Get() if sh.GetInput("file") else None
            img = cv2.imread(f.resolvedPath, cv2.IMREAD_UNCHANGED) if f is not None and f.resolvedPath else None
            return 0 if img is None else int(img.shape[0] * img.shape[1])
        inp = next((i for i in sh.GetInputs() if i.HasConnectedSource()), None)
    return 0


def model_parts(stage, root=None) -> list[dict]:
    """A model's visible parts, one per material: triangles, world area (m2), triangles per m2, and texels per metre
    (texture pixels x the share of the texture its st cover, per m2 of surface, square-rooted)."""
    import numpy as np

    parts, px_cache = {}, {}
    xc = UsdGeom.XformCache()
    for prim in visible_meshes(stage):
        if root is not None and not str(prim.GetPath()).startswith(str(root)):
            continue
        mesh = UsdGeom.Mesh(prim)
        pts = mesh.GetPointsAttr().Get()
        counts = mesh.GetFaceVertexCountsAttr().Get()
        idx = mesh.GetFaceVertexIndicesAttr().Get()
        if not pts or not counts:
            continue
        M = np.array(xc.GetLocalToWorldTransform(prim), float)
        P = np.c_[np.array(pts, float), np.ones(len(pts))] @ M
        P = P[:, :3]
        counts, idx = np.array(counts), np.array(idx)
        starts = np.r_[0, np.cumsum(counts)[:-1]]
        tri = np.array([(idx[s], idx[s + k], idx[s + k + 1]) for s, n in zip(starts, counts) for k in range(1, n - 1)])
        if not len(tri):
            continue
        area = float(np.linalg.norm(np.cross(P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]]), axis=1).sum() / 2)
        mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        key = mat.GetPrim().GetName() if mat else "(none)"
        mp = str(mat.GetPath()) if mat else ""
        if mp not in px_cache:
            px_cache[mp] = _texture_px(mat)
        uv_area = 0.0
        st = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
        if px_cache[mp] and st and st.HasValue():
            uv = np.array(st.ComputeFlattened(), float)
            interp = st.GetInterpolation()
            if len(uv):
                fv = uv if interp == "faceVarying" else uv[idx] if interp in ("vertex", "varying") and len(uv) == len(pts) else None
                if fv is not None and len(fv) == len(idx):
                    corner = np.r_[0, np.cumsum(counts)[:-1]]
                    t3 = np.array([(s, s + k, s + k + 1) for s, n in zip(corner, counts) for k in range(1, n - 1)])
                    a, b, c = fv[t3[:, 0]], fv[t3[:, 1]], fv[t3[:, 2]]
                    uv_area = float(np.abs(np.cross(b - a, c - a)).sum() / 2)
        e = parts.setdefault(key, {"material": key, "tris": 0, "area_m2": 0.0, "uv_area": 0.0, "texture_px": px_cache[mp]})
        e["tris"] += len(tri)
        e["area_m2"] += area
        e["uv_area"] += uv_area
    out = []
    for e in parts.values():
        e["tris_per_m2"] = e["tris"] / max(e["area_m2"], 1e-6)
        e["texels_per_m"] = (e["texture_px"] * e["uv_area"] / max(e["area_m2"], 1e-6)) ** 0.5 if e["texture_px"] and e["uv_area"] else None
        out.append(e)
    return out


def consistency(models: dict, level: str, spread: float = 10.0) -> dict:
    """models: name -> USD file. Per model, its parts at `level` (lod variant) and whether they match in detail: parts
    covering 5% or more of its area may differ at most `spread` x in triangles per m2 and in texels per metre. Across
    the models, any whose triangles are over `spread` x the median is an outlier."""
    import numpy as np

    rows = []
    for name, path in sorted(models.items()):
        stage = Usd.Stage.Open(str(path))
        root = stage.GetDefaultPrim()
        vs = root.GetVariantSets() if root else None
        if vs and "lod" in vs.GetNames():
            opts = vs.GetVariantSet("lod").GetVariantNames()
            pick = level if level in opts else None
            if pick is None:
                continue
            vs.GetVariantSet("lod").SetVariantSelection(pick)
        parts = model_parts(stage)
        if not parts:
            continue
        total = sum(p["area_m2"] for p in parts)
        big = [p for p in parts if p["area_m2"] >= 0.05 * total]
        dens = [p["tris_per_m2"] for p in big]
        tex = [p["texels_per_m"] for p in big if p["texels_per_m"]]
        row = {"model": name, "tris": sum(p["tris"] for p in parts), "area_m2": round(total, 2),
               "tri_spread": round(max(dens) / max(min(dens), 1e-9), 1) if dens else 1.0,
               "texel_spread": round(max(tex) / max(min(tex), 1e-9), 1) if len(tex) > 1 else 1.0,
               "parts": [{k: (round(v, 1) if isinstance(v, float) else v) for k, v in p.items() if k != "uv_area"} for p in sorted(big, key=lambda p: -p["tris_per_m2"])]}
        why = []
        if row["tri_spread"] > spread:
            why.append(f"parts differ {row['tri_spread']}x in triangles per m2")
        if row["texel_spread"] > spread:
            why.append(f"parts differ {row['texel_spread']}x in texels per m")
        row["why"] = why
        rows.append(row)
    med = float(np.median([r["tris"] for r in rows])) if rows else 0.0
    for r in rows:
        if med and r["tris"] > spread * med:
            r["why"].append(f"{r['tris']:,} triangles, {r['tris'] / med:.0f}x the {level} median ({med:,.0f})")
    return {"level": level, "median_tris": med, "models": rows, "flagged": [r for r in rows if r["why"]]}


def models_in(target: Path) -> dict:
    """The models to check: an asset cache folder's <asset>/model.usda, or a live scene's library models and its
    code-built objects (live/library/*/model.usda, live/objects/obj*.usda)."""
    if (target / "library").is_dir() and (target / "objects").is_dir():
        found = {f"library/{d.name}": d / "model.usda" for d in sorted((target / "library").iterdir()) if (d / "model.usda").exists()}
        found.update({f"objects/{f.stem}": f for f in sorted((target / "objects").glob("obj*.usda"))
                      if "/library/" not in f.read_text()[:20000]})
        return found
    return {d.name: d / "model.usda" for d in sorted(target.iterdir()) if (d / "model.usda").exists()}


if __name__ == "__main__" and "--consistency" in sys.argv:
    parser = argparse.ArgumentParser(description="per-model detail consistency: python look_check.py --consistency TARGET --level high [--json out.json]; "
                                                 "TARGET = the asset cache (~/.cache/recording2sim/assets) or a live scene's folder (sim_live/live)")
    parser.add_argument("--consistency", type=Path, required=True)
    parser.add_argument("--level", choices=["low", "medium", "high"], required=True)
    parser.add_argument("--spread", type=float, default=10.0)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    result = consistency(models_in(args.consistency.expanduser()), args.level, args.spread)
    print(f"{args.level}: {len(result['models'])} models, median {result['median_tris']:,.0f} triangles; {len(result['flagged'])} flagged")
    for r in result["flagged"]:
        print(f"  {r['model']}: {'; '.join(r['why'])}")
        for p in r["parts"][:4]:
            print(f"      {p['material']:<34} {p['tris']:>8,} tris  {p['area_m2']:>7.2f} m2  {p['tris_per_m2']:>9,.0f}/m2  texels/m {p['texels_per_m']}")
    if args.json:
        args.json.write_text(json.dumps(result, indent=1))
    sys.exit(1 if result["flagged"] else 0)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scene", type=Path)
    parser.add_argument("--level", choices=["low", "medium", "high"], required=True)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    result = check(args.scene, args.level)
    group = lambda p: "/".join(p.split("/")[:4])  # /scene/<category>/<thing>
    by_thing = collections.Counter(group(b["prim"]) for b in result["broken"])
    print(f"{args.level}: {result['ok']} meshes ok, {len(result['broken'])} break the rule, {len(result['exempt'])} exempt (glass/chrome/lights)")
    for thing, n in by_thing.most_common(40):
        example = next(b for b in result["broken"] if group(b["prim"]) == thing)
        print(f"  {thing}: {n} ({example.get('why', 'textured')}, e.g. {example['prim'].split('/')[-1]} -> {example['material']})")
    if args.json:
        args.json.write_text(json.dumps(result, indent=1))
    sys.exit(1 if result["broken"] else 0)
