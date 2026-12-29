"""A library model's render gain per material, in the model itself (the asset cache's USD), so every placed copy and
every scene gets it: the material's diffuse texture is scaled by a UsdPrimvarReader_float3 whose fallback is the gain
(varname <material>_gain, which no mesh sets). A reader, not a constant scale: the sim camera multiplies a texture
only by a primvar reader's value. The gain comes from recording2sim_sky material_match.py (real / sim, per channel,
linear light) and is recorded in the model's meta.json "render_gain" with where it was measured.

    python model_gain.py ASSET MATERIAL R G B [--measured "sim_live v440, 5 viewframes"]

Then `scene_ws.py SIM_LIVE model-sync ASSET` (lease model:ASSET) puts it in a live scene. A material whose texture
scale is already a per-object color (body_color) is refused: its color is the object's decision.
"""

import argparse
import json
import os
from pathlib import Path

from pxr import Gf, Sdf

ASSETS = Path.home() / ".cache" / "recording2sim" / "assets"

parser = argparse.ArgumentParser()
parser.add_argument("asset")
parser.add_argument("material")
parser.add_argument("rgb", type=float, nargs=3)
parser.add_argument("--measured", default="")
parser.add_argument("--bake", action="store_true", help="scale a copy of the texture (<file>_gain.png, the original kept) instead of a reader: "
                    "for a material the camera draws without its tint (alpha-cut leaves: planter_box's Leaf_v4_Mat ignored a reader)")
a = parser.parse_args()

folder = (ASSETS / a.asset).resolve()
files = [f for f in (folder / "model_high.usda", folder / "model.usda") if f.exists()]
done = None
for f in files:
    layer = Sdf.Layer.OpenAsAnonymous(str(f))
    mats = []
    layer.Traverse("/", lambda p: mats.append(p) if p.IsPrimPath() and p.name == a.material and layer.GetPrimAtPath(p).typeName == "Material" else None)
    for mp in mats:
        surface = next((c for c in layer.GetPrimAtPath(mp).nameChildren
                        if c.attributes.get("info:id") and c.attributes["info:id"].default == "UsdPreviewSurface"), None)
        diffuse = surface.attributes.get("inputs:diffuseColor") if surface else None
        targets = list(diffuse.connectionPathList.GetAddedOrExplicitItems()) if diffuse else []
        if not targets:
            raise SystemExit(f"{f.name} {mp}: diffuseColor is not a texture")
        tex = layer.GetPrimAtPath(targets[0].GetPrimPath())
        if a.bake:
            import cv2
            import numpy as np

            file_attr = tex.attributes["inputs:file"]
            orig = file_attr.default.path
            if orig.endswith("_gain.png"):
                orig = orig[: -len("_gain.png")] + ".png"
            src_png = (f.parent / orig).resolve()
            img = cv2.imread(str(src_png), cv2.IMREAD_UNCHANGED)
            lin = (img[..., :3].astype(np.float32) / 255.0)
            lin = np.where(lin <= 0.04045, lin / 12.92, ((lin + 0.055) / 1.055) ** 2.4) * np.array(a.rgb[::-1], np.float32)
            srgb = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.clip(lin, 0, 1) ** (1 / 2.4) - 0.055)
            img[..., :3] = np.clip(srgb * 255 + 0.5, 0, 255).astype(img.dtype)
            out_png = src_png.with_name(src_png.stem + "_gain.png")
            cv2.imwrite(str(out_png), img)
            file_attr.default = Sdf.AssetPath(str(Path(orig).with_name(Path(orig).stem + "_gain.png")))
            done = f
            continue
        scale = tex.attributes.get("inputs:scale") or Sdf.AttributeSpec(tex, "inputs:scale", Sdf.ValueTypeNames.Float4)
        conns = list(scale.connectionPathList.GetAddedOrExplicitItems())
        reader_path = mp.AppendChild(f"{a.material}_gain")
        if conns and conns[0].GetPrimPath() != reader_path:
            raise SystemExit(f"{f.name} {mp}: its texture scale is already {conns[0]} (a per-object color): set the color in the decisions")
        reader = layer.GetPrimAtPath(reader_path) or Sdf.PrimSpec(layer.GetPrimAtPath(mp), reader_path.name, Sdf.SpecifierDef, "Shader")
        for name, typ, val, var in (("info:id", Sdf.ValueTypeNames.Token, "UsdPrimvarReader_float3", Sdf.VariabilityUniform),
                                    ("inputs:varname", Sdf.ValueTypeNames.String, f"{a.material}_gain", Sdf.VariabilityVarying),
                                    ("inputs:fallback", Sdf.ValueTypeNames.Float3, Gf.Vec3f(*a.rgb), Sdf.VariabilityVarying)):
            (reader.attributes.get(name) or Sdf.AttributeSpec(reader, name, typ, variability=var)).default = val
        if "outputs:result" not in reader.attributes:
            Sdf.AttributeSpec(reader, "outputs:result", Sdf.ValueTypeNames.Float3)
        scale.default = Gf.Vec4f(*a.rgb, 1.0)  # the value too: texture mean x scale is the low level's flat color
        scale.connectionPathList.explicitItems = [reader_path.AppendProperty("outputs:result")]
        done = f
    if mats:
        tmp = f.with_name(f".{f.name}.{os.getpid()}.tmp")
        tmp.write_text(layer.ExportToString())
        os.replace(tmp, f)
if done is None:
    raise SystemExit(f"no Material {a.material} in {[f.name for f in files]}")
meta_path = folder / "meta.json"
meta = json.loads(meta_path.read_text())
meta.setdefault("render_gain", {})[a.material] = {"rgb": a.rgb, "measured": a.measured, "how": "baked texture copy" if a.bake else "texture scale reader"}
tmp = meta_path.with_name(f".meta.json.{os.getpid()}.tmp")
tmp.write_text(json.dumps(meta, indent=1))
os.replace(tmp, meta_path)
print(f"{a.asset} {a.material}: render gain {a.rgb} ({done.name}, meta.json render_gain)")
