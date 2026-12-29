"""A look layer with each laid material re-tinted by material_match.py's factors: every piece of that material gets
its primvars:tint (or, without one, its tint reader's fallback) times the factor, as an over in the look layer.

    cd SIM_LIVE/live && python retint.py BASE_LOOK.usda MATCH.json OUT.usda [SCALE]
    scene_ws.py SIM_LIVE --agent ME put look OUT.usda

The overs name each piece, so rerun it after the layout is regenerated (its pieces are new prims).
"""
import json, sys
from pxr import Usd, Sdf, Gf
base, match, out, scale = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
names = {"slab", "asphalt", "wall"}  # curb: its tint did not move its pixels (see SKILL.md)
factors = {r["key"][5:]: r["tint_factor"] for r in json.load(open(match)) if r["key"].startswith("look:") and r["key"][5:] in names}
factors = {k: [1 + scale * (f - 1) for f in v] for k, v in factors.items()}
stage = Usd.Stage.Open("scene.usda")
layer = Sdf.Layer.FindOrOpen(base)
out_layer = Sdf.Layer.CreateAnonymous(".usda")
out_layer.TransferContent(layer)
n = 0
with Sdf.ChangeBlock():
    for p in stage.Traverse():
        if p.GetTypeName() == "Material" and p.GetName() in factors:
            # the piece's own primvars:tint (on the prim above its Looks scope) wins over the reader's fallback
            piece = p.GetParent().GetParent()
            a = piece.GetAttribute("primvars:tint") if piece else None
            name = "primvars:tint"
            if not a or a.Get() is None:
                t = p.GetChild("tint")
                a, name = (t.GetAttribute("inputs:fallback") if t else None), "inputs:fallback"
                if not a or a.Get() is None:
                    continue
            v, f = a.Get(), factors[p.GetName()]
            spec = Sdf.CreatePrimInLayer(out_layer, a.GetPrim().GetPath())
            attr = spec.attributes.get(name) or Sdf.AttributeSpec(spec, name, a.GetTypeName())
            attr.default = Gf.Vec3f(*(min(1.0, v[i] * f[i]) for i in range(3)))
            n += 1
out_layer.Export(out)
print(f"{n} materials re-tinted: {factors}")
