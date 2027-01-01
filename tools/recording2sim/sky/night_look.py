"""The night look layer of a live recording2sim scene (sim_live, recording2sim/SKILL.md "One live scene"): the
camera's grade on its RenderSettings, and the street lights: a downward spot lamp (DiskLight with a cone) at each
street lamp's head, its head glowing, the camera's night lighting knobs (sceneLamps, glow sprites, bloom), and the
sky's ambient scaled so the lamps carry the street (night_fit.py fits it, the lamps and the glow to the real frames).

    python night_look.py SIM_LIVE OUT.usda [--grade C S V] [--lamp INTENSITY CONE SOFTNESS] [--ambient F] ...
    scene_ws.py SIM_LIVE --agent ME put look OUT.usda

Lamp heads come from the placed library models (live/objects/index.json "library": asset and world matrix) whose
meta.json names a "head" point (model units): the head is that point through the placement's matrix, so lamps,
glowing heads and the model's own lamp housing coincide. A bare pole (no head in its model) gets no light.
"""

import argparse
import json
import re
from pathlib import Path

import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
from object_names import prim_name  # noqa: E402


def street_lamps(live: Path) -> list[tuple[str, np.ndarray]]:
    """(the lamp object's prim name, e.g. street_lamp_obj0018, lamp head position in the world) for every placed library
    model with a head point."""
    heads = []
    for entry in json.loads((live / "objects" / "index.json").read_text()):
        for placed in entry.get("library", []):
            meta = live / "library" / placed["asset"] / "meta.json"
            head = json.loads(meta.read_text()).get("head") if meta.exists() else None
            if head is None:
                continue
            world = np.array(placed["matrix"], float) @ np.array([*head, 1.0])
            heads.append((prim_name(entry, live / "library"), world[:3]))
    return heads


def sky_intensity(live: Path) -> float:
    """The sky DomeLight's intensity in the sky layer (what --ambient scales)."""
    found = re.search(r"float inputs:intensity = ([0-9.eE+-]+)", (live / "layers" / "sky.usda").read_text())
    return float(found.group(1)) if found else 1.0


def material(name: str, emission, opacity: float) -> str:
    e = ", ".join(f"{c:g}" for c in emission)
    return f'''        def Material "{name}"
        {{
            token outputs:surface.connect = </dimpi5_loop/night/materials/{name}/surface.outputs:surface>
            def Shader "surface"
            {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0, 0, 0)
                color3f inputs:emissiveColor = ({e})
                float inputs:opacity = {opacity:g}
                float inputs:roughness = 1
                token outputs:surface
            }}
        }}
'''


def visual(kind: str, name: str, at, mat: str, extra: str) -> str:
    """A drawn-only gprim: no collision (mjc:contype 0), bound to `mat`."""
    return f'''        def {kind} "{name}" (
            prepend apiSchemas = ["MaterialBindingAPI"]
        )
        {{
{extra}            int mjc:contype = 0
            int mjc:conaffinity = 0
            rel material:binding = </dimpi5_loop/night/materials/{mat}>
            double3 xformOp:translate = ({at[0]:.3f}, {at[1]:.3f}, {at[2]:.3f})
            uniform token[] xformOpOrder = ["xformOp:translate"]
        }}
'''


def block(text: str, header: str) -> tuple[int, int] | None:
    """The span of the prim block starting at `header` (its line through its closing brace), by brace matching."""
    start = text.find(header)
    if start < 0:
        return None
    open_at = text.index("{", start)
    depth, at = 0, open_at
    while True:
        if text[at] == "{":
            depth += 1
        elif text[at] == "}":
            depth -= 1
            if depth == 0:
                end = text.index("\n", at) + 1
                return text.rfind("\n", 0, start) + 1, end
        at += 1


def put(text: str, header: str, new: str, after: str) -> str:
    """`text` with the block at `header` replaced by `new`, or `new` inserted after the block at `after`."""
    span = block(text, header)
    if span:
        return text[:span[0]] + new + text[span[1]:]
    end = block(text, after)[1]
    return text[:end] + "\n" + new + text[end:]


def settings(text: str, values: dict[str, str]) -> str:
    """The RenderSettings "look" block with each `values` attribute (full declaration) set, others kept."""
    start, end = block(text, 'def RenderSettings "look"')
    body = text[start:end]
    for name, decl in values.items():
        line = f"        {decl}\n"
        found = re.search(rf"^ *custom [^\n]* {re.escape(name)} = [^\n]*\n", body, re.M)
        body = body[:found.start()] + line + body[found.end():] if found else body[:body.rindex("    }")] + line + body[body.rindex("    }"):]
    return text[:start] + body + text[end:]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sim_live", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--base", type=Path, help="the look layer to edit (default: the live one); everything but the "
                        "night lighting knobs, the lamps, the glowing heads and the sky override is kept")
    parser.add_argument("--color", type=float, nargs=3, default=[1.0, 0.93, 0.82], help="the lamps' light (white LED)")
    parser.add_argument("--lamp", type=float, nargs=3, default=[785.0, 70.0, 0.4], metavar=("INTENSITY", "CONE", "SOFTNESS"),
                        help="each street lamp: intensity (a normalized DiskLight's in Cycles' units, as usdcam 3cc1035+ reads it, before the camera's exposure), "
                             "cone half-angle (deg) and its soft share (a cobra head's wide throw)")
    parser.add_argument("--lamp-drop", type=float, default=0.15, help="the light sits this far below the head point, under its housing")
    parser.add_argument("--head", type=float, default=12.0, help="the lamp head's glow (emission); 0: none")
    parser.add_argument("--head-radius", type=float, default=0.1)
    parser.add_argument("--ambient", type=float, default=1.0, help="scale the sky layer's DomeLight intensity (the street's ambient)")
    parser.add_argument("--glow", type=float, nargs=2, default=[0.02, 0.1], metavar=("STRENGTH", "SIZE"),
                        help="usdcam's glow sprite at each lamp: brightness share and radius (m); bloom makes the halo")
    parser.add_argument("--bloom", type=float, nargs=2, default=[0.25, 1.5], metavar=("STRENGTH", "THRESHOLD"))
    parser.add_argument("--lamp-shadows", type=int, default=2, help="spot lamps with shadow maps (usdcam lampShadows)")
    parser.add_argument("--ground-albedo", type=float, required=True,
                        help="what shiny surfaces reflect below the horizon: a ground of this albedo (usdcam groundAlbedo), not the sky "
                             "layer's bright floor band, which only carries ambient light; night_fit.py measures it from the scene's ground")
    parser.add_argument("--ground-albedo-source", default="night_fit.py", help="where the albedo came from, recorded in the layer")
    args = parser.parse_args()

    live = args.sim_live / "live"
    lamps = street_lamps(live)
    color = np.array(args.color)
    c = ", ".join(f"{v:g}" for v in color)
    e = ", ".join(f"{v * args.head:g}" for v in color)
    heads, lights = [], []
    for name, head in lamps:
        if args.head > 0:
            heads.append(visual("Sphere", f"{name}_head", head, "head", f"            double radius = {args.head_radius:g}\n"))
        at = head - np.array([0, 0, args.lamp_drop])
        lights.append(f'''        def DiskLight "{name}"
        {{
            float inputs:intensity = {args.lamp[0]:g}
            bool inputs:normalize = 1
            float inputs:radius = 0.15
            color3f inputs:color = ({c})
            float inputs:shaping:cone:angle = {args.lamp[1]:g}
            float inputs:shaping:cone:softness = {args.lamp[2]:g}
            double3 xformOp:translate = ({at[0]:.3f}, {at[1]:.3f}, {at[2]:.3f})
            uniform token[] xformOpOrder = ["xformOp:translate"]
        }}
''')
    text = (args.base or live / "layers" / "look.usda").read_text()
    text = settings(text, {
        "dimos:look:sceneLamps": "custom bool dimos:look:sceneLamps = 1",
        "dimos:look:lampGlow": f"custom float dimos:look:lampGlow = {args.glow[0]:g}",
        "dimos:look:lampGlowSize": f"custom float dimos:look:lampGlowSize = {args.glow[1]:g}",
        "dimos:look:bloom": f"custom float dimos:look:bloom = {args.bloom[0]:g}",
        "dimos:look:bloomThreshold": f"custom float dimos:look:bloomThreshold = {args.bloom[1]:g}",
        "dimos:look:lampShadows": f"custom float dimos:look:lampShadows = {args.lamp_shadows:g}",
        "dimos:look:groundAlbedo": f"custom color3f dimos:look:groundAlbedo = ({args.ground_albedo:g}, {args.ground_albedo:g}, {args.ground_albedo:g})",
        "dimos:look:groundAlbedoSource": f'custom string dimos:look:groundAlbedoSource = "{args.ground_albedo_source}"',
    })
    text = put(text, '    def Scope "lamps"', f'''    def Scope "lamps" (
        doc = "one downward spot lamp per street lamp, at its model's head point (night_look.py)"
    )
    {{
{"".join(lights)}    }}
''', '    def RenderSettings "look"')
    text = put(text, '    def Scope "night"', f'''    def Scope "night" (
        doc = "the street lamps' heads glowing, at their models' head points (night_look.py)"
    )
    {{
        def Scope "materials"
        {{
{material("head", color * args.head, 1.0) if args.head > 0 else ""}        }}

{"".join(heads)}    }}
''', '    def Scope "lamps"')
    text = put(text, '    over "sky"', f'''    over "sky" (
        doc = "the night's ambient: the sky layer's dome x{args.ambient:g}, so the street lamps carry the street (night_fit.py)"
    )
    {{
        float inputs:intensity = {sky_intensity(live) * args.ambient:g}
    }}
''', '    def Scope "night"')
    args.out.write_text(text)
    print(f"wrote {args.out}: {len(lamps)} street lamps, ambient x{args.ambient:g}")
