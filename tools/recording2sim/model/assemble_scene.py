"""One sim2 scene from the modelled pieces: model/ground, model/facades and model/objects referenced from one
scene.usda (each prim naming a file declares its sha256, as a served scene must), spawn points on the walked path (the
robot near the start, walkers spread along the walk with routes that follow it), a dome light, and the physics scene.
Coordinates stay in the map's odom frame. Writes <out>/{scene.usda, routes.json, ground/, facades/, objects/}.

usage: python assemble_scene.py <sim_build> <out> [--name dimpi5_loop] [--walkers 4]
(run with the dimos venv's python: it uses dimos.robot.assets.model.UsdModel)
"""

import argparse
import json
import os
from pathlib import Path
import shutil

import cv2
import numpy as np

from dimos.robot.assets.model import UsdModel

parser = argparse.ArgumentParser()
parser.add_argument("sim_build", type=Path)
parser.add_argument("out", type=Path)
parser.add_argument("--name", default="dimpi5_loop", help="the scene's root prim (spawn paths are <name>/spawns/...)")
parser.add_argument("--walkers", type=int, default=4)
parser.add_argument("--route-length", type=float, default=9.0)
parser.add_argument("--camera-height", type=float, default=1.26, help="camera above the ground on the walk (m)")
parser.add_argument("--dome", type=float, default=1.15,
                    help="ambient light the dome gives a surface (its mean radiance's luminance): through AgX and the --grade, "
                         "1.15 puts the pavement at the real night frames' ~140/255 (1.3 ungraded; ~0.7 with lamps at 250)")
parser.add_argument("--grade", type=float, nargs=3, default=[1.7, 0.85, 0.3], metavar=("CONTRAST", "SATURATION", "VIGNETTE"),
                    help="the scene's look after AgX, matched to the phone's night frames: contrast about middle grey and "
                         "saturation in AgX's log encoding, and the light's falloff at the corners (1 1 0: plain AgX)")
parser.add_argument("--tone-map", default="agx", choices=["agx", "neutral", "linear", "none"],
                    help="the scene's tone curve (a RenderSettings the sim camera reads): agx rolls highlights off as a "
                         "phone's curve does; with none the camera writes linear light clipped at 1 (MuJoCo's look)")
parser.add_argument("--lamp-intensity", type=float, default=0.0,
                    help="opt-in street lamps: each lamp head's light straight down (a DiskLight, normalized; about this "
                         "over the head's height squared on the pavement under it, on top of --dome); 250 with --dome 0.7 "
                         "gives pools of light; 0 (default): no lamps, they cost a loop step per lamp per pixel")
parser.add_argument("--lamp-color", type=float, nargs=3, default=[1.0, 0.93, 0.82],
                    help="the lamps' color: white LED cobra heads (4000 K) as most of SF; sodium is about 1.0 0.6 0.25")
parser.add_argument("--lamp-cone", type=float, nargs=2, default=[70.0, 0.4], metavar=("ANGLE", "SOFTNESS"),
                    help="the lamps' cone half-angle (degrees) and the share of it that fades")
parser.add_argument("--sky", default=os.environ.get("RECORDING2SIM_SKY", "shanghai_bund"),
                    help="the dome's sky: a Poly Haven HDRI id (fetched to ~/.cache/recording2sim/skies), an .hdr/.exr "
                         "path, or 'gradient' (a drawn night gradient); see recording2sim_sky/SKILL.md")
parser.add_argument("--sky-yaw", type=float, default=324.0,
                    help="the sky turned about up (degrees); 324 puts shanghai_bund's skyline down aic_loop1's streets")
parser.add_argument("--sky-mode", choices=["skyline", "gradient", "whole"], default="skyline",
                    help="skyline: the HDRI's far city on the horizon, nothing nearer (--sky-skyline, --sky-dim); "
                         "gradient: only its sky's gradient (--sky-horizon); whole: the HDRI as it is")
parser.add_argument("--sky-horizon", type=float, default=3.0,
                    help="gradient mode: keep only the HDRI's sky above this elevation (degrees) as its rows' median "
                         "(lamps, buildings, trees gone), haze below, so its own streets never stand at street level")
parser.add_argument("--sky-skyline", type=float, nargs=2, metavar=("HORIZON", "SCALE"), default=[0.0, 0.6],
                    help="skyline mode: keep the HDRI's far city above its horizon HORIZON (degrees, below 0 from "
                         "a rooftop or hill), scaled SCALE (under 1 = lower, reads farther), nothing below it")
parser.add_argument("--sky-dim", type=float, default=0.15,
                    help="skyline mode: the city's light over the sky's own glow, times this (the glow is kept)")
parser.add_argument("--sky-exposure", type=float, default=-1.0,
                    help="skyline mode: the whole sky and skyline in stops (e.g. -4 turns a dusk HDRI into night); "
                         "the ambient light stays --dome")
parser.add_argument("--ambient-color", type=float, nargs=3, default=[0.95, 1.0, 1.08],
                    help="the ambient light's tint (scaled to --dome luminance), from the real frames' lit ground")
parser.add_argument("--no-layout", action="store_true", help="use model/ground and model/facades even when model/layout exists")
parser.add_argument("--no-traffic", action="store_true", help="leave out the traffic layer (recording2sim_traffic: lanes, walkways, parking spots)")
args = parser.parse_args()

model = args.sim_build / "model"
out = args.out
if out.exists():
    shutil.rmtree(out)
out.mkdir(parents=True)
for part, patterns in (("ground", ("*.usda", "*.png")), ("facades", ("*.usda", "*.png")), ("objects", ("*.usda", "tex_*"))):
    (out / part).mkdir()
    for pattern in patterns:
        for f in (model / part).glob(pattern):
            shutil.copy2(f, out / part / f.name)
# the kit layout (layout.py): laid pieces replace the ground terrain, and the facades when it laid walls
layout = model / "layout" / "layout.usda"
use_layout = layout.exists() and not args.no_layout
layout_walls = use_layout and json.loads((model / "layout" / "meta.json").read_text()).get("counts", {}).get("wall", 0) > 0
if use_layout:
    shutil.copytree(model / "layout", out / "layout", ignore=lambda d, names: [n for n in names if n.endswith(".json") or (Path(d) == model / "layout" and n.endswith(".png"))])
    if layout_walls:
        shutil.rmtree(out / "facades")
        (out / "facades").mkdir()
# the library models the objects reference (their USD as it ships, levels of detail, textures)
if (model / "library").exists():
    # re-synced from the asset cache first: an edit to a model's USD there reaches the scene without a rebuild
    import library as lib
    from object_models import sync_library_model

    for target in (model / "library").iterdir():
        if (lib.ASSETS / target.name).is_dir():
            sync_library_model((lib.ASSETS / target.name).resolve(), target)
    shutil.copytree(model / "library", out / "library")


# one fidelity level for the whole scene (RECORDING2SIM_LOD=low|medium|high, default high): scene_looks.py selects it on
# every prim with a lod variant set and makes the looks match (low = flat colors, no textures; else textured)
LOD = os.environ.get("RECORDING2SIM_LOD", "high")


# the sky (recording2sim_sky/SKILL.md): an HDRI on the dome, which the camera draws behind everything and lights every
# surface with by its mean; intensity scales it so that mean gives the --dome ambient (luminance). Low: no texture,
# the dome a flat color of that mean (the same ambient).
import sys  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sky"))
import skies  # noqa: E402

if args.sky == "gradient":
    # a drawn night sky (near black, a little city glow at the horizon), 8-bit sRGB
    rows = np.linspace(0, 1, 64)[:, None]
    glow = np.clip((rows - 0.30) / 0.2, 0, 1)
    gradient = (np.array([8, 9, 14]) * (1 - glow) + np.array([38, 32, 30]) * glow)[:, None, :].repeat(128, 1)
    sky_file = out / "sky.png"
    cv2.imwrite(str(sky_file), gradient[..., ::-1].astype(np.uint8))
    sky_mean = ((gradient.reshape(-1, 3).mean(0) / 255) ** 2.2)
else:
    source = Path(args.sky).expanduser() if Path(args.sky).suffix in (".hdr", ".exr") else skies.fetch(args.sky)
    sky_file = out / "sky.hdr"
    if args.sky_mode == "whole":
        shutil.copy2(source, sky_file)
    else:
        # the sky keeps the brightness the whole HDRI gives it; the light it sheds is --ambient-color
        whole = skies.mean_radiance(source)
        tint = np.array(args.ambient_color) / np.dot(args.ambient_color, [0.2126, 0.7152, 0.0722])
        ambient = tint * np.dot(whole, [0.2126, 0.7152, 0.0722])
        cleaned = (skies.skyline(skies.read_hdr(source), ambient, *args.sky_skyline, dim=args.sky_dim,
                                 exposure=args.sky_exposure)
                   if args.sky_mode == "skyline" else skies.sky_only(skies.read_hdr(source), ambient, args.sky_horizon))
        cv2.imwrite(str(sky_file), np.ascontiguousarray(cleaned[..., ::-1]))
    sky_mean = skies.mean_radiance(sky_file)
sky_luminance = float(np.dot(sky_mean, [0.2126, 0.7152, 0.0722]))
if LOD == "low":
    sky_inputs = (f"        color3f inputs:color = ({', '.join(f'{c / sky_luminance:.4f}' for c in sky_mean)})\n"
                  f"        float inputs:intensity = {args.dome}\n")
else:
    sky_inputs = (f"        float inputs:intensity = {args.dome / sky_luminance:.5g}\n"
                  f"        asset inputs:texture:file = @{sky_file.name}@\n"
                  f'        token inputs:texture:format = "latlong"\n')


def street_lamps(index: Path) -> list[tuple[str, np.ndarray]]:
    """(object id, lamp head position) for every placed pole with an arm (a street lamp, a signal on a lamp's arm), its
    head at the arm's end just under the pole's top, turned by the object's yaw; and every armless pole 5.5 m or taller
    (most are light poles whose arm the map missed), its head at its top."""
    if not index.exists():
        return []
    heads = []
    for entry in json.loads(index.read_text()):
        dec = entry.get("decision", {})
        if entry.get("build") != "pole" or not (dec.get("arm") or dec.get("height", 0) >= 5.5):
            continue
        x, y, z, yaw = entry["pose"]
        reach, up = float(dec.get("arm", 0.0)), float(dec.get("height", 6.0)) - 0.3
        heads.append((entry["id"], np.array([x + reach * np.cos(yaw), y + reach * np.sin(yaw), z + up])))
    return heads


def ref(name: str, path: str, label: str | None = None) -> str:
    """A prim referencing `path`; with `label`, its semantic class (UsdSemantics: what a camera's segmentation names it)."""
    if label is None:
        return f'        def Xform "{name}" (\n            prepend references = @{path}@\n        )\n        {{\n        }}\n'
    return (f'        def Xform "{name}" (\n            prepend apiSchemas = ["SemanticsLabelsAPI:class"]\n            prepend references = @{path}@\n        )\n'
            f'        {{\n            token[] semantics:labels:class = ["{label}"]\n        }}\n')


facades = sorted(p.stem for p in (out / "facades").glob("f*.usda"))
# the objects the last build placed (its index.json), not every file in the folder: an object a later build dropped
# or merged (vf18's pillar obj0038, merged into obj0052) left its old .usda behind, and it stood over the bins
placed = model / "objects" / "index.json"
sys.path.insert(0, str(Path(__file__).parent))
from object_names import kind_of, prim_name  # noqa: E402

# each object's prim named <kind>_<id> (object_names), its id kept as customData
objects = ({m["id"]: prim_name(m, model / "library") for m in json.loads(placed.read_text())} if placed.exists()
           else {p.stem: p.stem for p in (out / "objects").glob("obj*.usda")})
# and its semantic class: what it is (its kind), "object" when the index does not say
kinds = ({m["id"]: kind_of(m, model / "library") for m in json.loads(placed.read_text())} if placed.exists() else {})

# spawn points on the walked path, on the ground there
traj = np.load(args.sim_build / "traj.npz")
path = traj["T_map_cam"][:, :3, 3].copy()
path[:, 2] -= args.camera_height
walked = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1))])
g = np.load(args.sim_build / "ground.npz")
height, cell, origin = g["height"], float(g["cell"]), g["origin_xy"].astype(float)


def ground_at(xy, fallback):
    i, j = np.floor((np.asarray(xy) - origin) / cell).astype(int)
    if 0 <= i < height.shape[0] and 0 <= j < height.shape[1] and not np.isnan(height[i, j]):
        return float(height[i, j])
    return float(fallback)


SPAWN = """        def Xform "{name}" (
            prepend apiSchemas = ["DimosSpawnAPI"]
        )
        {{
            double3 xformOp:translate = ({x:.3f}, {y:.3f}, {z:.3f})
            uniform token[] xformOpOrder = ["xformOp:translate"]

            def Cube "volume"
            {{
                uniform token purpose = "guide"
                double size = 1
                double3 xformOp:translate = (0, 0, {vz:.3f})
                float3 xformOp:scale = ({vx:.3f}, {vx:.3f}, {vh:.3f})
                uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
            }}
        }}
"""
spawns, routes = [], {}


def spawn_at(name, index, size, tall):
    x, y, z = path[index]
    z = ground_at((x, y), z)
    spawns.append(SPAWN.format(name=name, x=x, y=y, z=z + 0.02, vz=tall / 2, vx=size, vh=tall))
    return x, y


total = walked[-1]
spawn_at("robot", int(np.searchsorted(walked, min(2.0, total))), 1.0, 2.0)
for p in range(args.walkers):
    start = max(total * (p + 1) / (args.walkers + 1) - args.route_length / 2, 0.0)
    a = int(np.searchsorted(walked, start))
    b = int(np.searchsorted(walked, min(start + args.route_length, total)))
    sx, sy = spawn_at(f"walker_{p}", a, 0.8, 1.9)
    picks = np.searchsorted(walked, np.arange(walked[a], walked[b], 1.5))
    routes[f"walker_{p}"] = [(round(float(path[k, 0] - sx), 2), round(float(path[k, 1] - sy), 2)) for k in picks]

# street light: a downward cone of light at each modelled lamp head (pools of light, darker between); the camera
# draws them when the scene's RenderSettings say sceneLamps
lamps = [] if args.lamp_intensity <= 0 else [
    f'        def DiskLight "{oid}_lamp"\n        {{\n'
    f'            float inputs:intensity = {args.lamp_intensity}\n            bool inputs:normalize = true\n'
    f'            color3f inputs:color = ({", ".join(f"{c:g}" for c in args.lamp_color)})\n            float inputs:radius = 0.2\n'
    f'            float inputs:shaping:cone:angle = {args.lamp_cone[0]:g}\n'
    f'            float inputs:shaping:cone:softness = {args.lamp_cone[1]:g}\n'
    f'            double3 xformOp:translate = ({head[0]:.3f}, {head[1]:.3f}, {head[2]:.3f})\n'
    f'            uniform token[] xformOpOrder = ["xformOp:translate"]\n        }}\n'
    for oid, head in street_lamps(placed)]
doc = f"The loop around the block as models made from the recording: the walked ground (terrain with curbs, painted from the camera), {len(facades)} building faces painted from the keyframes, {len(objects)} objects each modelled from its photos and placed on its map points"
(out / "scene.usda").write_text(f"""#usda 1.0
(
    defaultPrim = "{args.name}"
    doc = "{doc}"
    kilogramsPerUnit = 1
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "{args.name}" (
    kind = "component"
)
{{
    def Scope "ground"
    {{
{ref("laid", "layout/layout.usda") if use_layout else ref("terrain", "ground/ground.usda", "ground")}    }}

    def Scope "walls"
    {{
{"".join(ref(f, f"facades/{f}.usda", "building") for f in facades)}    }}

    def Scope "things"
    {{
{"".join(ref(objects[o], f"objects/{o}.usda", kinds.get(o, "object")).replace("            prepend", f'            customData = {{\n                string id = "{o}"\n            }}\n            prepend', 1) for o in sorted(objects))}    }}

    def Scope "spawns"
    {{
{"".join(spawns)}    }}

    def RenderSettings "look"
    {{
        custom token dimos:look:toneMap = "{args.tone_map}"
        custom float dimos:look:agxContrast = {args.grade[0]}
        custom float dimos:look:agxSaturation = {args.grade[1]}
        custom float dimos:look:vignette = {args.grade[2]}
        custom bool dimos:look:sceneLamps = {"true" if lamps else "false"}
    }}

    def Scope "lamps"
    {{
{"".join(lamps)}    }}

    def DomeLight "sky"
    {{
{sky_inputs}        # a DomeLight's pole is its +Y: turned onto the stage's up (+Z), then about it
        float3 xformOp:rotateXYZ = (90, 0, {args.sky_yaw})
        uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]
    }}
}}

def PhysicsScene "PhysicsScene"
{{
    vector3f physics:gravityDirection = (0, 0, -1)
    float physics:gravityMagnitude = 9.81
}}
""")
scene = out / "scene.usda"
# one look per level over the whole scene (scene_looks.py): low = flat colors only, medium/high = textured everywhere
import sys  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from scene_looks import apply as apply_looks  # noqa: E402

builds = {e["id"]: e["build"] for e in json.loads(placed.read_text())} if placed.exists() else {}
builds.update({objects[k]: b for k, b in builds.items() if k in objects})
print(f"looks ({LOD}): {apply_looks(scene, LOD, builds)}")
scene.write_text(UsdModel.from_file(scene).with_hashes().usd)
(out / "routes.json").write_text(json.dumps(routes, indent=1))
print(f"wrote {scene}: {len(facades)} facades, {len(objects)} objects, robot + {args.walkers} walkers")
# the traffic (recording2sim_traffic/SKILL.md): lanes, walkways and parking spots as data, and a `traffic` spawn point
traffic_lines = args.sim_build / "model" / "layout" / "pieces.json"
if not args.no_traffic and traffic_lines.exists():
    import subprocess  # noqa: E402

    subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / "traffic" / "traffic_layer.py"),
                    str(args.sim_build), str(args.sim_build / "model" / "traffic"), "--curb-lines", str(traffic_lines),
                    "--scene", str(scene), "--root-prim", args.name], check=True)
elif not args.no_traffic:
    print(f"no traffic layer: {traffic_lines} is missing (run layout.py first)")
