"""Screen a layout before publishing it: a scratch copy of the live scene (sim_live/live, every layer linked) with
the layout layer pointing at LAYOUT_DIR and that layout's own looks made for it (scene_looks.py, as a publish makes
them), then the publish gates (surface_label_check.py, facade_decision_check.py) and renders of the named
viewframes. Nothing live is written. Renders match what publishing would show for the layout's ground and walls;
the derived layers (markings, decals, facade_detail, street, dock cut) are the live ones, made for the live layout.

    PY screen_layout.py SIM_LIVE LAYOUT_DIR OUT [--only vf06_... vf07_...] [--level high] [--no-render] [-- render args]

LAYOUT_DIR: a layout.py output (layout.usda, pieces.json, walls.json, textures/). OUT gets scene/ and renders/.
Exit code 1 when a gate fails (the renders are still made).
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL = HERE.parent / "model"
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("sim_live", type=Path)
parser.add_argument("layout", type=Path)
parser.add_argument("out", type=Path)
parser.add_argument("--only", nargs="*", default=[])
parser.add_argument("--level", default="high")
parser.add_argument("--no-render", action="store_true", help="only the scene, its looks and the gates (the GPU is busy)")
args, rest_ = parser.parse_known_args()
args.rest = rest_
L, lay, out = args.sim_live.resolve(), args.layout.resolve(), args.out.resolve()
live = L / "live"

# ---- the scratch scene: live/* linked, layers/* linked but the layout layer and its looks
sc = out / "scene"
shutil.rmtree(sc, ignore_errors=True)
(sc / "live" / "layers" / "looks").mkdir(parents=True)
for e in live.iterdir():
    if e.name == "layers":
        continue
    if e.suffix == ".usda" and e.is_file():
        shutil.copy(e, sc / "live" / e.name)  # a copy: a linked root resolves its sublayers from the live folder
    else:
        os.symlink(e, sc / "live" / e.name)
for e in (live / "layers").iterdir():
    if e.name not in ("layout.usda", "looks"):
        os.symlink(e, sc / "live" / "layers" / e.name)
for e in (live / "layers" / "looks").iterdir():
    if e.name != "layout.usdc":
        os.symlink(e, sc / "live" / "layers" / "looks" / e.name)
shutil.copytree(lay, sc / "live" / "layout.screen", copy_function=lambda a, b: subprocess.run(["cp", "-c", a, b], check=True))
text = re.sub(r"@\.\./layout\.v\d+/layout\.usda@", "@../layout.screen/layout.usda@", (live / "layers" / "layout.usda").read_text())
(sc / "live" / "layers" / "layout.usda").write_text(text)

# ---- the layout's looks, as scene_ws.make_looks makes them on a publish (base + the layout layer alone)
sys.path.insert(0, str(MODEL))
from pxr import Sdf  # noqa: E402
from scene_looks import apply  # noqa: E402
from scene_ws import EMPTY  # noqa: E402

layers = sc / "live" / "layers"
tmp_root = layers / ".screen_root.usda"
tmp_root.write_text(EMPTY.replace("metersPerUnit", "subLayers = [@layout.usda@, @base.usda@]\n    metersPerUnit"))
st_layer = Sdf.Layer.CreateAnonymous(".usdc")
shared = live / "layers" / "looks" / "library_st.usdc"
if shared.exists():
    st_layer.TransferContent(Sdf.Layer.OpenAsAnonymous(str(shared)))
index = json.loads((live / "objects" / "index.json").read_text()) if (live / "objects" / "index.json").exists() else []
builds = {m["id"]: m.get("build") for m in index}
gains_path = L / "model" / "look_gains.json"
gains = {k: v for k, v in (json.loads(gains_path.read_text()) if gains_path.exists() else {}).items() if not k.startswith("_")}
stats = apply(tmp_root, args.level, builds, looks_file=layers / "looks" / "layout.usdc", st_layer=st_layer, gains=gains)
tmp_root.unlink()
print(f"looks for the screened layout: {stats}")

# ---- the gates and the renders
py = sys.executable
rc = 0
for cmd in ([py, HERE / "surface_label_check.py", L, "--layout", lay, "--out", out / "surface_label_check"],
            [py, HERE / "facade_decision_check.py", lay]):
    rc |= subprocess.run([str(c) for c in cmd]).returncode
render = [py, HERE / "render_viewframes.py", sc / "live" / "scene.usda", out / "renders", "--sim-build", L]
if args.only:
    render += ["--only", *args.only]
if not args.no_render:
    subprocess.run([str(c) for c in render + [r for r in args.rest if r != "--"]])
sys.exit(1 if rc else 0)
