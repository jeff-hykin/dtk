"""Every view someone reported a problem from, rendered from the live scene as World Builder draws it (every "lod" set
on its coarsest level), into one contact sheet per run, beside the previous run's: so a fix that undoes another shows.

    PY view_regression.py SIM_LIVE [--views SIM_LIVE/verify/jeff_views/views.jsonl] [--usdcam PATH]

views.jsonl: one {"name", "eye", "target"} per line, scene coordinates (z up, m). Writes
SIM_LIVE/verify/jeff_views/v<version>/<name>.png and sheet.jpg (this run left, the previous run right).
"""
import argparse
import json
import os
import shutil
from pathlib import Path
import subprocess
import tempfile

from PIL import Image, ImageDraw
from pxr import Sdf, Usd

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("sim_live", type=Path)
parser.add_argument("--views", type=Path)
parser.add_argument("--usdcam", help="default: $USDCAM, else ~/repos/usdcam's release build, else its newest work build, else usdcam on PATH")
args = parser.parse_args()
if not args.usdcam:
    builds = [Path.home() / "repos/usdcam/target/release/usdcam"] + sorted(Path.home().glob("repos/usdcam/target/work/bin*/usdcam"), key=lambda p: p.stat().st_mtime, reverse=True)
    args.usdcam = os.environ.get("USDCAM") or next((str(b) for b in builds if b.exists()), None) or shutil.which("usdcam")
    if not args.usdcam:
        raise SystemExit("no usdcam: set $USDCAM")
views_path = args.views or args.sim_live / "verify" / "jeff_views" / "views.jsonl"
views = [json.loads(line) for line in views_path.read_text().splitlines() if line.strip()]
version = (args.sim_live / "live" / "ws" / "version").read_text().strip()
out = views_path.parent / f"v{version}"
out.mkdir(parents=True, exist_ok=True)

# the scene as World Builder draws it: each lod variant set on its coarsest level, in a session layer
stage = Usd.Stage.Open(str(args.sim_live / "live" / "scene.usda"))
with Usd.EditContext(stage, stage.GetSessionLayer()):
    for prim in Usd.PrimRange(stage.GetDefaultPrim()):
        sets = prim.GetVariantSets()
        if sets.HasVariantSet("lod"):
            names = sets.GetVariantSet("lod").GetVariantNames()
            known = [v for v in ("low", "medium", "high") if v in names]
            if known:
                sets.GetVariantSet("lod").SetVariantSelection(known[0])
flat = Sdf.Layer.CreateAnonymous(".usda")
flat.TransferContent(stage.GetSessionLayer())
flat.subLayerPaths.append(str(args.sim_live / "live" / "scene.usda"))
flat.defaultPrim = stage.GetDefaultPrim().GetName()
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp) / "coarsest.usda"
    flat.Export(str(root))
    poses = "".join(json.dumps({"name": v["name"], "eye": v["eye"], "target": v["target"], "up": [0, 0, 1]}) + "\n" for v in views)
    subprocess.run([args.usdcam, "poses", str(root), "--fovy", "60", "--out-dir", str(out)], input=poses, text=True, check=True,
                   capture_output=True)

previous = sorted((p for p in views_path.parent.glob("v*") if p.is_dir() and p != out and p.name[1:].isdigit()), key=lambda p: int(p.name[1:]))
prev = previous[-1] if previous else None
w, h = 640, 360
sheet = Image.new("RGB", (w * 2, h * len(views)))
draw = ImageDraw.Draw(sheet)
for row, v in enumerate(views):
    for col, folder in enumerate((out, prev)):
        if folder is not None and (folder / f"{v['name']}.png").exists():
            sheet.paste(Image.open(folder / f"{v['name']}.png").resize((w, h)), (col * w, row * h))
        draw.rectangle([col * w, row * h, col * w + 330, row * h + 24], fill=(0, 0, 0))
        draw.text((col * w + 6, row * h + 4), f"{v['name']}  {folder.name if folder else '(none)'}", fill=(255, 255, 255))
sheet.save(out / "sheet.jpg", quality=85)
print(f"{len(views)} views at v{version} -> {out / 'sheet.jpg'} (previous: {prev.name if prev else 'none'})")
