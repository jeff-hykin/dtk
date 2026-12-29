"""Every pole stands as tall as the lidar saw it: each placed pole's model top (its visual meshes' composed bounds)
against its lidar top (pole_top.py: the highest dense cluster of map points within its arm's reach, head and all).
A model short of its lidar top by more than --tolerance fails (obj0023 at v1880: a street light 2.5 m under its head);
one taller than its lidar top is listed, not failed (the lidar saw only part of it, obj0133: its decided, photographed
height stands). A mounted model (a signal head hung on another pole) is skipped: its pole's top is not its own.

    PY pole_top_check.py SIM_LIVE [--objects DIR] [--tolerance 0.5] [--json out.json]
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
from pole_top import pole_top, reach_of  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("sim_live", type=Path)
parser.add_argument("--objects", type=Path, help="the object files to check (default the live scene's, SIM_LIVE/live/objects; or a build's staged model/objects)")
# the bound the street-light audit accepted (7 lamps within 0.5 m of their lidar tops)
parser.add_argument("--tolerance", type=float, default=0.5, help="m a model top may stand under its lidar top")
parser.add_argument("--json", type=Path)
args = parser.parse_args()

from pxr import Usd, UsdGeom  # noqa: E402

objects = args.objects or args.sim_live / "live" / "objects"
index = {m["id"]: m for m in json.loads((objects / "index.json").read_text())}
assets = Path(os.environ.get("RECORDING2SIM_ASSETS", "~/.cache/recording2sim/assets")).expanduser()
points = np.load(args.sim_live / "map_points.npz")["xyz"].astype(np.float64)
tree = cKDTree(points[:, :2])

bad, taller, rows = [], [], []
for oid, m in sorted(index.items()):
    if m.get("build") != "pole":
        continue
    asset = ((m.get("info") or {}).get("library") or {}).get("library")
    meta = assets / str(asset) / "meta.json"
    if asset and meta.exists() and json.loads(meta.read_text()).get("mounted"):
        continue
    f = objects / f"{oid}.usda"
    if not f.exists():
        continue
    stage = Usd.Stage.Open(str(f))
    visuals = stage.GetDefaultPrim().GetChild("visuals")
    if not visuals:
        continue
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]).ComputeWorldBound(visuals).ComputeAlignedRange()
    x, y, z = m["pose"][:3]
    model_top = float(box.GetMax()[2]) - z
    lidar_top = pole_top(points, tree, (x, y), z, reach_of(m.get("decision", {})))
    row = {"object": oid, "asset": asset, "model_top": round(model_top, 2), "lidar_top": round(lidar_top, 2)}
    rows.append(row)
    if model_top < lidar_top - args.tolerance:
        bad.append(row)
        print(f"{oid} ({asset}): model top {model_top:.2f} m, {lidar_top - model_top:.2f} m under its lidar top {lidar_top:.2f} m")
    elif model_top > lidar_top + args.tolerance:
        taller.append(row)
        print(f"   {oid} ({asset}): model top {model_top:.2f} m over its lidar top {lidar_top:.2f} m (lidar saw part; listed, not failed)")
if args.json:
    args.json.write_text(json.dumps({"problems": bad, "taller": taller, "poles": rows}, indent=1))
print(f"{len(rows)} poles: {len(bad)} under their lidar tops, {len(taller)} over")
sys.exit(1 if bad else 0)
