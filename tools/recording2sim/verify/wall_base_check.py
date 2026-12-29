"""Walls meet the ground: along every laid wall bay's base, the drawn ground just in front of its face (5-30 cm out:
the laid slabs, the leftover fill, a dock's platform) against the bay column's lowest piece. A column whose base
stands more than --tol over that ground anywhere along it (light shows under the wall: vf16) is listed with where
it is and which viewframes see it. Exit code 1 when any: scene_ws.py's `gen layout` refuses to publish then.

    PY wall_base_check.py SIM_BUILD --layout LAYOUT_DIR [--dock DOCK_USDA] [--tol 0.02]

SIM_BUILD: for camera.json and verify/viewframes.json. Open bays (a beam over a parking level) have no base.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
from ground_surface import GroundSurface  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("sim_build", type=Path)
parser.add_argument("--layout", type=Path, required=True)
parser.add_argument("--dock", type=Path)
parser.add_argument("--tol", type=float, default=0.02)
args = parser.parse_args()
import layout_kit  # noqa: E402

G = GroundSurface.from_layers([args.layout / "layout.usda"] + ([args.dock] if args.dock else []))
pieces = [p for p in json.loads((args.layout / "pieces.json").read_text())["pieces"]
          if p.get("part") == "walls" and p["kind"] != "wall_corner"]
# one column per bay: the pieces stacked on one anchor xy; its base is the lowest
cols = {}
for p in pieces:
    cols.setdefault((round(p["anchor"][0], 2), round(p["anchor"][1], 2)), []).append(p)
cam = json.loads((args.sim_build / "camera.json").read_text())
K = np.array(cam["K"], float).reshape(3, 3)
vf_path = args.sim_build / "verify" / "viewframes.json"
vfs = json.loads(vf_path.read_text())["viewframes"] if vf_path.exists() else []


def seen_by(xyz):
    names = []
    for v in vfs:
        q = np.linalg.inv(np.array(v["T_map_cam"], float)) @ np.array([*xyz, 1.0])
        if 0.5 < q[2] < 25:
            u, w = (K @ q[:3])[:2] / q[2]
            if 0 <= u < cam["width"] and 0 <= w < cam["height"]:
                names.append(v["name"])
    return names


bad = []
for xy, stack in cols.items():
    p = min(stack, key=lambda q: q["anchor"][2])
    if p["kind"] == "wall_open":
        continue  # a beam over a parking level: no base
    rot, sc = np.array(p["rot"]), np.array(p["scale"])
    along, inward = rot[:2, 0], rot[:2, 1]
    half = 0.45 * sc[0] * layout_kit.W
    base = p["anchor"][2]
    gaps = []
    for t in np.linspace(-half, half, 7):
        for out in (0.05, 0.15, 0.3):
            at = np.array(xy) + along * t - inward * out
            z = G.top(at[None], below=base + 4.0)[0]  # the ground over a sunk base too; a canopy stands higher
            if not np.isnan(z):
                gaps.append(base - z)
    if gaps and max(gaps) > args.tol:
        bad.append({"at": [xy[0], xy[1]], "gap_m": round(float(max(gaps)), 3), "kind": p["kind"], "finish": p.get("finish"),
                    "viewframes": seen_by((xy[0], xy[1], base + 1.0))})
bad.sort(key=lambda b: -b["gap_m"])
print(f"wall bays: {len(cols)} columns, {len(bad)} with their base over the ground by more than {args.tol * 100:.0f} cm")
for b in bad[:30]:
    print(f"  {b['gap_m'] * 100:5.1f} cm at {b['at']} ({b['kind']} {b['finish']})  seen in {', '.join(b['viewframes'][:5]) or 'no viewframe'}")
sys.exit(1 if bad else 0)
