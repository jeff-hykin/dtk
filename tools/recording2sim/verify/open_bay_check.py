"""Open wall bays where the lidar saw a wall: every laid open bay (layout pieces.json, kind wall_open) whose street face
holds lidar points along most of its width at door height. A lidar-vs-render check misses these when every camera saw
the bay at a grazing angle along the street (the sim's open bay and the real face are a few cm apart in depth there).

    PY open_bay_check.py SIM_BUILD [--layout DIR]

A bay is listed when most of its 0.25 m slots along it hold map points within the face band, 0.8-2.0 m over its foot.
Exit code 1 when any is listed.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("sim_build", type=Path)
parser.add_argument("--layout", type=Path, help="default SIM_BUILD/model/layout")
parser.add_argument("--band", type=float, default=0.15, help="face band (m), the facade finder's inlier distance scale")
parser.add_argument("--slot", type=float, default=0.25, help="slot width along the bay (m)")
args = parser.parse_args()
layout = args.layout or args.sim_build / "model" / "layout"
pieces = [p for p in json.loads((layout / "pieces.json").read_text())["pieces"] if p.get("part") == "walls" and p["kind"] == "wall_open"]
points = np.load(args.sim_build / "map_points.npz")["xyz"]
listed = []
for p in pieces:
    rot, anchor = np.array(p["rot"]), np.array(p["anchor"])
    along = rot[:2, 0] / np.linalg.norm(rot[:2, 0])
    normal = rot[:2, 1] / np.linalg.norm(rot[:2, 1])
    half = 1.5 * p["scale"][0]  # the kit bay is 3 m wide
    near = np.all(np.abs(points[:, :2] - anchor[:2]) < half + 1, axis=1)
    q = points[near]
    s, d, zr = (q[:, :2] - anchor[:2]) @ along, (q[:, :2] - anchor[:2]) @ normal, q[:, 2] - anchor[2]
    on = (np.abs(s) < half) & (np.abs(d) < args.band) & (zr > 0.8) & (zr < 2.0)
    share = np.unique(np.floor((s[on] + half) / args.slot)).size / max(1, int(2 * half / args.slot))
    if share > 0.5:
        listed.append({"at": [round(float(v), 2) for v in anchor[:2]], "face_share": round(float(share), 2), "name": p.get("name")})
print(f"{len(pieces)} open bays; {len(listed)} where the lidar saw a wall across most of the bay")
for b in sorted(listed, key=lambda b: -b["face_share"]):
    print(f"  {b['at']}  face {b['face_share']:.0%}  {b['name']}")
sys.exit(1 if listed else 0)
