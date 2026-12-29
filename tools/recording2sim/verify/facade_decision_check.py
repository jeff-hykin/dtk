"""Duplicate wall lines kept their looks: where layout.py cut one of two facade lines on one wall (walls.json
"duplicates_carried"), the laid bays at each carried spot must show what the dropped line decided (its material on
the overlap when it was the shorter, more local fit; each of its parts and bands: a roll-up door, a base band).
Every spot whose nearest bay shows another finish is listed. Exit code 1 when any: scene_ws.py's `gen layout`
refuses to publish then.

    PY facade_decision_check.py LAYOUT_DIR

LAYOUT_DIR: a layout (walls.json, pieces.json). A roll-up is shown by a garage bay or a rollup finish.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("layout", type=Path)
args = parser.parse_args()
walls = json.loads((args.layout / "walls.json").read_text())
pieces = [p for p in json.loads((args.layout / "pieces.json").read_text())["pieces"] if p.get("part") == "walls" and p["kind"] != "wall_corner"]
xy = np.array([p["anchor"][:2] for p in pieces]) if pieces else np.zeros((0, 2))
bottom = np.array([p["anchor"][2] for p in pieces]) if pieces else np.zeros(0)
height = np.array([p["scale"][2] * 3.2 for p in pieces]) if pieces else np.zeros(0)


def shows(p, material):
    return p.get("finish") == material or (material == "rollup" and p["kind"] == "wall_garage")


bad, n = [], 0
for c in walls.get("duplicates_carried", []):
    for e in c["expect"]:
        n += 1
        d = np.linalg.norm(xy - np.array(e["at"]), axis=1)
        near = np.nonzero(d < 2.0)[0]  # a bay is 3 m: its anchor within 1.5 m of any spot on it, plus slack
        if not len(near):
            bad.append({**e, "kept": c["kept"], "shown": "no bay within 2 m"})
            continue
        if e.get("z") is not None:
            # the bay over that height above the lowest bay there (the wall's foot)
            foot = bottom[near].min()
            near = [i for i in near if bottom[i] - foot <= e["z"] + 0.15 < bottom[i] - foot + height[i]] or list(near)
        # the material counts when any bay at that spot shows it (a bay's own corner columns are separate pieces)
        if not any(shows(pieces[i], e["material"]) for i in near):
            bad.append({**e, "kept": c["kept"], "shown": sorted({pieces[i].get("finish") or pieces[i]["kind"] for i in near})})
print(f"duplicate wall lines: {len(walls.get('duplicates_carried', []))} cut, {n} carried looks checked, {len(bad)} not shown")
for b in bad[:40]:
    print(f"  {b['what']} on {b['kept']} at {b['at']}: wants {b['material']}, bays show {b['shown']}")
sys.exit(1 if bad else 0)
