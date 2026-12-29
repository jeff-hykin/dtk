"""Where library.py's ANISOTROPY comes from: how much the measured proportions of one make of object vary between its
copies in a scene (a row of identical planters, hydrants), which is measurement noise, not a different shape. A library
model must not be refused for that noise, so each axis may stray from the height's scale by 1.96 sigma (95%) of it:
ANISOTROPY = exp(2 * 1.96 * sigma). Prints sigma, the ANISOTROPY it implies, and library.py's value.

    PY anisotropy_check.py SIM_LIVE

Copies of one make: placed objects of one build and variant the library has models for whose detected box sizes (long side, short side, height)
are within 15% of each other (single linkage in log size: the tapered planters' 0.7 m and 1.0 m widths are two makes),
in groups of 3 or more. sigma: the pooled spread of log(long / height) and log(short / height) about each group's mean.
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
from library import ANISOTROPY, kind_for  # noqa: E402

root = Path(sys.argv[1])
index = {m["id"]: m for m in json.loads((root / "live" / "objects" / "index.json").read_text())}
boxes = {o["id"]: o["box"]["size"] for o in json.loads((root / "detect" / "objects.json").read_text())["objects"]}
kinds: dict = {}
for oid, m in index.items():
    # the kinds the library fits a model to (not cars: their copies are different models; not trees: grown, not made)
    if oid in boxes and m["decision"]["build"] not in ("car", "tree") and kind_for(m["decision"], max(boxes[oid][:2])):
        kinds.setdefault((m["decision"]["build"], m["decision"].get("variant", "")), []).append(oid)
residuals, groups = [], 0
for kind, ids in sorted(kinds.items()):
    if len(ids) < 3:
        continue
    size = np.log([sorted(boxes[i][:2], reverse=True) + [boxes[i][2]] for i in ids])
    label = fcluster(linkage(size, "single"), np.log(1.15), "distance")
    for c in set(label):
        q = size[label == c]
        if len(q) < 3:
            continue
        r = q[:, :2] - q[:, 2:3]
        residuals.append(r - r.mean(0))
        groups += 1
        print(f"{kind[0]} {kind[1] or '-'}: {len(q)} copies, size {np.exp(q.mean(0)).round(2).tolist()} m, proportion sd {r.std(0, ddof=1).round(3).tolist()}")
if not residuals:
    sys.exit("no make with 3+ copies in this scene")
r = np.vstack(residuals)
sigma = float(np.sqrt((r ** 2).sum() / (2 * (len(r) - groups))))
print(f"sigma {sigma:.3f} over {len(r)} copies in {groups} makes: ANISOTROPY exp(2 x 1.96 sigma) = {np.exp(3.92 * sigma):.3f}; library.py has {ANISOTROPY}")
