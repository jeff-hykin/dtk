"""Gaps between walls, purely from geometry: every pair of wall ends closer than --near m that do not touch (and whose
walls do not cross), with the angle between the walls, the gap, and which viewframes see the spot. A real alley or
driveway between two buildings is a gap too: justify each one left in the layout's notes. Reads the wall lines the
layout laid (model/layout/walls.json, after its corner joins), else model/facades/index.json. Writes <out>.json and a
top-down <out>.png (walls black, flagged gaps circled red, labelled with their number).

usage: python wall_gaps.py <sim_build> [--out SIM_BUILD/verify/wall_gaps] [--near 2.0] [--touch 0.05]
exit code 1 when any gap is found (a round check).
"""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from labels import put_label  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("sim_build", type=Path)
parser.add_argument("--out", type=Path)
parser.add_argument("--near", type=float, default=2.0, help="wall ends closer than this (m) must touch")
parser.add_argument("--touch", type=float, default=0.05, help="ends this close (m), or on the other wall, touch")
args = parser.parse_args()
sb = args.sim_build
out = args.out or sb / "verify" / "wall_gaps"
out.parent.mkdir(parents=True, exist_ok=True)

laid = sb / "model" / "layout" / "walls.json"
if laid.exists():
    walls = [{"id": w["id"], "a": np.array(w["f0"]), "b": np.array(w["f1"])} for w in json.loads(laid.read_text())["walls"]]
else:
    walls = [{"id": e["id"], "a": np.array(e["box"]["front0"]), "b": np.array(e["box"]["front1"])} for e in json.loads((sb / "model" / "facades" / "index.json").read_text())]


def seg_dist(p, a, b):
    d = b - a
    t = np.clip((p - a) @ d / max(d @ d, 1e-12), 0, 1)
    return float(np.linalg.norm(p - (a + t * d)))


def crosses(a0, a1, b0, b1):
    def side(p, q, r):
        return np.sign((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))
    return side(a0, a1, b0) != side(a0, a1, b1) and side(b0, b1, a0) != side(b0, b1, a1)


# viewframes: which see a spot (in front, inside the image, within 25 m, at about eye height)
cam = json.loads((sb / "camera.json").read_text())
K = np.array(cam["K"], float).reshape(3, 3)
vfs = json.loads((sb / "verify" / "viewframes.json").read_text())["viewframes"]


def seen_by(xy, z):
    names = []
    for v in vfs:
        T = np.array(v["T_map_cam"], float)
        p = np.linalg.inv(T) @ np.array([xy[0], xy[1], z, 1.0])
        if 0.5 < p[2] < 25:
            u, w = (K @ p[:3])[:2] / p[2]
            if 0 <= u < cam["width"] and 0 <= w < cam["height"]:
                names.append(v["name"])
    return names


def touching(A, B):
    """Two walls touch: an end of one within --touch of the other wall (end to end, or a T), or they cross."""
    return (crosses(A["a"], A["b"], B["a"], B["b"]) or min(seg_dist(A[e], B["a"], B["b"]) for e in ("a", "b")) <= args.touch
            or min(seg_dist(B[e], A["a"], A["b"]) for e in ("a", "b")) <= args.touch)


def joined_locally(i, j, at):
    """Walls i and j reach each other through touching walls near `at` (a return wall between two side-by-side
    faces, a corner column's walls): then the two ends are joined, not a gap."""
    near = [k for k, w in enumerate(walls) if min(seg_dist(at, w["a"], w["b"]), 9) < args.near]
    seen, todo = {i}, [i]
    while todo:
        k = todo.pop()
        for m in near:
            if m not in seen and touching(walls[k], walls[m]):
                if m == j:
                    return True
                seen.add(m)
                todo.append(m)
    return False


gaps = []
for i in range(len(walls)):
    for j in range(i + 1, len(walls)):
        A, B = walls[i], walls[j]
        if crosses(A["a"], A["b"], B["a"], B["b"]):
            continue
        for ea in ("a", "b"):
            for eb in ("a", "b"):
                p, q = A[ea], B[eb]
                gap = float(np.linalg.norm(p - q))
                if gap >= args.near or gap <= args.touch:
                    continue
                # an end lying on the other wall touches it (a T joint)
                if seg_dist(p, B["a"], B["b"]) <= args.touch or seg_dist(q, A["a"], A["b"]) <= args.touch:
                    continue
                if joined_locally(i, j, (p + q) / 2):
                    continue
                da, db = A["b"] - A["a"], B["b"] - B["a"]
                ang = float(np.degrees(np.arccos(np.clip(abs(da @ db) / np.linalg.norm(da) / np.linalg.norm(db), 0, 1))))
                gaps.append({"walls": [A["id"], B["id"]], "ends": [ea, eb], "gap_m": round(gap, 2), "angle_deg": round(ang, 1),
                             "at": ((p + q) / 2).round(2).tolist(), "viewframes": seen_by((p + q) / 2, 1.5)})
gaps.sort(key=lambda g: -g["gap_m"])
(out.with_suffix(".json")).write_text(json.dumps({"near_m": args.near, "touch_m": args.touch, "walls": len(walls), "gaps": gaps}, indent=1))

pts = np.array([w[k] for w in walls for k in ("a", "b")])
lo, hi = pts.min(0) - 5, pts.max(0) + 5
S = 6
W, H = int((hi[0] - lo[0]) * S), int((hi[1] - lo[1]) * S)
img = np.full((H, W, 3), 255, np.uint8)
P = lambda q: (int((q[0] - lo[0]) * S), int(H - (q[1] - lo[1]) * S))
for w in walls:
    cv2.line(img, P(w["a"]), P(w["b"]), (0, 0, 0), 2)
for k, g in enumerate(gaps):
    cv2.circle(img, P(g["at"]), int(max(8, g["gap_m"] * S * 2)), (0, 0, 255), 2)
labels_at = [(str(k), P(np.array(g["at"]) + 2)) for k, g in enumerate(gaps)]
for text, xy in labels_at:
    img = put_label(img, text, xy, size=14)
cv2.imwrite(str(out.with_suffix(".png")), img)
for k, g in enumerate(gaps):
    print(f"{k:3d} {g['walls'][0]}.{g['ends'][0]} - {g['walls'][1]}.{g['ends'][1]}: gap {g['gap_m']} m at {g['angle_deg']} deg, "
          f"at {g['at']}, seen in {', '.join(g['viewframes']) or 'no viewframe'}")
print(f"{len(gaps)} wall gaps under {args.near} m among {len(walls)} walls -> {out.with_suffix('.json')}, {out.with_suffix('.png')}")
sys.exit(1 if gaps else 0)
