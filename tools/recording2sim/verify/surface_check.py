"""Is the modelled ground as flat, or as broken, as the real ground? Against the lidar's ground points:

- height residual: per ground point near the walk, the drawn ground's top face under it (ground_surface.py: every
  visible upward face under <root>/ground but walls) minus the point's z; p50 / p95 of |residual| overall, on the
  walked sidewalk (within --walk m of the trajectory, on sidewalk pieces or sidewalk fill) and on the road; a
  top-down heat map of the mean residual per 0.25 m cell.
- steps: the layout's step/heave map (model/layout/heave.json, written by layout.py: each slab joint where the points
  show a step of 1.5 cm or more) against the steps the model has (adjacent sidewalk slabs whose tops differ by
  1.5 cm or more where they meet): modelled with no data behind them, and data steps not modelled.
- curbs: per curb stretch, the measured height (top - foot from the points across it) against the modelled one (the
  curb piece's top - the road surface 0.4 m street side of it).

usage: python surface_check.py SCENE.usda SIM_BUILD [--out PREFIX] [--walk 3.0]
Writes PREFIX.json and PREFIX.png (heat: blue = model below the points, red = above, +-5 cm full scale).
"""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from pxr import Usd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
from ground_surface import GroundSurface  # noqa: E402
from labels import put_label  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("scene", type=Path)
parser.add_argument("sim_build", type=Path)
parser.add_argument("--out", type=Path)
parser.add_argument("--walk", type=float, default=3.0, help="m from the walked path that counts as walked")
parser.add_argument("--near", type=float, default=10.0, help="only ground points within this many m of the walk")
parser.add_argument("--step", type=float, default=0.015, help="m of height difference that is a step")
args = parser.parse_args()
sb = args.sim_build
out = args.out or sb / "verify" / "surface_check"
out.parent.mkdir(parents=True, exist_ok=True)

stage = Usd.Stage.Open(str(args.scene))
root = stage.GetDefaultPrim()
G = GroundSurface.from_prims([root.GetChild("ground")])
print(f"ground: {len(G):,} upward faces")

# ---- the lidar's ground points near the walk (a 0.05 m voxel thin-out)
g = np.load(sb / "ground.npz")
P = np.load(sb / "map_points.npz")["xyz"]
P = P[np.unpackbits(g["is_ground"])[: len(P)].astype(bool)]
walk = np.load(sb / "traj.npz")["T_map_cam"][:, :2, 3]
wt = cKDTree(walk[::5])
dwalk = wt.query(P[:, :2])[0]
P, dwalk = P[dwalk < args.near], dwalk[dwalk < args.near]
# one sample per 0.1 m cell: the median z of its points (the lidar's own noise averaged, and a tractable count)
cell_ = np.floor(P[:, :2] / 0.1).astype(np.int64)
order = np.lexsort((cell_[:, 1], cell_[:, 0]))
cs, P, dwalk = cell_[order], P[order], dwalk[order]
starts = np.r_[0, np.nonzero(np.any(np.diff(cs, axis=0) != 0, axis=1))[0] + 1]
zmed = np.array([np.median(P[a:b, 2]) for a, b in zip(starts, np.r_[starts[1:], len(P)])])
P = np.c_[(cs[starts] + 0.5) * 0.1, zmed]
dwalk = dwalk[starts]
print(f"{len(P):,} lidar ground cells (0.1 m) within {args.near:g} m of the walk", flush=True)

# ---- residual: the highest drawn face under each point within 0.5 m over it
res = np.full(len(P), np.nan)
kind = np.zeros(len(P), object)
pieces_path = sb / "model" / "layout" / "pieces.json"
piece_kind = {}
if pieces_path.exists():
    for i, p in enumerate(json.loads(pieces_path.read_text())["pieces"]):
        piece_kind[p.get("name", f"k{i:05d}")] = piece_kind[f"p{i:05d}"] = p["kind"]
for k, (x, y, z) in enumerate(P):
    hz, hs = G.hits(x, y, with_src=True)
    ok = hz < z + 0.5
    if not ok.any():
        continue
    j = np.argmax(np.where(ok, hz, -np.inf))
    res[k] = hz[j] - z
    src = str(hs[j])
    name = next((part for part in src.split("/") if part in piece_kind), "")
    kk = piece_kind.get(name)
    if kk is None:
        kk = "fill_slab" if src.endswith("/slab") else "fill_asphalt" if src.endswith("/asphalt") else "fill_" + src.split("/")[-1]
    kind[k] = kk
has = ~np.isnan(res)
sidewalk = np.isin(kind, ["sidewalk_slab", "fill_slab"]) & has
road = np.isin(kind, ["road_slab", "fill_asphalt"]) & has
walked_sw = sidewalk & (dwalk < args.walk)


def stats(m):
    a = np.abs(res[m])
    return {"points": int(m.sum()), "p50_cm": round(float(np.percentile(a, 50)) * 100, 2) if m.any() else None,
            "p95_cm": round(float(np.percentile(a, 95)) * 100, 2) if m.any() else None,
            "bias_cm": round(float(np.median(res[m])) * 100, 2) if m.any() else None}


report = {"scene": str(args.scene), "all": stats(has), "walked_sidewalk": stats(walked_sw), "sidewalk": stats(sidewalk),
          "road": stats(road), "uncovered_points": int((~has).sum()),
          "by_surface": {str(k): stats(has & (kind == k)) for k in sorted({str(x) for x in kind[has]})},
          "walked_by_surface": {str(k): stats(walked_sw & (kind == k)) for k in ("sidewalk_slab", "fill_slab")}}

# ---- steps: modelled vs data
heave_path = sb / "model" / "layout" / "heave.json"
if heave_path.exists() and pieces_path.exists():
    hv = json.loads(heave_path.read_text())
    joints = hv.get("joints", [])  # [{"at": [x, y], "data_step": m, "model_step": m}]
    data_steps = [j for j in joints if j["data_step"] >= args.step]
    model_steps = [j for j in joints if j["model_step"] >= args.step]
    report["steps"] = {"joints": len(joints), "data": len(data_steps), "modelled": len(model_steps),
                       "modelled_without_data": sum(1 for j in model_steps if j["data_step"] < args.step),
                       "data_not_modelled": sum(1 for j in data_steps if j["model_step"] < args.step)}

# ---- curbs: measured vs modelled height per stretch
curbs_path = sb / "model" / "layout" / "curbs_measured.json"
if curbs_path.exists():
    cm = json.loads(curbs_path.read_text())["stretches"]
    errs = []
    for st in cm:
        x, y = st["at"]
        n = np.array(st["toward_sidewalk"], float)
        top = G.top(np.array([[x, y]]) + 0.07 * n, below=st["top"] + 0.3)[0]
        foot = G.top(np.array([[x, y]]) - 0.4 * n, below=st["top"] - 0.005)[0]
        model_h = float(top - foot) if not (np.isnan(top) or np.isnan(foot)) else None
        st["model_height"] = None if model_h is None else round(model_h, 3)
        if model_h is not None:
            errs.append(model_h - st["height"])
    errs = np.abs(np.array(errs))
    by = {}
    for st in cm:
        by.setdefault(st["class"], []).append(st)
    report["curbs"] = {"stretches": len(cm), "measured": len(errs),
                       "height_err_p50_cm": round(float(np.percentile(errs, 50)) * 100, 2) if len(errs) else None,
                       "height_err_p95_cm": round(float(np.percentile(errs, 95)) * 100, 2) if len(errs) else None,
                       "by_class": {k: len(v) for k, v in by.items()}}
    report["curb_stretches"] = cm

# ---- heat map
lo, hi = P[:, :2].min(0) - 2, P[:, :2].max(0) + 2
S = 4  # px per m (0.25 m cells)
W, H = int((hi[0] - lo[0]) * S), int((hi[1] - lo[1]) * S)
acc = np.zeros((H, W)); cnt = np.zeros((H, W))
c = ((P[has, 0] - lo[0]) * S).astype(int)
r = (H - 1 - (P[has, 1] - lo[1]) * S).astype(int)
np.add.at(acc, (r, c), res[has]); np.add.at(cnt, (r, c), 1)
mean = np.where(cnt > 0, acc / np.maximum(cnt, 1), np.nan)
t = np.clip(np.nan_to_num(mean) / 0.05, -1, 1)
img = np.full((H, W, 3), 255, np.uint8)
seen = cnt > 0
img[seen] = np.stack([255 * (1 - np.clip(t, 0, 1)), 255 * (1 - np.abs(t)), 255 * (1 + np.clip(t, -1, 0))], -1)[seen].clip(0, 255).astype(np.uint8)[:, ::-1]
for st in report.get("curb_stretches", []):
    x, y = st["at"]
    col = {"flush": (0, 200, 0), "rolled": (0, 200, 200), "vertical": (200, 100, 0), "high": (0, 0, 220), "ramp": (200, 0, 200)}.get(st["class"], (0, 0, 0))
    cv2.circle(img, (int((x - lo[0]) * S), int(H - 1 - (y - lo[1]) * S)), 2, col, -1)
img = put_label(img, f"model - lidar ground (+-5 cm: blue below, red above); walked sidewalk p50 {report['walked_sidewalk']['p50_cm']} cm, p95 {report['walked_sidewalk']['p95_cm']} cm", (8, 8), size=16)
img = put_label(img, "curb dots: green flush, yellow rolled, blue vertical, red high, magenta ramp", (8, 34), size=16)
cv2.imwrite(str(out.with_suffix(".png")), img)
out.with_suffix(".json").write_text(json.dumps(report, indent=1))
for k in ("all", "walked_sidewalk", "sidewalk", "road"):
    print(f"{k:16s} {report[k]}")
print("by surface", {k: (v["points"], v["p50_cm"], v["p95_cm"]) for k, v in report["by_surface"].items()})
print("walked by surface", {k: (v["points"], v["p50_cm"], v["p95_cm"]) for k, v in report["walked_by_surface"].items()})
for k in ("steps", "curbs"):
    if k in report:
        print(f"{k:16s} {report[k]}")
print(f"-> {out.with_suffix('.json')}, {out.with_suffix('.png')}")
