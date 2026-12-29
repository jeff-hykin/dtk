"""Paint the lidar saw that the markings layer does not show: every paint mark ground_paint.py finds near the walk
(stall lines, stencils, a disabled bay, lane dashes, crosswalk bars: retro-reflective in the lidar) against the
published markings meshes, top-down. A mark is shown when 50% of it lies within 15 cm of a markings face; one over
0.15 m2 that is not is listed with where it is, what the ground under it is, and which viewframes see it.

    PY markings_check.py SIM_LIVE [--markings LAYER.usda] [--out PREFIX]

Exit code 1 when any mark on a paved face (road, sidewalk, apron, lot) is missing; marks over ground nothing is
drawn on (far beyond the modelled ground) are reported, not failed.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
from ground_paint import paint_components  # noqa: E402
from ground_surface import GroundSurface  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("sim_live", type=Path)
parser.add_argument("--markings", type=Path)
parser.add_argument("--out", type=Path)
parser.add_argument("--min-area", type=float, default=0.15)
args = parser.parse_args()
from pxr import Usd, UsdGeom  # noqa: E402

sim = args.sim_live.resolve()
live = sim / "live"


def ref(layer):
    text = (live / "layers" / f"{layer}.usda").read_text() if (live / "layers" / f"{layer}.usda").exists() else ""
    m = re.search(r"@\.\./([^@]+)@", text)
    return live / m.group(1) if m else live / "layers" / f"{layer}.usda"


mk = args.markings or ref("markings")
stage = Usd.Stage.Open(str(mk))
quads = []
for prim in stage.TraverseAll():  # the layer is an over on the root: Traverse() skips it
    if prim.IsA(UsdGeom.Mesh):
        m = UsdGeom.Mesh(prim)
        P = np.array(m.GetPointsAttr().Get())
        cnt, idx = m.GetFaceVertexCountsAttr().Get(), np.array(m.GetFaceVertexIndicesAttr().Get())
        k = 0
        for fi, n in enumerate(cnt):
            if n == 4 and fi % 6 == 0:  # each paint block is 6 faces, its top first (road_markings.py Paint.usda)
                quads.append(P[idx[k : k + n]][:, :2])
            k += n
walk = np.load(sim / "traj.npz")["T_map_cam"][::20, :2, 3]
comps, (origin, cell, grid_shape) = paint_components(sim, near=walk)
# the markings' faces on the paint grid, grown 15 cm
import cv2  # noqa: E402

drawn_mask = np.zeros(grid_shape, np.uint8)
for q in quads:
    px = ((q - origin) / cell)[:, ::-1].round().astype(np.int32)  # cv2 points: (column = j, row = i)
    cv2.fillPoly(drawn_mask, [px], 1)
drawn_mask = cv2.dilate(drawn_mask, np.ones((7, 7), np.uint8)).astype(bool)
lay = ref("layout")
G = GroundSurface.from_layers([lay] + ([ref("dock")] if ref("dock").exists() else []))
kinds = {p.get("name", f"k{i:05d}"): p["kind"] for i, p in enumerate(json.loads((lay.parent / "pieces.json").read_text())["pieces"])}
PAVED = {"road_slab", "road_slab_concrete", "sidewalk_slab", "paint", "cover"}
cam = json.loads((sim / "camera.json").read_text())
K = np.array(cam["K"], float).reshape(3, 3)
vfs = json.loads((sim / "verify" / "viewframes.json").read_text())["viewframes"]


def seen_by(xy, z):
    out = []
    for v in vfs:
        q = np.linalg.inv(np.array(v["T_map_cam"], float)) @ np.array([xy[0], xy[1], z, 1.0])
        if 0.5 < q[2] < 25:
            u, w = (K @ q[:3])[:2] / q[2]
            if 0 <= u < cam["width"] and 0 <= w < cam["height"]:
                out.append(v["name"])
    return out


def ground_kind(xy):
    z, src = G.hits(*xy, with_src=True)
    if not len(z):
        return "nothing", np.nan
    s = str(src[int(np.argmax(z))])
    parts = s.split("/")
    k = next((kinds[p] for p in parts if p in kinds), None) or ("fill_" + parts[-1] if "/fill" in s else parts[-1])
    return k, float(z.max())


# a line along a curb is the curb's own paint (the layout paints its curb pieces), along a wall's foot the wall's
# base: neither is a ground marking
_pieces = json.loads((lay.parent / "pieces.json").read_text())["pieces"]
curb_xy = np.array([p["anchor"][:2] for p in _pieces if p["kind"].startswith("curb")] or [[1e9, 1e9]])
curb_tree = cKDTree(curb_xy)
_walls = json.loads((lay.parent / "walls.json").read_text())["walls"]
wall_pts = np.vstack([np.linspace(w["f0"], w["f1"], max(2, int(np.linalg.norm(np.subtract(w["f1"], w["f0"])) / 0.25))) for w in _walls] or [[[1e9, 1e9]]])
wall_tree = cKDTree(wall_pts)
missing, far, shown, edge = [], [], 0, []
for c in comps:
    c0, ax, L, w = c["rect"]
    area = c["area_m2"] if c["shape"] == "blob" else L * max(w, 0.1)
    if area < args.min_area:
        continue
    pts = np.array([c0 + ax * t for t in np.linspace(-L / 2, L / 2, 9)]) if c["shape"] == "line" else c["xy"][:: max(1, len(c["xy"]) // 40)]
    pi = np.clip(((pts - origin) / cell).astype(int), 0, np.array(drawn_mask.shape) - 1)
    hit = drawn_mask[pi[:, 0], pi[:, 1]]
    if hit.mean() >= 0.5:
        shown += 1
        continue
    if c["shape"] == "line":
        on_curb = np.mean([ground_kind(p_)[0].startswith(("curb", "fill_curb")) for p_ in pts])
        if on_curb >= 0.3 or np.mean(curb_tree.query(pts)[0] < 0.75) >= 0.5 or np.mean(wall_tree.query(pts)[0] < 0.35) >= 0.5:
            edge.append({"at": [round(float(c0[0]), 2), round(float(c0[1]), 2)], "area_m2": round(float(area), 2)})
            continue
    kind, z = ground_kind(c0)
    row = {"at": [round(float(c0[0]), 2), round(float(c0[1]), 2)], "shape": c["shape"], "color": c["color"], "area_m2": round(float(area), 2),
           "ground": kind, "viewframes": seen_by(c0, 0.0 if np.isnan(z) else z)[:4]}
    (missing if kind in PAVED or kind in ("fill_slab", "fill_asphalt", "fill_concrete") else far).append(row)
missing.sort(key=lambda r: -r["area_m2"])
# counts are only comparable under one detector: stamp them with ground_paint.py's commit (and a hash of its file, so
# an uncommitted edit shows as a different detector) and of the inputs it read
import hashlib  # noqa: E402
import subprocess  # noqa: E402

_gp = Path(__file__).resolve().parents[1] / "model" / "ground_paint.py"
_commit = subprocess.run(["git", "-C", str(_gp.parent), "log", "-1", "--format=%h", "--", _gp.name], capture_output=True, text=True).stdout.strip()
_dirty = subprocess.run(["git", "-C", str(_gp.parent), "diff", "--quiet", "--", _gp.name]).returncode != 0
_inputs = hashlib.sha1(b"".join((sim / "model" / "ground" / f).read_bytes()[:1 << 20] for f in ("intensity.npz", "ortho.npz") if (sim / "model" / "ground" / f).exists())).hexdigest()[:8]
DETECTOR = f"{_commit}{'+dirty-' + hashlib.sha1(_gp.read_bytes()).hexdigest()[:7] if _dirty else ''} inputs {_inputs}"
print(f"[detector {DETECTOR}] lidar paint marks over {args.min_area} m2: {shown + len(missing) + len(far) + len(edge)}; shown {shown}, missing on paved ground {len(missing)}, "
      f"over undrawn ground {len(far)}, along a curb or a wall's foot (theirs) {len(edge)}")
for r in missing[:30]:
    print(f"  {r['shape']:5s} {r['color']:6s} {r['area_m2']:5.2f} m2 at {r['at']} on {r['ground']}  seen in {', '.join(r['viewframes']) or '-'}")
out = args.out or sim / "verify" / "markings_check"
out.with_suffix(".json").write_text(json.dumps({"detector": DETECTOR, "markings": str(mk), "shown": shown, "missing": missing, "over_undrawn_ground": far}, indent=1))
sys.exit(1 if missing else 0)
