"""What the map has that the models don't: every map point near the walk that is not ground and lies farther than
--gap m from every modelled surface (facades, objects), clustered. Reports coverage (the share of those near-walk
points the models explain) and writes model/residual.json: each cluster's center, size, height, point count, median
camera color, and whether it is pole-shaped (thin and tall), so a missed pole can be added as a model and the rest
reviewed on cards.

usage: python coverage.py <sim_build> [--gap 0.35] [--near 8]
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
import trimesh

parser = argparse.ArgumentParser()
parser.add_argument("sim_build", type=Path)
parser.add_argument("--gap", type=float, default=0.35, help="a point farther than this from every model is unexplained (m)")
parser.add_argument("--near", type=float, default=8.0, help="only points this close to the walk (m)")
parser.add_argument("--spacing", type=float, default=0.08, help="model surface sample spacing (m)")
parser.add_argument("--min-points", type=int, default=60)
parser.add_argument("--base-only", action="store_true", help="leave out residual_models.py's own additions (facades f100+, objects obj9xxx), so its clusters cover everything the detected models miss and it can rebuild its whole set each round")
args = parser.parse_args()

sb, model = args.sim_build, args.sim_build / "model"
points = np.load(sb / "map_points.npz")["xyz"].astype(np.float64)
g = np.load(sb / "ground.npz")
is_ground = np.unpackbits(g["is_ground"])[: int(g["n_points"])].astype(bool)
cams = np.load(sb / "traj.npz")["T_map_cam"][:, :3, 3]
dist_walk, _ = cKDTree(cams[::5, :2]).query(points[:, :2])
height, cell, origin = g["height"], float(g["cell"]), g["origin_xy"].astype(float)
ij = np.floor((points[:, :2] - origin) / cell).astype(int)
inside = (ij[:, 0] >= 0) & (ij[:, 0] < height.shape[0]) & (ij[:, 1] >= 0) & (ij[:, 1] < height.shape[1])
ground_z = np.full(len(points), np.nan)
ground_z[inside] = height[ij[inside, 0], ij[inside, 1]]
above = points[:, 2] - ground_z
sel = (~is_ground) & (dist_walk < args.near) & np.isfinite(above) & (above > 0.15) & (above < 6.0)
pts = points[sel]
print(f"{len(pts):,} near-walk, non-ground map points to explain")

# model surfaces, sampled
samples = []
facade_index = json.loads((model / "facades" / "index.json").read_text())
for f in facade_index:
    if args.base_only and int(f["id"][1:]) >= 100:
        continue
    front0, front1, normal = (np.array(f["box"][k]) for k in ("front0", "front1", "normal"))
    length = np.linalg.norm(front1 - front0)
    along = (front1 - front0) / length
    s = np.arange(0, length, args.spacing)
    z = np.arange(f["bottom"], min(f["top"], f["bottom"] + 8), args.spacing)
    S, Z = np.meshgrid(s, z)
    open_spans = f.get("open", [])
    keep = np.ones_like(S, bool)
    for s0, s1, h in open_spans:
        keep &= ~((S > s0) & (S < s1) & (Z < f["bottom"] + h))
    xy = front0 + S[keep][:, None] * along
    samples.append(np.c_[xy, Z[keep]])
import sys  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import library as lib  # noqa: E402

for f in sorted((model / "objects").glob("obj*.json")):
    if args.base_only and f.stem.startswith("obj9"):
        continue
    for m in lib.placed_meshes(json.loads(f.read_text()), f.parent):
        n = max(20, int(m.area / args.spacing**2))
        samples.append(trimesh.sample.sample_surface_even(m, n)[0])
surface = np.vstack(samples)
print(f"{len(surface):,} model surface samples")
d, _ = cKDTree(surface).query(pts, distance_upper_bound=args.gap + 0.01)
unexplained = pts[d > args.gap]
coverage = 1 - len(unexplained) / max(1, len(pts))
print(f"coverage: {coverage:.1%} of near-walk map points lie within {args.gap} m of a model")

# clusters of the unexplained
tree = cKDTree(unexplained)
pairs = tree.query_pairs(0.25, output_type="ndarray")
graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(unexplained),) * 2)
n_comp, label = connected_components(graph, directed=False)
colored = np.load(sb / "colored_voxels.npz")
ctree = cKDTree(colored["xyz"])
clusters = []
points_dir = model / ("residual_base_points" if args.base_only else "residual_points")
points_dir.mkdir(exist_ok=True)
for old in points_dir.glob("*.npz"):
    old.unlink()
for k in range(n_comp):
    member = unexplained[label == k]
    if len(member) < args.min_points:
        continue
    lo, hi = member.min(0), member.max(0)
    centered = member[:, :2] - member[:, :2].mean(0)
    _, sv, vt = np.linalg.svd(centered, full_matrices=False)
    spread = sv / np.sqrt(len(member))
    ext = 4 * spread  # ~ full width along each principal axis
    ii = tuple(np.clip(np.floor((member[:, :2].mean(0) - origin) / cell).astype(int), 0, np.array(height.shape) - 1))
    ground = float(height[ii]) if np.isfinite(height[ii]) else float(lo[2])
    dist_c, idx_c = ctree.query(member, distance_upper_bound=0.1)
    ok = np.isfinite(dist_c)
    rgb = np.median(colored["rgb"][idx_c[ok]], axis=0).tolist() if ok.any() else None
    tall = hi[2] - ground
    clusters.append(
        {
            "center": member.mean(0).round(3).tolist(),
            "size": [round(float(ext[0]), 2), round(float(ext[1]), 2), round(float(hi[2] - lo[2]), 2)],
            "yaw": round(float(np.arctan2(vt[0, 1], vt[0, 0])), 3),
            "ground_z": round(ground, 3),
            "bottom_above_ground": round(float(lo[2] - ground), 2),
            "top_above_ground": round(float(tall), 2),
            "points": int(len(member)),
            "rgb": rgb,
            "pole_shaped": bool(ext[0] < 0.8 and tall > 1.8 and lo[2] - ground < 0.6),
            "_member": member,
        }
    )
clusters.sort(key=lambda c: -c["points"])
for i, c in enumerate(clusters):
    c["id"] = f"r{i:04d}"
    c["points_file"] = f"{points_dir.name}/{c['id']}.npz"
    np.savez_compressed(model / c["points_file"], xyz=c.pop("_member").astype(np.float32))
(model / ("residual_base.json" if args.base_only else "residual.json")).write_text(json.dumps({"gap_m": args.gap, "near_m": args.near, "coverage": coverage, "points": int(len(pts)), "unexplained": int(len(unexplained)), "clusters": clusters}, indent=1))
print(f"{len(clusters)} clusters of at least {args.min_points} points; {sum(c['pole_shaped'] for c in clusters)} pole-shaped")
