"""Repaint each facade's street face (model/facades/f<id>.png, made by facade_model.py) from the keyframe photos: every
texel of the wall plane is projected into the keyframes that face it (lens distortion applied), kept only where the
map's nearest surface there is the wall (so cars, trees, poles in front, and sky past the wall's top, are not painted), and the median taken over
each texel's close, head-on views. Texels no photo saw keep facade_model.py's color.

Only for facades built with `facade_model.py --photo` (the old look); facades with a material are skipped.

usage: python facade_photo.py <sim_build> <out>
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
import trimesh

parser = argparse.ArgumentParser()
parser.add_argument("sim_build", type=Path)
parser.add_argument("out", type=Path)
parser.add_argument("--texel", type=float, default=0.05)
parser.add_argument("--max-distance", type=float, default=25.0, help="farthest a keyframe may be from the wall (m)")
parser.add_argument("--max-views", type=int, default=24, help="keyframes used per wall stretch at most (the nearest)")
parser.add_argument("--chunk", type=float, default=4.0, help="wall stretch (m) that picks its own nearest keyframes")
parser.add_argument("--depth-slack", type=float, default=0.5, help="m a texel may sit behind the map's nearest surface")
parser.add_argument("--zbuffer-scale", type=int, default=4, help="depth image is this many times smaller than the photo")
parser.add_argument("--zbuffer-grow", type=int, default=7, help="each map point fills this many depth pixels across (map points are sparse at range)")
parser.add_argument("--pose-correction", help="camera_correction.json from camera_check.py (default <sim_build>/verify/ one if present; 'none' = off)")
parser.add_argument("--min-views", type=int, default=3, help="a texel is painted only when this many good views saw it (so thin things not in the map, like wires, drop out)")
parser.add_argument("--only", nargs="*", default=None, help="facade ids to do (default all)")
args = parser.parse_args()

camera = json.loads((args.sim_build / "camera.json").read_text())
K, D = np.array(camera["K"]), np.array(camera["D"])
W, H = camera["width"], camera["height"]
keyframes = json.loads((args.sim_build / "keyframes.json").read_text())["keyframes"]
poses = np.array([k["T_map_cam"] for k in keyframes])
correction = Path(args.pose_correction or args.sim_build / "verify" / "camera_correction.json")
if args.pose_correction != "none" and correction.exists():
    poses = poses @ np.array(json.loads(correction.read_text())["T_cam_corrected"])
centers = poses[:, :3, 3]
facades = {f["id"]: f for f in json.loads((args.sim_build / "detect" / "facades.json").read_text())["facades"]}
if (args.out / "facades_extra.json").exists():
    facades.update({f["id"]: f for f in json.loads((args.out / "facades_extra.json").read_text())["facades"]})
index = json.loads((args.out / "facades" / "index.json").read_text())
points = np.load(args.sim_build / "map_points.npz")["xyz"].astype(np.float64)
tree2d = cKDTree(points[:, :2])
zs = args.zbuffer_scale
Kz = K.copy()
Kz[:2] /= zs
zw, zh = W // zs, H // zs
zcache: dict[int, np.ndarray] = {}
image_cache: dict[int, np.ndarray] = {}


def zbuffer(k: int) -> np.ndarray:
    """Nearest map-point depth per (downscaled) pixel of keyframe k."""
    if k in zcache:
        return zcache[k]
    T = np.linalg.inv(poses[k])
    near = points[tree2d.query_ball_point(centers[k, :2], args.max_distance + 5)]
    cam = near @ T[:3, :3].T + T[:3, 3]
    cam = cam[cam[:, 2] > 0.2]
    uv = cam[:, :2] / cam[:, 2:3] * [Kz[0, 0], Kz[1, 1]] + [Kz[0, 2], Kz[1, 2]]
    u, v = uv[:, 0].astype(int), uv[:, 1].astype(int)
    ok = (u >= 0) & (u < zw) & (v >= 0) & (v < zh)
    z = np.full(zw * zh, np.inf)
    np.minimum.at(z, v[ok] * zw + u[ok], cam[ok, 2])
    z = z.reshape(zh, zw)
    # map points are sparse at range: let each fill its neighbours
    z = cv2.erode(np.where(np.isinf(z), 1e6, z).astype(np.float32), np.ones((args.zbuffer_grow, args.zbuffer_grow), np.uint8))
    zcache[k] = z
    if len(zcache) > 200:
        zcache.pop(next(iter(zcache)))
    return z


def photo(k: int) -> np.ndarray:
    if k not in image_cache:
        image_cache[k] = cv2.cvtColor(cv2.imread(str(args.sim_build / keyframes[k]["file"])), cv2.COLOR_BGR2RGB)
        if len(image_cache) > 120:
            image_cache.pop(next(iter(image_cache)))
    return image_cache[k]


for entry in index:
    fid = entry["facade"]
    if args.only and str(fid) not in args.only:
        continue
    if entry.get("look") == "material":
        continue  # built with a PBR material (facade_model.py without --photo): nothing to repaint
    box = entry["box"]
    front0, front1, normal = np.array(box["front0"]), np.array(box["front1"]), np.array(box["normal"])
    length = np.linalg.norm(front1 - front0)
    along = (front1 - front0) / length
    bottom, top = entry["bottom"], entry["top"]
    path = args.out / "facades" / f"{entry['id']}.png"
    base = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB).astype(np.float64)
    h, w = base.shape[:2]
    # keyframes on the street side, near enough, looking at the wall
    rel = centers[:, :2] - front0
    s = np.clip(rel @ along, 0, length)
    side = rel @ normal
    closest = front0 + s[:, None] * along
    dist = np.linalg.norm(centers[:, :2] - closest, axis=1)
    forward = poses[:, :3, 2]
    facing = -(forward[:, :2] @ normal) / np.maximum(np.linalg.norm(forward[:, :2], axis=1), 1e-6)
    usable = (side > 0.5) & (dist < args.max_distance) & (facing > -0.3)
    painted = base.reshape(h, w, 3).copy()
    seen_all = np.zeros((h, w), bool)
    used = set()
    # wall stretches of --chunk m, each painted from the keyframes nearest it
    step = max(1, int(round(args.chunk / length * w)))
    for c0 in range(0, w, step):
        c1 = min(w, c0 + step)
        mid = (c0 + c1) / 2 * length / w
        reach = np.abs(rel @ along - mid)
        near = np.nonzero(usable & (reach < args.chunk / 2 + args.max_distance * 0.6))[0]
        candidates = near[np.argsort(np.hypot(reach[near], side[near]))[: args.max_views]]
        used.update(candidates.tolist())
        cols, rows = np.meshgrid((np.arange(c0, c1) + 0.5) * length / w, np.arange(h) + 0.5)
        zt = top - rows * (top - bottom) / h
        xy = front0 + cols[..., None] * along
        texels = np.dstack([xy, zt]).reshape(-1, 3)
        samples = np.full((len(candidates), len(texels), 3), np.nan, np.float32)
        weights = np.zeros((len(candidates), len(texels)), np.float32)
        for vi, k in enumerate(candidates):
            T = np.linalg.inv(poses[k])
            cam = texels @ T[:3, :3].T + T[:3, 3]
            front = cam[:, 2] > 0.5
            if not front.any():
                continue
            idx = np.nonzero(front)[0]
            uv, _ = cv2.projectPoints(cam[idx], np.zeros(3), np.zeros(3), K, D)
            uv = uv.reshape(-1, 2)
            inside = (uv[:, 0] >= 1) & (uv[:, 0] < W - 1) & (uv[:, 1] >= 1) & (uv[:, 1] < H - 1)
            idx, uv = idx[inside], uv[inside]
            if not len(idx):
                continue
            z = zbuffer(k)
            zu = np.clip((cam[idx, 0] / cam[idx, 2] * Kz[0, 0] + Kz[0, 2]).astype(int), 0, zw - 1)
            zv = np.clip((cam[idx, 1] / cam[idx, 2] * Kz[1, 1] + Kz[1, 2]).astype(int), 0, zh - 1)
            # the map's nearest surface there must be the wall itself: nothing in front (a pole, a car), and not empty (sky)
            visible = np.abs(cam[idx, 2] - z[zv, zu]) <= args.depth_slack
            idx, uv = idx[visible], uv[visible]
            if not len(idx):
                continue
            img = photo(k)
            # bilinear sample (cv2.remap can't take this many points in one row)
            x0, y0 = np.floor(uv[:, 0]).astype(int), np.floor(uv[:, 1]).astype(int)
            fx, fy = (uv[:, 0] - x0)[:, None], (uv[:, 1] - y0)[:, None]
            colors = (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x0 + 1] * fx * (1 - fy) + img[y0 + 1, x0] * (1 - fx) * fy + img[y0 + 1, x0 + 1] * fx * fy)
            ray = texels[idx] - centers[k]
            rng = np.linalg.norm(ray, axis=1)
            head_on = np.abs(ray[:, :2] @ normal) / rng
            weight = head_on / np.maximum(rng, 1.0)
            samples[vi, idx] = colors
            weights[vi, idx] = weight
        # per texel: the median over its good views (weight within 4x of its best), so a wire or passer-by seen in one
        # view drops out, and far, oblique views don't blur the close ones
        best = weights.max(0)
        good = (weights >= best[None] / 4) & (weights > 0)
        seen = good.sum(0) >= args.min_views
        samples[~good] = np.nan
        block = painted[:, c0:c1].reshape(-1, 3)
        block[seen] = np.nanmedian(samples[:, seen], axis=0)
        painted[:, c0:c1] = block.reshape(h, c1 - c0, 3)
        seen_all[:, c0:c1] = seen.reshape(h, c1 - c0)
    seen = seen_all
    candidates = used
    mask = seen.astype(np.float32)
    edge = cv2.GaussianBlur(mask, (0, 0), 2.0)
    painted = painted * edge[..., None] + base * (1 - edge[..., None])
    cv2.imwrite(str(path), cv2.cvtColor(painted.clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    # the viewer's .glb embeds the texture: put the repainted one in
    glb = path.with_suffix(".glb")
    mesh = trimesh.load(glb, force="mesh")
    mesh.visual.material.baseColorTexture = Image.fromarray(painted.clip(0, 255).astype(np.uint8))
    mesh.export(glb)
    entry["photo_seen"] = float(seen.mean())
    entry["photo_views"] = int(len(candidates))
    print(f"{entry['id']}: {len(candidates)} keyframes, {seen.mean():.0%} of the wall painted from photos")
(args.out / "facades" / "index.json").write_text(json.dumps(index, indent=1))
