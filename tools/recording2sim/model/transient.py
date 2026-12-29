"""Vehicles that left during the walk. A walk that passes a spot twice (a loop's start and end) can see a car
parked there on one pass and the curb empty on the other; fused, it becomes one parked car, which the viewframes from
the empty pass then show where the real image has none (aic_loop1's vf02). For each vehicle: every keyframe where its
spot is in clear view (in the image, 3-10 m away, nothing outside its own box in front of it), grouped into passes (no
keyframe for 60 s ends a pass); a pass with at least --min-views clear views and no detection of it means it was not
there then, and the scene is the later pass, so a vehicle a later pass found gone is not part of it. Writes model/transient.json; build_objects.py leaves those out.

usage: python transient.py <sim_build> [--min-views 4]
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

parser = argparse.ArgumentParser()
parser.add_argument("sim_build", type=Path)
parser.add_argument("--min-views", type=int, default=4)
parser.add_argument("--gap", type=float, default=60.0, help="s without a clear view that ends a pass")
args = parser.parse_args()

sb = args.sim_build
objects = {o["id"]: o for o in json.loads((sb / "detect" / "objects.json").read_text())["objects"]}
decisions = [json.loads(line) for line in (sb / "model" / "decisions.jsonl").read_text().splitlines() if line.strip()]
cam = json.loads((sb / "camera.json").read_text())
K, D, W, H = np.array(cam["K"]), np.array(cam["D"]), cam["width"], cam["height"]
keyframes = json.loads((sb / "keyframes.json").read_text())["keyframes"]
poses = np.array([k["T_map_cam"] for k in keyframes])
corr = sb / "verify" / "camera_correction.json"
if corr.exists():
    poses = poses @ np.array(json.loads(corr.read_text())["T_cam_corrected"])
ts = np.array([k["ts"] for k in keyframes])
points = np.load(sb / "map_points.npz")["xyz"].astype(np.float64)
tree = cKDTree(points[:, :2])

out = {}
for dec in decisions:
    if dec["build"] != "car":
        continue
    o = objects[dec["id"]]
    center = np.array(o["box"]["center"])
    # a detection is of this object only if its box matches the object's own box in that frame, in place and size:
    # the map holds every pass at once, so a car far out in the street at 52 s (a small box in the same direction) was
    # lifted onto the points of a car that only parked at that curb later (vf02), and must not count as seeing it then
    b = o["box"]
    half = np.array(b["size"]) / 2
    R = np.array([[np.cos(b["yaw"]), -np.sin(b["yaw"]), 0], [np.sin(b["yaw"]), np.cos(b["yaw"]), 0], [0, 0, 1]])
    corners = center + (np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * half) @ R.T
    seen = set()
    for f in o["frames"]:
        k = f["index"]
        Ti = np.linalg.inv(poses[k])
        pc = corners @ Ti[:3, :3].T + Ti[:3, 3]
        if (pc[:, 2] <= 0.3).any():
            continue
        uv, _ = cv2.projectPoints(pc, np.zeros(3), np.zeros(3), K, D)
        uv = uv.reshape(-1, 2)
        px0, py0 = np.clip(uv.min(0), 0, [W, H])
        px1, py1 = np.clip(uv.max(0), 0, [W, H])
        x0, y0, x1, y1 = f["bbox"]
        inter = max(0, min(x1, px1) - max(x0, px0)) * max(0, min(y1, py1) - max(y0, py0))
        union = (x1 - x0) * (y1 - y0) + (px1 - px0) * (py1 - py0) - inter
        if union > 0 and inter / union > 0.15:
            seen.add(k)
    near = np.nonzero(np.linalg.norm(poses[:, :3, 3] - center, axis=1) < 10)[0]
    clear = []
    for k in near:
        Ti = np.linalg.inv(poses[k])
        pc = Ti[:3, :3] @ center + Ti[:3, 3]
        if not 3 < pc[2] < 10:
            continue
        uv, _ = cv2.projectPoints(pc[None], np.zeros(3), np.zeros(3), K, D)
        u, v = uv.ravel()
        if not (50 < u < W - 50 and 50 < v < H - 50):
            continue
        # nothing in front of it: no map point within 0.5 m of the line of sight, more than 1 m short of it
        ray = center - poses[k, :3, 3]
        dist = np.linalg.norm(ray)
        steps = np.arange(0.8, dist, 0.25)
        samples = poses[k, :3, 3] + np.outer(steps / dist, ray)
        # the object's own points don't hide it (the map holds it even on the pass it was absent): only what lies
        # outside its box, grown by 0.3 m, can
        local = (samples - center) @ R
        samples = samples[(np.abs(local) > half + 0.3).any(axis=1)]
        blocked = False
        for p in samples:
            idx = tree.query_ball_point(p[:2], 0.25)
            if idx and np.any(np.abs(points[idx, 2] - p[2]) < 0.4):
                blocked = True
                break
        if not blocked:
            clear.append(int(k))
    clear.sort(key=lambda k: ts[k])
    passes = []
    for k in clear:
        if passes and ts[k] - ts[passes[-1][-1]] < args.gap:
            passes[-1].append(k)
        else:
            passes.append([k])
    # the scene is the walk's later pass (later_viewframes.py moves the viewframes there): a vehicle goes only if a
    # pass after its last sighting found its spot empty; one that parked later (seen only then) stays
    last_seen = max((ts[k] for k in seen), default=-np.inf)
    absent = [p for p in passes if len(p) >= args.min_views and not (set(p) & seen) and ts[p[0]] > last_seen]
    if absent:
        t0 = ts[0]
        out[dec["id"]] = {
            "note": dec.get("note", ""),
            "seen_at_s": sorted({round(float(ts[f] - t0)) for f in seen if f < len(ts)}),
            "empty_at_s": [[round(float(ts[p[0]] - t0)), round(float(ts[p[-1]] - t0)), len(p)] for p in absent],
        }
(sb / "model" / "transient.json").write_text(json.dumps(out, indent=1))
print(f"{len(out)} vehicles came or went during the walk: {sorted(out)}")
