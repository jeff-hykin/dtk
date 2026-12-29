"""Lift every 2D detection in detections.jsonl onto the map points it covers: project the (voxel-thinned) map into
each keyframe through traj pose + camera.json (with distortion), keep only the nearest surface per image cell
(z-buffer), erode each mask so its edge doesn't bleed onto walls and ground, drop ground points for upright
classes (ground classes keep only ground points), and keep the largest depth-contiguous run of what is left.
Writes lift.npz: one row per detection plus the concatenated map-point indices of each."""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
from detect_common import DROP, GROUND_CLASSES, VOCAB, load_camera, load_ground, load_keyframes, project, voxel_downsample  # noqa: E402
from detect_frames import decode_mask  # noqa: E402


def zbuffer_visible(uv, depth, w, h, cell, tol_m, tol_frac):
    """Which projected points are on the nearest surface: a min-depth grid of cell-pixel cells, spread by a 3x3
    min filter so sparse near surfaces still hide what is behind them."""
    gw, gh = int(np.ceil(w / cell)), int(np.ceil(h / cell))
    flat = (uv[:, 1] // cell).astype(int) * gw + (uv[:, 0] // cell).astype(int)
    zmin = np.full(gw * gh, np.inf, np.float32)
    np.minimum.at(zmin, flat, depth)
    zmin = ndi.minimum_filter(zmin.reshape(gh, gw), size=3).ravel()
    return depth <= zmin[flat] + tol_m + tol_frac * depth


def largest_depth_run(depth, gap_m, gap_frac):
    """Mask of the largest run of points whose sorted depths have no gap bigger than gap_m + gap_frac * depth."""
    order = np.argsort(depth)
    d = depth[order]
    breaks = np.flatnonzero(np.diff(d) > gap_m + gap_frac * d[:-1]) + 1
    runs = np.split(np.arange(len(d)), breaks)
    best = max(runs, key=len)
    keep = np.zeros(len(depth), bool)
    keep[order[best]] = True
    return keep


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("build", type=Path, help="sim_build folder (map_points.npz, ground.npz, camera.json, keyframes.json)")
    ap.add_argument("detections", type=Path, nargs="+", help="detections*.jsonl from detect_frames.py")
    ap.add_argument("--out", type=Path, required=True, help="lift.npz to write")
    ap.add_argument("--voxel", type=float, default=0.08, help="map thinning voxel (m)")
    ap.add_argument("--near", type=float, default=0.5)
    ap.add_argument("--far", type=float, default=25.0, help="farthest map point used (m)")
    ap.add_argument("--zcell", type=int, default=4, help="z-buffer cell (pixels)")
    ap.add_argument("--erode-frac", type=float, default=0.08, help="mask erosion as a fraction of the box's short side")
    ap.add_argument("--min-points", type=int, default=5)
    ap.add_argument("--reuse", type=Path, help="an earlier lift.npz made with the same settings: its frames are not redone")
    a = ap.parse_args()

    K, D, w, h = load_camera(a.build)
    keyframes = load_keyframes(a.build)
    xyz_all = np.load(a.build / "map_points.npz")["xyz"]
    is_ground_all, *_ = load_ground(a.build)
    sub = voxel_downsample(xyz_all, a.voxel)
    xyz, is_ground = xyz_all[sub].astype(np.float64), is_ground_all[sub]
    del xyz_all, is_ground_all
    print(f"map thinned to {len(xyz)} points at {a.voxel} m", flush=True)
    tree = cKDTree(xyz[:, :2])
    label_id = {c: i for i, c in enumerate(VOCAB)}

    rows, point_chunks = [], []
    t0 = time.time()
    # one record per frame (a frame two processes both did counts once)
    lines = sorted({r["frame"]: r for f in a.detections for r in map(json.loads, filter(str.strip, f.open()))}.values(), key=lambda r: r["frame"])
    old = dict(np.load(a.reuse)) if a.reuse and a.reuse.exists() else None
    if old is not None:
        assert len(old["sub"]) == len(sub), "--reuse lift was made from a different map or voxel size"
        reused = set(old["frames_done"].tolist()) & {r["frame"] for r in lines}
        lines = [r for r in lines if r["frame"] not in reused]
        print(f"reusing {len(reused)} frames from {a.reuse}", flush=True)
    for n, rec in enumerate(lines):
        dets = [d for d in rec["dets"] if d["label"] not in DROP]
        if not dets:
            continue
        T = keyframes[rec["frame"]]["T_map_cam"]
        near_idx = np.array(tree.query_ball_point(T[:2, 3], a.far), dtype=np.int64)
        p_cam = (xyz[near_idx] - T[:3, 3]) @ T[:3, :3]
        front = (p_cam[:, 2] > a.near) & (np.linalg.norm(p_cam, axis=1) < a.far)
        near_idx, p_cam = near_idx[front], p_cam[front]
        uv = project(p_cam, K, D)
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        near_idx, p_cam, uv = near_idx[inside], p_cam[inside], uv[inside]
        depth = np.linalg.norm(p_cam, axis=1).astype(np.float32)
        vis = zbuffer_visible(uv, depth, w, h, a.zcell, 0.25, 0.03)
        near_idx, uv, depth = near_idx[vis], uv[vis].astype(int), depth[vis]
        ground = is_ground[near_idx]
        for j, d in enumerate(dets):
            x0, y0, x1, y1 = d["box"]
            mask = decode_mask(d["mask"], d["box"])
            k = max(3, int(a.erode_frac * min(x1 - x0, y1 - y0))) | 1
            mask = cv2.erode(mask.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
            inbox = (uv[:, 0] >= x0) & (uv[:, 0] < x1) & (uv[:, 1] >= y0) & (uv[:, 1] < y1)
            sel = np.flatnonzero(inbox)
            sel = sel[mask[uv[sel, 1] - y0, uv[sel, 0] - x0]]
            sel = sel[ground[sel]] if d["label"] in GROUND_CLASSES else sel[~ground[sel]]
            if len(sel) < a.min_points:
                continue
            sel = sel[largest_depth_run(depth[sel], 0.6, 0.08)]
            if len(sel) < a.min_points:
                continue
            border = x0 <= 2 or y0 <= 2 or x1 >= w - 2 or y1 >= h - 2
            rows.append((rec["frame"], j, label_id[d["label"]], d["conf"], rec["blur"], x0, y0, x1, y1, int(border),
                         int(mask.sum()), len(sel), float(np.median(depth[sel])), *T[:3, 3]))
            point_chunks.append(near_idx[sel].astype(np.int32))
        if n % 100 == 0:
            print(f"{n}/{len(lines)} frames, {len(rows)} lifted detections, {(time.time() - t0) / (n + 1):.2f} s/frame", flush=True)

    rows = np.array(rows, dtype=np.float64).reshape(-1, 16)
    out = {
        "frame": rows[:, 0].astype(np.int32), "det": rows[:, 1].astype(np.int16), "label": rows[:, 2].astype(np.int16),
        "conf": rows[:, 3].astype(np.float32), "blur": rows[:, 4].astype(np.float32), "box": rows[:, 5:9].astype(np.int16),
        "border": rows[:, 9].astype(bool), "mask_px": rows[:, 10].astype(np.int32), "depth": rows[:, 12].astype(np.float32),
        "cam": rows[:, 13:16].astype(np.float32),
    }
    point_lists = point_chunks
    frames_done = [r["frame"] for r in lines]
    if old is not None:
        keep = np.isin(old["frame"], list(reused))
        for k in out:
            out[k] = np.concatenate([old[k][keep], out[k]])
        point_lists = [old["points"][old["offsets"][i]:old["offsets"][i + 1]] for i in np.flatnonzero(keep)] + point_chunks
        frames_done += sorted(reused)
    counts = np.array([len(c) for c in point_lists], np.int64)
    np.savez_compressed(
        a.out, **out, n_points=counts, offsets=np.concatenate([[0], np.cumsum(counts)]),
        points=np.concatenate(point_lists) if point_lists else np.zeros(0, np.int32), frames_done=np.array(sorted(frames_done)),
        sub=sub.astype(np.int64), voxel=a.voxel, vocab=np.array(VOCAB))
    print(f"wrote {a.out}: {len(counts)} detections lifted from {len(frames_done)} frames", flush=True)


if __name__ == "__main__":
    main()
