"""Is the camera model right? Lines up the voxel render (render_viewframes.py) with the real image per viewframe.

    python camera_check.py VERIFY_ROUND_DIR [--sim-build DIR] [--names vf03 vf16 ...] [--time-offsets]

Two kinds of model edges are scored against the real image's edges (Canny on a contrast-boosted grey):
    depth edges   where the voxel depth jumps (outlines of poles, cars, wall ends): pure geometry, independent of
                  the images, so this is the real test
    color edges   edges of the voxel colors (those colors were averaged from these same images, so this only
                  shows whether the averaging stayed sharp)
Score = share of model edge pixels with a real edge within 3 px, higher is better (noise edges add a constant).
It searches an image shift (dx, dy) of +-16 px: a consistent shift over viewframes means a mount rotation or
principal point error (1 px is about 0.09 degrees at fx 613). With --time-offsets it re-splats each viewframe
with the pose at ts + dt (dt from -0.2 to +0.2 s) to look for a camera-lidar time offset.

Writes VERIFY_ROUND_DIR/<name>/camera_check.jpg (real image, real edges green, voxel depth edges red, both = yellow)
and VERIFY_ROUND_DIR/camera_check.json.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from labels import put_label
from render_viewframes import clean_voxel_mask, find_sim_build, load_camera, load_pose_correction, splat_points


def real_edges(real: np.ndarray) -> np.ndarray:
    grey = cv2.cvtColor(real, cv2.COLOR_BGR2GRAY)
    grey = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(grey)
    grey = cv2.GaussianBlur(grey, (5, 5), 1.2)
    return cv2.Canny(grey, 40, 110) > 0


def fill_holes(depth: np.ndarray, passes: int = 8) -> np.ndarray:
    """Grow the nearest neighbor depth into empty pixels (the gaps between splats)."""
    depth = depth.astype(np.float32).copy()
    for _ in range(passes):
        empty = depth == 0
        if not empty.any():
            break
        grown = cv2.erode(np.where(depth > 0, depth, 1e4).astype(np.float32), np.ones((3, 3), np.uint8))
        take = empty & (grown < 1e4)
        depth[take] = grown[take]
    return depth


def depth_edges(depth: np.ndarray, min_jump_m: float = 0.5, min_ratio: float = 1.25, min_depth: float = 3.0, max_depth: float = 20.0) -> np.ndarray:
    """Near side of an outline: a pixel whose 5x5 neighborhood holds a surface at least min_jump_m and min_ratio
    farther, on a hole-filled depth (so splat gaps don't count), between min_depth and max_depth m (nearer than
    3 m the 4 cm voxels splat into a mosaic of squares whose edges are not outlines). Pure geometry."""
    filled = fill_holes(depth)
    valid = filled > 0
    far = cv2.dilate(filled, np.ones((5, 5), np.uint8))
    near = cv2.erode(np.where(valid, filled, 1e4).astype(np.float32), np.ones((3, 3), np.uint8))
    jump = valid & (far > filled * min_ratio) & (far - filled > min_jump_m) & (filled <= near + 1e-3) & (filled > min_depth) & (filled < max_depth)
    return jump


def color_edges(image: np.ndarray, depth: np.ndarray) -> np.ndarray:
    grey = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (5, 5), 1.2)
    edges = cv2.Canny(grey, 30, 90) > 0
    valid = cv2.erode((depth > 0).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    return edges & valid


def shift_scores(model: np.ndarray, distance: np.ndarray, search: int = 16, inlier_px: float = 3.0):
    """Share of model edge pixels with a real edge within inlier_px, for each image shift; higher is better.
    Returns ((best share, dx, dy), share at no shift)."""
    ys, xs = np.nonzero(model)
    height, width = distance.shape
    best, at_zero = None, float("nan")
    grid = np.full((2 * search + 1, 2 * search + 1), np.nan)
    for dy in range(-search, search + 1):
        for dx in range(-search, search + 1):
            u, v = xs + dx, ys + dy
            inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
            if inside.sum() < 200:
                continue
            share = float((distance[v[inside], u[inside]] <= inlier_px).mean())
            grid[dy + search, dx + search] = share
            if dx == 0 and dy == 0:
                at_zero = share
            if best is None or share > best[0]:
                best = (share, dx, dy)
    shift_scores.last_grid = grid
    return best or (float("nan"), 0, 0), at_zero


def pose_at(traj, ts: float) -> np.ndarray:
    times, poses = traj["ts"], traj["T_map_cam"]
    i = int(np.clip(np.searchsorted(times, ts), 1, len(times) - 1))
    a, b = i - 1, i
    t = (ts - times[a]) / (times[b] - times[a])
    rotation = Slerp([0, 1], Rotation.from_matrix(poses[[a, b], :3, :3]))(t).as_matrix()
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[:3, 3] = (1 - t) * poses[a, :3, 3] + t * poses[b, :3, 3]
    return pose


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("round", type=Path)
    parser.add_argument("--sim-build", type=Path)
    parser.add_argument("--names", nargs="*")
    parser.add_argument("--time-offsets", action="store_true")
    args = parser.parse_args()
    sim_build = args.sim_build or find_sim_build(args.round)
    k, d, width, height = load_camera(sim_build, None)
    folders = sorted(p.parent for p in args.round.glob("*/voxel_depth.npy"))
    if args.names:
        folders = [f for f in folders if any(f.name.startswith(n) for n in args.names)]
    voxels = traj = None
    if args.time_offsets:
        loaded = np.load(sim_build / "colored_voxels.npz")
        keep = clean_voxel_mask(sim_build, loaded["xyz"], float(loaded["voxel_size"]))
        voxels = (loaded["xyz"][keep], loaded["rgb"][keep], float(loaded["voxel_size"]))
        traj = np.load(sim_build / "traj.npz")
        correction = np.array(json.loads((args.round / "render.json").read_text()).get("pose_correction", np.eye(4).tolist()))

    results, grids, grid_names = [], [], []
    for folder in folders:
        real = cv2.imread(str(folder / "real.jpg"))
        depth = np.load(folder / "voxel_depth.npy").astype(np.float32)
        image = cv2.imread(str(folder / "voxels.png"))
        edges = real_edges(real)
        distance = cv2.distanceTransform((~edges).astype(np.uint8), cv2.DIST_L2, 5)
        model_depth = depth_edges(depth)
        model_color = color_edges(image, depth)
        (depth_best, ddx, ddy), depth_zero = shift_scores(model_depth, distance)
        if model_depth.sum() >= 300:
            grids.append(shift_scores.last_grid)
            grid_names.append(folder.name)
        (color_best, cdx, cdy), color_zero = shift_scores(model_color, distance)
        result = {"name": folder.name, "depth_edge_px": int(model_depth.sum()),
                  "depth_score_at_0": round(depth_zero, 2), "depth_best_shift": [ddx, ddy], "depth_score_best": round(depth_best, 2),
                  "color_score_at_0": round(color_zero, 2), "color_best_shift": [cdx, cdy], "color_score_best": round(color_best, 2)}
        if args.time_offsets:
            view = json.loads((folder / "view.json").read_text())
            by_dt = {}
            for dt in np.round(np.arange(-0.2, 0.2001, 0.05), 3):
                _, _, shifted_depth = splat_points(voxels[0], voxels[1], pose_at(traj, view["ts"] + dt) @ correction, k, d, width, height, voxels[2])
                _, zero = shift_scores(depth_edges(shifted_depth), distance, search=0)
                by_dt[float(dt)] = round(zero, 2)
            result["depth_score_by_dt"] = by_dt
        results.append(result)
        print(json.dumps(result))
        overlay = (real.astype(np.float32) * 0.6).astype(np.uint8)
        thick_real = cv2.dilate(edges.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
        thick_model = cv2.dilate(model_depth.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        overlay[thick_real] = (0, 200, 0)
        overlay[thick_model] = (0, 0, 255)
        overlay[thick_real & thick_model] = (0, 255, 255)
        overlay = put_label(overlay, f"{folder.name}  depth edges on a real edge: {depth_zero:.0%} at 0, best {depth_best:.0%} at ({ddx},{ddy})",
                            (10, 8), size=24)
        cv2.imwrite(str(folder / "camera_check.jpg"), overlay, [cv2.IMWRITE_JPEG_QUALITY, 85])
    shifts = np.array([r["depth_best_shift"] for r in results])
    common = None
    if grids:
        mean_grid = np.nanmean(np.array(grids), axis=0)
        search = (mean_grid.shape[0] - 1) // 2
        cy, cx = np.unravel_index(np.nanargmax(mean_grid), mean_grid.shape)
        common = {"shift": [int(cx - search), int(cy - search)], "mean_share_at_shift": round(float(mean_grid[cy, cx]), 3),
                  "mean_share_at_0": round(float(mean_grid[search, search]), 3), "frames": len(grids)}
        fx = k[0, 0]
        common["as_rotation_deg"] = {"yaw_about_camera_y": round(float(np.degrees(np.arctan(-common["shift"][0] / fx))), 3),
                                     "pitch_about_camera_x": round(float(np.degrees(np.arctan(common["shift"][1] / fx))), 3)}
        print("one shift for all viewframes:", common)
        np.savez(args.round / "camera_check_grids.npz", grids=np.array(grids), names=np.array(grid_names))
    summary = {"viewframes": results, "common_shift": common,
               "median_depth_best_shift": np.median(shifts, axis=0).tolist() if len(shifts) else None,
               "median_depth_score_at_0": float(np.nanmedian([r["depth_score_at_0"] for r in results])) if results else None}
    (args.round / "camera_check.json").write_text(json.dumps(summary, indent=1))
    print("median best shift (depth edges):", summary["median_depth_best_shift"])


if __name__ == "__main__":
    main()
