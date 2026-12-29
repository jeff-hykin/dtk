"""Fit a camera's intrinsics and lens distortion (and, optionally, a small correction to its mount) by lining up
Depth Anything's depth image with the lidar map, over several frames.

Depth Anything V2 (relative) gives each pixel an inverse depth that is right up to a scale and shift per image.
For each frame the visible lidar points are projected with the current camera model and two errors are summed:
1. depth: the depth image sampled where the points land, after the frame's best scale and shift (solved in
   closed form), against 1 / lidar depth;
2. edges: lidar points just in front of a depth jump (the outline of a pole, a car, a door frame) should land on
   an edge of the depth image.
Wrong focal lengths, distortion or mount put those outlines on the wrong pixels, so minimising both pulls the
camera model into place. Two frames are held out and only a fit that lowers their error is accepted.

The principal point and the mount's rotation do almost the same thing to the image (40 px of cy is about 3.7
degrees of pitch at a 613 px focal length), so they are never fitted together: by default the principal point
stays at the CameraInfo's and --fit-mount fits the rotation; --fit-principal is for a camera with no trusted
CameraInfo and a trusted mount. --self-test starts from a deliberately wrong camera and says whether the frames
hold enough to bring it back: run it first on a new rig.

    python calibrate_camera.py keyframes/ map_points.npy mount.npy verify/camera.json \\
        --camera orbbec_color_image --frames 12 40 77 103 [--extra 8] [--fit-mount | --fit-principal] [--self-test]

map_points.npy: Nx3 lidar map points in the same frame as the poses keyframes.py used.
Writes camera.json ({width, height, K, D, distortion_model, mount_correction, errors}) and, next to it,
overlay_<k>.jpg for each held-out frame: lidar points colored by depth on the image, before | after. Look at them:
a good fit puts the colour change of every pole, car edge and doorway on the image's edge.
Needs torch + transformers (dimos's venv has both) and downloads the model (~100 MB) on first use.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def matrix(pose: list[float]) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat(pose[3:7]).as_matrix()
    m[:3, 3] = pose[:3]
    return m


def project(points: np.ndarray, fx, fy, cx, cy, d: np.ndarray) -> np.ndarray:
    """OpenCV's rational lens model (k1 k2 p1 p2 k3 k4 k5 k6) for camera-frame points."""
    x, y = points[:, 0] / points[:, 2], points[:, 1] / points[:, 2]
    r2 = x * x + y * y
    k1, k2, p1, p2, k3, k4, k5, k6 = d
    radial = (1 + k1 * r2 + k2 * r2**2 + k3 * r2**3) / (1 + k4 * r2 + k5 * r2**2 + k6 * r2**3)
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return np.stack([fx * xd + cx, fy * yd + cy], axis=1)


def depth_anything(images: list[np.ndarray], model_name: str) -> list[np.ndarray]:
    """Relative inverse depth per pixel, at each image's own size, divided by its median."""
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModelForDepthEstimation.from_pretrained(model_name).to(device).eval()
    out = []
    for image in images:
        inputs = processor(images=image, return_tensors="pt").to(device)
        with torch.no_grad():
            predicted = model(**inputs).predicted_depth
        resized = torch.nn.functional.interpolate(
            predicted[:, None], size=image.shape[:2], mode="bicubic", align_corners=False
        )[0, 0].cpu().numpy()
        out.append((resized / max(np.median(resized), 1e-6)).astype(np.float32))
    return out


class Frame:
    def __init__(self, k: int, image: np.ndarray, pose: np.ndarray, points: np.ndarray, inverse_depth: np.ndarray):
        self.k, self.image, self.pose, self.points, self.inverse_depth = k, image, pose, points, inverse_depth
        self.blurred = inverse_depth
        self.edges = np.zeros_like(inverse_depth)
        self.selected = np.arange(len(points))
        self.edge_weight = np.zeros(len(points))


def camera_points(frame: Frame, mount: np.ndarray) -> np.ndarray:
    world_to_camera = np.linalg.inv(frame.pose @ mount)
    return frame.points @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]


def select_visible(frame: Frame, params, mount, width, height, cell=6, slack=0.3, most=15000, seed=0):
    """The points the camera saw: in front, inside the image, nearest in their cell of a coarse depth buffer."""
    local = camera_points(frame, mount)
    front = np.flatnonzero(local[:, 2] > 0.5)
    pixel = project(local[front], *params[:4], params[4:12])
    inside = (pixel[:, 0] >= 0) & (pixel[:, 0] < width - 1) & (pixel[:, 1] >= 0) & (pixel[:, 1] < height - 1)
    front, pixel = front[inside], pixel[inside].astype(int)
    cells = (pixel[:, 1] // cell) * (width // cell + 1) + pixel[:, 0] // cell
    nearest = np.full(cells.max() + 1, np.inf)
    np.minimum.at(nearest, cells, local[front, 2])
    visible = front[local[front, 2] < nearest[cells] + slack]
    if len(visible) > most:
        visible = np.random.default_rng(seed).choice(visible, most, replace=False)
    frame.selected = visible
    # how much farther the points just around each one are: big for a point on the near side of an outline
    seen = project(local[visible], *params[:4], params[4:12])
    depth = local[visible, 2]
    neighbours = cKDTree(seen).query_ball_point(seen, 5.0)
    behind = np.array([depth[n].max() for n in neighbours]) - depth
    frame.edge_weight = np.clip(behind / np.maximum(depth, 0.5), 0.0, 1.0)


def depth_edges(inverse_depth: np.ndarray) -> np.ndarray:
    """0..1 edge strength of a depth image: the gradient of its log, scaled by its 99th percentile."""
    gy, gx = np.gradient(np.log(np.maximum(inverse_depth, 1e-4)))
    magnitude = np.hypot(gx, gy)
    return np.clip(magnitude / max(np.percentile(magnitude, 99), 1e-9), 0.0, 1.0)


def frame_errors(frame: Frame, params, mount, width, height) -> np.ndarray:
    """Per selected point: how far the depth image (after this frame's best scale and shift) is from 1 / lidar depth, relative."""
    local = camera_points(frame, mount)[frame.selected]
    pixel = project(local, *params[:4], params[4:12])
    inside = (pixel[:, 0] >= 0) & (pixel[:, 0] < width - 1) & (pixel[:, 1] >= 0) & (pixel[:, 1] < height - 1)
    sampled = map_coordinates(frame.blurred, [pixel[:, 1].clip(0, height - 1), pixel[:, 0].clip(0, width - 1)], order=1)
    target = 1.0 / np.maximum(local[:, 2], 0.5)
    design = np.stack([sampled[inside], np.ones(inside.sum())], axis=1)
    if inside.sum() < 50:
        return np.ones(len(local))
    scale_shift = np.linalg.lstsq(design, target[inside], rcond=None)[0]
    error = np.ones(len(local))  # a point pushed out of the image counts as fully wrong
    error[inside] = (design @ scale_shift - target[inside]) / target[inside]
    on_edge = map_coordinates(frame.edges, [pixel[:, 1].clip(0, height - 1), pixel[:, 0].clip(0, width - 1)], order=1)
    edge_error = frame.edge_weight * (1.0 - on_edge)
    edge_error[~inside] = frame.edge_weight[~inside]
    return np.concatenate([error, edge_error[frame.edge_weight > 0.05]])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("keyframes", type=Path)
    parser.add_argument("map_points", type=Path)
    parser.add_argument("mount", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--camera", required=True, help="camera name in keyframes.json")
    parser.add_argument("--frames", type=int, nargs="*", default=[], help="keyframes to fit on (viewframes are good)")
    parser.add_argument("--extra", type=int, default=8, help="add this many keyframes spread over the walk")
    parser.add_argument("--held-out", type=int, default=2)
    parser.add_argument("--max-range", type=float, default=25.0)
    parser.add_argument("--fit-mount", action="store_true", help="also fit a small mount rotation correction")
    parser.add_argument("--fit-principal", action="store_true", help="also fit the principal point (not with --fit-mount)")
    parser.add_argument("--fit-k3", action="store_true", help="also fit k3 (wide lenses)")
    parser.add_argument("--model", default="depth-anything/Depth-Anything-V2-Small-hf")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="start from a wrong camera (focal lengths -6%%, and the principal point +20 px or the mount pitched 2 degrees) and report whether the fit comes back",
    )
    args = parser.parse_args()
    if args.fit_mount and args.fit_principal:
        parser.error("--fit-mount and --fit-principal fight each other (both move the image): pick one")

    summary = json.loads((args.keyframes / "keyframes.json").read_text())
    info = summary["cameras"][args.camera]["info"]
    width, height = info["width"], info["height"]
    k0 = np.array(info["K"]).reshape(3, 3)
    d0 = np.zeros(8)
    d0[: len(info["D"])] = info["D"][:8]
    with_image = [kf for kf in summary["keyframes"] if args.camera in kf["images"]]
    spread = [with_image[int(i)]["k"] for i in np.linspace(0, len(with_image) - 1, args.extra + 2)[1:-1]] if args.extra else []
    chosen = list(dict.fromkeys(args.frames + spread))
    held = chosen[-args.held_out :] if len(chosen) > args.held_out + 2 else []
    fit_on = [k for k in chosen if k not in held]
    print(f"fitting on keyframes {fit_on}; held out {held}")

    mount = np.load(args.mount)
    points = np.load(args.map_points).astype(np.float64)[:, :3]
    tree = cKDTree(points[:, :2])
    by_index = {kf["k"]: kf for kf in summary["keyframes"]}
    images, poses = [], []
    for k in chosen:
        image_info = by_index[k]["images"][args.camera]
        images.append(cv2.cvtColor(cv2.imread(str(args.keyframes / image_info["file"])), cv2.COLOR_BGR2RGB))
        poses.append(matrix(image_info["pose"]))
    print("running Depth Anything ...")
    inverse_depths = depth_anything(images, args.model)
    frames = {}
    for k, image, pose, inverse_depth in zip(chosen, images, poses, inverse_depths, strict=True):
        near = tree.query_ball_point((pose @ mount)[:2, 3], args.max_range)
        frames[k] = Frame(k, image, pose, points[near], inverse_depth)

    truth = np.array([k0[0, 0], k0[1, 1], k0[0, 2], k0[1, 2]])
    true_mount = mount.copy()
    if args.self_test:
        k0 = k0.copy()
        k0[0, 0] *= 0.94
        k0[1, 1] *= 0.94
        if args.fit_principal:
            k0[0, 2] += 20
            k0[1, 2] += 20
        if args.fit_mount:
            pitch = np.eye(4)
            pitch[:3, :3] = Rotation.from_euler("x", 2.0, degrees=True).as_matrix()
            mount = mount @ pitch
    p0 = np.concatenate([[k0[0, 0], k0[1, 1], k0[0, 2], k0[1, 2]], d0])
    free = [0, 1] + ([2, 3] if args.fit_principal else []) + [4, 5, 6, 7] + ([8] if args.fit_k3 else [])
    # how far each value may wander from the CameraInfo without strong evidence
    spread_of = np.array([0.05 * k0[0, 0], 0.05 * k0[1, 1], 0.03 * width, 0.03 * height, 0.1, 0.1, 0.01, 0.01, 0.1, 0.1, 0.1, 0.1])

    def unpack(x):
        params = p0.copy()
        params[free] = x[: len(free)]
        correction = np.eye(4)
        if args.fit_mount:
            correction[:3, :3] = Rotation.from_rotvec(x[len(free) : len(free) + 3]).as_matrix()
        return params, mount @ correction

    def residuals(x, names):
        params, fitted_mount = unpack(x)
        parts = [frame_errors(frames[k], params, fitted_mount, width, height) for k in names]
        prior = (params[free] - p0[free]) / spread_of[free]
        if args.fit_mount:
            prior = np.concatenate([prior, x[len(free) : len(free) + 3] / np.radians(3.0)])
        return np.concatenate(parts + [prior * np.sqrt(sum(len(frames[k].selected) for k in names) / 1000.0)])

    def score(x, names) -> float:
        params, fitted_mount = unpack(x)
        return float(np.median(np.abs(np.concatenate([frame_errors(frames[k], params, fitted_mount, width, height) for k in names]))))

    x = p0[free].copy()
    if args.fit_mount:
        x = np.concatenate([x, np.zeros(3)])
    start = x.copy()
    for sigma in (6.0, 3.0, 1.5):
        params, fitted_mount = unpack(x)
        for frame in frames.values():
            frame.blurred = gaussian_filter(frame.inverse_depth, sigma)
            frame.edges = gaussian_filter(depth_edges(gaussian_filter(frame.inverse_depth, 1.0)), sigma)
            frame.edges /= max(frame.edges.max(), 1e-9)
            select_visible(frame, params, fitted_mount, width, height)
        before = score(x, fit_on)
        x = least_squares(residuals, x, args=(fit_on,), loss="soft_l1", f_scale=0.1, x_scale="jac", max_nfev=60).x
        print(f"blur {sigma:.1f} px: median error {before:.4f} -> {score(x, fit_on):.4f}")

    for frame in frames.values():
        frame.blurred = gaussian_filter(frame.inverse_depth, 1.5)
        frame.edges = gaussian_filter(depth_edges(gaussian_filter(frame.inverse_depth, 1.0)), 1.5)
        frame.edges /= max(frame.edges.max(), 1e-9)
    errors = {
        "fit_before": score(start, fit_on),
        "fit_after": score(x, fit_on),
        "held_out_before": score(start, held) if held else None,
        "held_out_after": score(x, held) if held else None,
    }
    accepted = not held or errors["held_out_after"] < errors["held_out_before"]
    if args.self_test:
        params, fitted_mount = unpack(x)
        print(f"self-test: fx fy cx cy  CameraInfo {truth.round(1).tolist()}  start {p0[:4].round(1).tolist()}  fit {params[:4].round(1).tolist()}")
        names = ["fx", "fy"] + (["cx", "cy"] if args.fit_principal else [])
        index = [0, 1] + ([2, 3] if args.fit_principal else [])
        recovered = list(np.abs(params[index] - truth[index]) < np.abs(p0[index] - truth[index]) / 2)
        if args.fit_mount:
            left = np.degrees(Rotation.from_matrix((np.linalg.inv(true_mount) @ fitted_mount)[:3, :3]).magnitude())
            print(f"self-test: mount started 2.00 degrees off, ended {left:.2f} degrees off")
            names.append("mount")
            recovered.append(left < 1.0)
        failed = [n for n, ok in zip(names, recovered, strict=True) if not ok]
        print("self-test: " + ("PASSED, every value came back at least halfway" if not failed else f"FAILED on {failed}: these frames don't pin the camera down; add frames with near poles, doorways and car outlines"))
        return
    params, fitted_mount = unpack(x if accepted else start)
    result = {
        "width": width,
        "height": height,
        "K": [params[0], 0.0, params[2], 0.0, params[1], params[3], 0.0, 0.0, 1.0],
        "D": params[4:12].tolist(),
        "distortion_model": "rational_polynomial",
        "mount_correction": (np.linalg.inv(mount) @ fitted_mount).tolist(),
        "accepted": accepted,
        "errors": errors,
        "fit_on": fit_on,
        "held_out": held,
        "model": args.model,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    print(json.dumps(errors, indent=1))
    print(("ACCEPTED: " if accepted else "REJECTED (held-out frames got worse), kept the CameraInfo: ") + str(args.out))
    if args.fit_mount and accepted:
        print(f"mount corrected: write {args.mount.stem}_corrected.npy and use it everywhere after this")
        np.save(args.mount.with_name(args.mount.stem + "_corrected.npy"), fitted_mount)

    start_params, start_mount = unpack(start)
    for k in held or fit_on[:2]:
        frame = frames[k]
        panels = []
        for p, m in ((start_params, start_mount), (params, fitted_mount)):
            select_visible(frame, p, m, width, height, most=40000)
            local = camera_points(frame, m)[frame.selected]
            pixel = project(local, *p[:4], p[4:12]).astype(int)
            canvas = cv2.cvtColor(frame.image, cv2.COLOR_RGB2BGR).copy()
            # near red, far blue
            closeness = 1.0 - np.clip((local[:, 2] - 1.0) / 14.0, 0, 1)
            colors = cv2.applyColorMap((closeness * 255).astype(np.uint8)[:, None], cv2.COLORMAP_JET)[:, 0]
            for (u, v), c in zip(pixel, colors, strict=True):
                cv2.circle(canvas, (int(u), int(v)), 2, tuple(int(a) for a in c), -1)
            panels.append(canvas)
        cv2.imwrite(str(args.out.with_name(f"overlay_{k}.jpg")), np.concatenate(panels, axis=1))


if __name__ == "__main__":
    main()
