"""Render a sim scene from every viewframe exactly as the real camera saw it (same pose, same K, same resolution,
same lens distortion), plus the colored voxel map as point splats from the same pose.

    python render_viewframes.py SCENE [SCENE ...] OUTDIR [--sim-build DIR] [--viewframes FILE] [--only vf01 ...]
    python render_viewframes.py none OUTDIR            # voxel panel only (sim panel left empty)
    python render_viewframes.py --self-test OUTDIR     # checks the sim camera lands points on the right pixels

SCENE: a scene USD (.usda/.usd/.usdc; several are referenced into one stage OUTDIR/combined_scene.usda) in the
sim_build map frame (odom, +z up, m); --offset otherwise.

The sim panel is drawn by the sim's own camera: the native sim2 camera (dimos modules/camera/rust), run offline as
its `sim2_camera_stills` binary, one process for all viewframes. It reads the USD with the same reader and draws
it with the same wgpu renderer, look (CameraLook defaults: shadows, textures, the stage's tone curve and lights)
and tone curve as the live camera. It draws a centered pinhole with square pixels only, so a larger pinhole canvas
is rendered and remapped through the real lens (OpenCV rational model). The same process gives depth along the
optical axis and the placed copy (nearest prim with an authored reference) each pixel shows. The voxel panel is
projected straight through the lens. Poses get SIM_BUILD/verify/camera_correction.json (a mount fix from
camera_check.py) unless --pose-correction none.

Writes OUTDIR/<name>/: real.jpg, sim.png (absent for `none`), sim_depth.npy (float16 m along the optical axis,
0 = nothing), sim_ids.png (16-bit copy number) + instances.json, voxels.png, voxel_depth.npy (float16, before
hole filling), view.json; and OUTDIR/render.json. compare.py, camera_check.py and build_slider_page.py read these.
"""

import argparse
import json
import sys
from pathlib import Path
import shutil
import subprocess
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

USD_SUFFIXES = (".usd", ".usda", ".usdc", ".usdz")


def find_sim_build(start: Path) -> Path:
    for folder in [start, *start.resolve().parents]:
        if (folder / "camera.json").exists() and (folder / "traj.npz").exists():
            return folder
    raise SystemExit("no sim_build (camera.json + traj.npz) above OUTDIR: pass --sim-build")


def load_camera(sim_build: Path, override: Path | None):
    info = json.loads((override or sim_build / "camera.json").read_text())
    k = np.array(info["K"], dtype=np.float64).reshape(3, 3)
    d = np.array(info["D"], dtype=np.float64)
    return k, d, int(info["width"]), int(info["height"])


def load_pose_correction(sim_build: Path, override: str | None) -> np.ndarray:
    """A 4x4 right-multiplied onto every T_map_cam (a mount fix found by camera_check.py). Default
    SIM_BUILD/verify/camera_correction.json if it exists, 'none' for identity."""
    path = Path(override) if override and override != "none" else sim_build / "verify" / "camera_correction.json"
    if override == "none" or not path.exists():
        return np.eye(4)
    return np.array(json.loads(path.read_text())["T_cam_corrected"], dtype=np.float64)


def lens_maps(k: np.ndarray, d: np.ndarray, width: int, height: int, margin: int = 2):
    """For each real (distorted) pixel, where it falls on a pinhole canvas with the same focal lengths; and the canvas."""
    u, v = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    pixels = np.stack([u.ravel(), v.ravel()], axis=1)[:, None, :]
    normalized = cv2.undistortPointsIter(
        pixels, k, d, None, None, (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, 1e-9)
    ).reshape(-1, 2)
    fx, fy = k[0, 0], k[1, 1]
    low, high = normalized.min(axis=0), normalized.max(axis=0)
    low = np.maximum(low, [-width / fx, -height / fy])  # a wild distortion fit must not ask for a huge canvas
    high = np.minimum(high, [2 * width / fx, 2 * height / fy])
    canvas_cx, canvas_cy = -low[0] * fx + margin, -low[1] * fy + margin
    canvas_w = int(np.ceil((high[0] - low[0]) * fx)) + 2 * margin
    canvas_h = int(np.ceil((high[1] - low[1]) * fy)) + 2 * margin
    map_x = (normalized[:, 0] * fx + canvas_cx).reshape(height, width).astype(np.float32)
    map_y = (normalized[:, 1] * fy + canvas_cy).reshape(height, width).astype(np.float32)
    return map_x, map_y, canvas_w, canvas_h, canvas_cx, canvas_cy


def lens_view_bounds(k, d, width, height, margin_px: float = 2.0):
    """The normalized-coordinate box (x/z, y/z) the image's border undistorts to, a few pixels wider. Outside it the
    OpenCV rational model is not to be trusted: on this lens it peaks at x/z 1.8 and folds back, so a point 70
    degrees off axis (or behind a wall to the side) lands in the middle of the image."""
    u = np.r_[np.arange(-margin_px, width + margin_px, 4.0), width - 1 + margin_px]
    v = np.r_[np.arange(-margin_px, height + margin_px, 4.0), height - 1 + margin_px]
    border = np.concatenate([np.stack([u, np.full_like(u, v[0])], 1), np.stack([u, np.full_like(u, v[-1])], 1),
                             np.stack([np.full_like(v, u[0]), v], 1), np.stack([np.full_like(v, u[-1]), v], 1)])
    normalized = cv2.undistortPointsIter(border[:, None, :].astype(np.float64), k, d, None, None,
                                         (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, 1e-9)).reshape(-1, 2)
    return normalized.min(axis=0), normalized.max(axis=0)


def project_in_view(local, k, d, width, height, min_z: float = 0.3):
    """Pixels of camera-frame points (OpenCV axes) through the lens, only for points the lens can really see.
    Returns (index into local, pixel). Never call cv2.projectPoints on points outside lens_view_bounds."""
    low, high = lens_view_bounds(k, d, width, height)
    z = local[:, 2]
    safe_z = np.maximum(z, 1e-6)
    x_n, y_n = local[:, 0] / safe_z, local[:, 1] / safe_z
    index = np.where((z > min_z) & (x_n >= low[0]) & (x_n <= high[0]) & (y_n >= low[1]) & (y_n <= high[1]))[0]
    if len(index) == 0:
        return index, np.zeros((0, 2))
    pixel, _ = cv2.projectPoints(np.asarray(local[index], np.float64), np.zeros(3), np.zeros(3), k, d)
    pixel = pixel.reshape(-1, 2)
    inside = (pixel[:, 0] > -0.5) & (pixel[:, 0] < width - 0.5) & (pixel[:, 1] > -0.5) & (pixel[:, 1] < height - 0.5)
    return index[inside], pixel[inside]


def splat_points(xyz, rgb, camera_in_map, k, d, width, height, voxel_size, max_range=80.0, grow=1.3,
                 max_splat=96, occlusion_window=9, fill_passes=4):
    """Colored voxels as squares as wide as the voxel at its depth (world size: fx * voxel / z, times grow for
    overlap), nearest wins; points behind a nearer surface in their neighborhood are dropped (sparse surfaces let far
    points show through), then small holes are filled from their nearest neighbor. Returns (image RGB, filled
    depth, unfilled depth)."""
    to_camera = np.linalg.inv(camera_in_map)
    near = np.abs(xyz[:, :2] - camera_in_map[:2, 3]).max(axis=1) < max_range
    local = xyz[near] @ to_camera[:3, :3].T.astype(np.float32) + to_camera[:3, 3].astype(np.float32)
    colors = rgb[near]
    image = np.zeros((height, width, 3), np.uint8)
    depth = np.zeros((height, width), np.float32)
    seen, pixel = project_in_view(local, k, d, width, height)
    if len(seen) == 0:
        return image, depth, depth.copy()
    z, colors = local[seen, 2].astype(np.float64), colors[seen]
    size = np.clip(np.ceil(k[0, 0] * voxel_size * grow / z), 1, max_splat).astype(np.int32)
    flat_depth = np.full(height * width, np.inf, np.float32)
    flat_winner = np.full(height * width, -1, np.int64)
    for s in np.unique(size):
        chosen = np.where(size == s)[0]
        corner = np.floor(pixel[chosen] - (s - 1) / 2 + 0.5).astype(np.int64)
        for dy in range(s):
            py = corner[:, 1] + dy
            row_ok = (py >= 0) & (py < height)
            for dx in range(s):
                px = corner[:, 0] + dx
                ok = row_ok & (px >= 0) & (px < width)
                cells, points = py[ok] * width + px[ok], chosen[ok]
                # nearest wins: write in far-to-near order where nearer than what is there
                closer = z[points] < flat_depth[cells]
                cells, points = cells[closer], points[closer]
                order = np.argsort(-z[points], kind="stable")
                flat_depth[cells[order]] = z[points[order]]
                flat_winner[cells[order]] = points[order]
    drawn = flat_winner >= 0
    image.reshape(-1, 3)[drawn] = colors[flat_winner[drawn]]
    depth.reshape(-1)[drawn] = flat_depth[drawn]
    # occlusion: a pixel much farther than the nearest surface around it is seen through a gap: drop it
    nearest = cv2.erode(np.where(depth > 0, depth, 1e4).astype(np.float32), np.ones((occlusion_window, occlusion_window), np.uint8))
    hidden = (depth > 0) & (depth > nearest * 1.25 + 0.3)
    depth[hidden] = 0
    image[hidden] = 0
    unfilled = depth.copy()
    offsets = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
    for _ in range(fill_passes):
        empty = depth == 0
        if not empty.any():
            break
        # each hole pixel takes the color and depth of its nearest (smallest depth) drawn neighbor
        padded_depth = np.pad(np.where(depth > 0, depth, np.inf), 1, constant_values=np.inf)
        padded_image = np.pad(image, ((1, 1), (1, 1), (0, 0)))
        best_depth = np.full(depth.shape, np.inf, np.float32)
        best_image = np.zeros_like(image)
        for dy, dx in offsets:
            neighbor_depth = padded_depth[1 + dy: 1 + dy + height, 1 + dx: 1 + dx + width]
            better = neighbor_depth < best_depth
            best_depth[better] = neighbor_depth[better]
            best_image[better] = padded_image[1 + dy: 1 + dy + height, 1 + dx: 1 + dx + width][better]
        take = empty & np.isfinite(best_depth)
        depth[take] = best_depth[take]
        image[take] = best_image[take]
    return image, depth, unfilled


def clean_voxel_mask(sim_build: Path, xyz: np.ndarray, voxel_size: float, min_neighbors: int = 3) -> np.ndarray:
    """Voxels with at least min_neighbors occupied voxels among their 26 neighbors (drops stray points and thin
    multipath spray). Cached as SIM_BUILD/verify/voxels_clean_mask.npz (packed bits)."""
    cache = sim_build / "verify" / "voxels_clean_mask.npz"
    if cache.exists():
        loaded = np.load(cache)
        if int(loaded["n"]) == len(xyz) and int(loaded["min_neighbors"]) == min_neighbors:
            return np.unpackbits(loaded["bits"])[: len(xyz)].astype(bool)
    cells = np.floor(xyz / voxel_size).astype(np.int64)
    cells -= cells.min(axis=0)
    span = cells.max(axis=0) + 3
    keys = ((cells[:, 0] + 1) * span[1] + (cells[:, 1] + 1)) * span[2] + (cells[:, 2] + 1)
    sorted_keys = np.unique(keys)
    count = np.zeros(len(xyz), np.int32)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == dy == dz == 0:
                    continue
                probe = keys + (dx * span[1] + dy) * span[2] + dz
                at = np.clip(np.searchsorted(sorted_keys, probe), 0, len(sorted_keys) - 1)
                count += sorted_keys[at] == probe
    mask = count >= min_neighbors
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, bits=np.packbits(mask), n=len(xyz), min_neighbors=min_neighbors)
    return mask


def native_stills_binary(override: str | None) -> Path:
    """The sim camera crate's sim2_camera_stills: --native-bin, else its nix build (rust/result/bin) next to the
    dimos sim2 camera module this Python imports, built (the module's own build command) when it is missing."""
    if override:
        return Path(override)
    import dimos.packages.sim2.modules.camera as camera_package

    crate = Path(list(camera_package.__path__)[0]) / "rust"
    built = crate / "result" / "bin" / "sim2_camera_stills"
    # nix's result is a symlink made when it was built: a crate source newer than it means a rebuild is due
    stale = built.exists() and any(f.stat().st_mtime > (crate / "result").lstat().st_mtime
                                   for f in [crate / "Cargo.toml", *(crate / "src").rglob("*.rs")])
    if not built.exists() or stale:
        print(f"building the sim camera ({crate}) ...")
        subprocess.run(["nix", "build", "-L", "-f", "../../../../../../native/rust", "dimos-sim2-camera"], cwd=crate, check=True)
    if not built.exists():
        raise SystemExit(f"no {built} after building the sim camera: its crate has no sim2_camera_stills binary")
    return built


def copy_prims(scene: Path) -> dict[str, str]:
    """Every prim that references an asset (a placed copy) and that asset's name."""
    from pxr import Usd

    stage = Usd.Stage.Open(str(scene))
    copies = {}
    for prim in stage.Traverse():
        if prim.HasAuthoredReferences():
            references = prim.GetMetadata("references")
            items = list(references.prependedItems) + list(references.explicitItems) + list(references.appendedItems)
            copies[str(prim.GetPath())] = Path(items[0].assetPath).stem if items else ""
    return copies


class NativeScene:
    """The sim's camera (sim2_camera_stills) on a pinhole canvas; render(camera_in_map) gives the remapped color,
    depth and copy ids on the real grid."""

    def __init__(self, scene: Path, k, d, width, height, offset, binary: Path, margin: int = 2):
        from dimos.packages.sim2.modules.camera.module import SimCameraConfig

        self.offset = np.asarray(offset, dtype=np.float64)
        u, v = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
        normalized = cv2.undistortPointsIter(
            np.stack([u.ravel(), v.ravel()], axis=1)[:, None, :], k, d, None, None,
            (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, 1e-9)).reshape(-1, 2)
        # a centered canvas with square pixels at the real (larger) focal length, wide enough for every real pixel
        focal = max(k[0, 0], k[1, 1])
        half = np.abs(normalized).max(axis=0) * focal + margin
        self.canvas_w, self.canvas_h = 2 * int(np.ceil(half[0])), 2 * int(np.ceil(half[1]))
        fovy = float(np.degrees(2 * np.arctan(self.canvas_h / 2 / focal)))
        # wgpu's pixel centers sit half a pixel in from the edges NDC spans: the optical axis is at W/2 - 0.5 (self-test)
        self.map_x = (normalized[:, 0] * focal + self.canvas_w / 2 - 0.5).reshape(height, width).astype(np.float32)
        self.map_y = (normalized[:, 1] * focal + self.canvas_h / 2 - 0.5).reshape(height, width).astype(np.float32)
        self.copies = list(copy_prims(scene).items())
        look = SimCameraConfig.model_construct()
        camera = type(look).camera(look, self.canvas_w, self.canvas_h, fovy, 10.0)
        self.process = subprocess.Popen([str(binary)], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.send({"camera": camera, "usd": str(Path(scene).resolve()), "bodies": [p for p, _ in self.copies], "probe": True})
        self.fovy = fovy

    def send(self, message: dict) -> None:
        self.process.stdin.write((json.dumps(message) + "\n").encode())
        self.process.stdin.flush()

    def read(self, count: int) -> bytes:
        data = self.process.stdout.read(count)
        if len(data) != count:
            raise SystemExit(f"sim2_camera_stills stopped (exit {self.process.poll()}); its stderr says why")
        return data

    def render(self, camera_in_map: np.ndarray):
        eye = camera_in_map[:3, 3] + self.offset
        self.send({"eye": eye.tolist(), "optical": camera_in_map[:3, :3].T.tolist()})
        n = self.canvas_w * self.canvas_h
        color = np.frombuffer(self.read(n * 3), np.uint8).reshape(self.canvas_h, self.canvas_w, 3)
        depth = np.frombuffer(self.read(n * 4), np.float32).reshape(self.canvas_h, self.canvas_w)
        body = np.frombuffer(self.read(n * 4), np.uint32).reshape(self.canvas_h, self.canvas_w)
        numbers, instances = {}, {}
        ids = np.zeros(body.shape, dtype=np.uint16)
        for b in np.unique(body):
            if b == 0:
                continue
            prim, asset = self.copies[int(b) - 1]
            numbers[prim] = len(numbers) + 1
            instances[numbers[prim]] = {"prim": prim, "asset": asset}
            ids[body == b] = numbers[prim]
        color = cv2.remap(np.ascontiguousarray(color), self.map_x, self.map_y, cv2.INTER_LINEAR, borderValue=(0, 0, 0))
        depth = cv2.remap(np.ascontiguousarray(depth), self.map_x, self.map_y, cv2.INTER_NEAREST, borderValue=0)
        ids = cv2.remap(ids, self.map_x, self.map_y, cv2.INTER_NEAREST, borderValue=0)
        return color, depth, ids, instances

    def close(self) -> None:
        self.process.stdin.close()
        self.process.wait()


def combined_stage(paths: list[Path], folder: Path) -> Path:
    """One stage that references each of several USD files under its own prim, for rendering them together."""
    lines = ["#usda 1.0", "(", '    defaultPrim = "scene"', "    metersPerUnit = 1", '    upAxis = "Z"', ")", 'def Xform "scene"', "{"]
    for n, path in enumerate(paths):
        lines += [f'    def Xform "part{n}_{"".join(c if c.isalnum() else "_" for c in path.stem)}" (',
                  f"        prepend references = @{path.resolve()}@", "    )", "    {", "    }"]
    lines.append("}")
    folder.mkdir(parents=True, exist_ok=True)
    stage = folder / "combined_scene.usda"
    stage.write_text("\n".join(lines) + "\n")
    return stage


def self_test(out: Path, k, d, width, height, binary: Path) -> None:
    """Small spheres at known points: their rendered centers must land where cv2.projectPoints puts them."""
    rng = np.random.default_rng(0)
    camera_in_map = np.eye(4)
    camera_in_map[:3, :3] = Rotation.from_euler("xyz", [-100, 3, 40], degrees=True).as_matrix()
    camera_in_map[:3, 3] = [2.0, -1.0, 1.3]
    local = []
    for u, v in [(40, 40), (width - 40, 40), (40, height - 40), (width - 40, height - 40), (width / 2, height / 2)]:
        local.append(cv2.undistortPoints(np.array([[[u, v]]], np.float64), k, d).ravel().tolist() + [1.0])
    for _ in range(20):
        local.append([rng.uniform(-0.9, 0.9), rng.uniform(-0.55, 0.55), 1.0])
    local = np.array(local) * rng.uniform(4, 12, size=(len(local), 1))
    world = local @ camera_in_map[:3, :3].T + camera_in_map[:3, 3]
    usda = ['#usda 1.0', '(', '    upAxis = "Z"', '    metersPerUnit = 1', ')', 'def Xform "spheres"', '{']
    for n, p in enumerate(world):
        usda += [f'    def Sphere "s{n}"', '    {', '        double radius = 0.04',
                 f'        double3 xformOp:translate = ({p[0]}, {p[1]}, {p[2]})',
                 '        uniform token[] xformOpOrder = ["xformOp:translate"]', '    }']
    usda.append('}')
    path = out / "self_test_scene.usda"
    out.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(usda) + "\n")
    scene = NativeScene(path, k, d, width, height, [0, 0, 0], binary)
    color, depth, _, _ = scene.render(camera_in_map)
    scene.close()
    path.unlink()
    expected, _ = cv2.projectPoints(local, np.zeros(3), np.zeros(3), k, d)
    expected = expected.reshape(-1, 2)
    count, labels, stats, centers = cv2.connectedComponentsWithStats((depth > 0).astype(np.uint8))
    errors = []
    for e, p in zip(expected, local):
        if count < 2:
            break
        nearest = 1 + np.argmin(np.linalg.norm(centers[1:] - e, axis=1))
        if stats[nearest, cv2.CC_STAT_AREA] > 4 and stats[nearest, cv2.CC_STAT_LEFT] > 0 and \
                stats[nearest, cv2.CC_STAT_TOP] > 0 and stats[nearest, cv2.CC_STAT_LEFT] + stats[nearest, cv2.CC_STAT_WIDTH] < width and \
                stats[nearest, cv2.CC_STAT_TOP] + stats[nearest, cv2.CC_STAT_HEIGHT] < height:
            errors.append(centers[nearest] - e)
    signed = np.array(errors)
    errors = np.linalg.norm(signed, axis=1)
    print(f"self-test: {len(errors)} of {len(expected)} spheres found, pixel error median {np.median(errors):.2f} "
          f"max {errors.max():.2f} px, mean offset ({signed[:, 0].mean():+.2f}, {signed[:, 1].mean():+.2f}) px (want < 1 px)")
    cv2.imwrite(str(out / "self_test.png"), cv2.cvtColor(color, cv2.COLOR_RGB2BGR))
    if np.median(errors) > 1.0:
        raise SystemExit("self-test FAILED: the sim camera does not match the lens model")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", help="SCENE [SCENE ...] OUTDIR; SCENE = .usda/.usd/.xml/.glb/.obj or 'none'")
    parser.add_argument("--sim-build", type=Path, help="default: the folder above OUTDIR holding camera.json")
    parser.add_argument("--viewframes", type=Path, help="default: SIM_BUILD/verify/viewframes.json")
    parser.add_argument("--camera-json", type=Path, help="a corrected camera model (default SIM_BUILD/camera.json)")
    parser.add_argument("--pose-correction", help="camera_correction.json (default SIM_BUILD/verify/ one if present; 'none' = off)")
    parser.add_argument("--offset", type=float, nargs=3, default=[0.0, 0.0, 0.0], help="map -> scene shift")
    parser.add_argument("--native-bin", help="sim2_camera_stills (default: the dimos camera crate's rust/result/bin)")
    parser.add_argument("--only", nargs="*", help="viewframe names to render (default all)")
    parser.add_argument("--no-voxels", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--backend", choices=["native", "blender"], default="native",
                        help="blender: Eevee via blender_backend.py (sim.png only: no depth or copy ids)")
    parser.add_argument("--look", choices=["day", "night", "stage"], default="day",
                        help="blender backend lighting (stage: only the stage's own lights, its dome as the world)")
    parser.add_argument("--lod-cache", type=Path, help="blender backend: an asset cache whose models fill the "
                        "scene library's gaps (a lod variant's model built after the scene), via symlinks in OUTDIR")
    parser.add_argument("--lod", choices=["low", "medium", "high"], help="render the scene at this fidelity level: "
                        "scene_lod_<level>.usda beside it with that level's looks (recording2sim_model/scene_looks.py: "
                        "low = flat colors everywhere, medium/high = textured everywhere), no rebuild")
    args = parser.parse_args()
    args.out = Path(args.paths[-1]) if (len(args.paths) > 1 or not args.self_test) else None
    scenes = args.paths[:-1] if len(args.paths) > 1 else []
    args.scene = scenes[0] if len(scenes) == 1 else ("none" if not scenes else "+".join(scenes))
    if args.self_test:
        out = Path(args.paths[-1])
        sim_build = args.sim_build or find_sim_build(out)
        k, d, width, height = load_camera(sim_build, args.camera_json)
        self_test(out, k, d, width, height, native_stills_binary(args.native_bin))
        return

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    sim_build = args.sim_build or find_sim_build(out)
    k, d, width, height = load_camera(sim_build, args.camera_json)
    correction = load_pose_correction(sim_build, args.pose_correction)
    if not np.allclose(correction, np.eye(4)):
        print("pose correction:", np.degrees(Rotation.from_matrix(correction[:3, :3]).as_rotvec()).round(3), "deg (rotvec, camera axes)")
    views = json.loads((args.viewframes or sim_build / "verify" / "viewframes.json").read_text())["viewframes"]
    if args.only:
        views = [v for v in views if v["name"] in args.only]

    started = time.time()
    scene = None
    if scenes and scenes != ["none"]:
        if len(scenes) == 1:
            scene_path = Path(scenes[0])
        elif all(Path(p).suffix.lower() in USD_SUFFIXES for p in scenes):
            scene_path = combined_stage([Path(p) for p in scenes], out)
        else:
            raise SystemExit("several scenes must all be USD files (they are referenced into one stage)")
        if scene_path.suffix.lower() not in USD_SUFFIXES:
            raise SystemExit(f"{scene_path}: the sim camera reads USD only")
        if args.lod:
            sys.path.insert(0, str(Path(__file__).parent.parent / "model"))
            from scene_looks import apply as apply_looks

            leveled = scene_path.with_name(f"scene_lod_{args.lod}.usda")
            leveled.write_text(scene_path.read_text())
            index = sim_build / "model" / "objects" / "index.json"
            builds = {e["id"]: e["build"] for e in json.loads(index.read_text())} if index.exists() else {}
            print(f"lod {args.lod}: {apply_looks(leveled, args.lod, builds)}")
            scene_path = leveled
        if args.backend == "blender":
            from blender_backend import BlenderScene, lod_overlay

            if args.lod_cache:
                scene_path = lod_overlay(scene_path, args.lod_cache, out)
            scene = BlenderScene(scene_path, k, d, width, height, args.offset,
                                 [np.array(v["T_map_cam"], dtype=np.float64) @ correction for v in views], look=args.look)
        else:
            scene = NativeScene(scene_path, k, d, width, height, args.offset, native_stills_binary(args.native_bin))
        print(f"sim camera started: {len(scene.copies)} copies, canvas {scene.canvas_w}x{scene.canvas_h} "
              f"fovy {scene.fovy:.1f} deg, {time.time() - started:.1f} s")
    voxels = None
    if not args.no_voxels:
        loaded = np.load(sim_build / "colored_voxels.npz")
        keep = clean_voxel_mask(sim_build, loaded["xyz"], float(loaded["voxel_size"]))
        voxels = (loaded["xyz"][keep], loaded["rgb"][keep], float(loaded["voxel_size"]))
        print(f"voxels: {keep.sum()} of {len(keep)} kept after dropping strays")

    for view in views:
        camera_in_map = np.array(view["T_map_cam"], dtype=np.float64) @ correction
        folder = out / view["name"]
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copy(sim_build / view["file"], folder / "real.jpg")
        if scene is not None:
            drawn = time.time()
            color, depth, ids, instances = scene.render(camera_in_map)
            print(f"{view['name']}: sim panel {time.time() - drawn:.2f} s")
            cv2.imwrite(str(folder / "sim.png"), cv2.cvtColor(color, cv2.COLOR_RGB2BGR))
            if depth is not None:
                np.save(folder / "sim_depth.npy", depth.astype(np.float16))
                cv2.imwrite(str(folder / "sim_ids.png"), ids)
                (folder / "instances.json").write_text(json.dumps(instances, indent=1))
        else:
            for stale in ("sim.png", "sim_depth.npy", "sim_ids.png", "instances.json"):
                (folder / stale).unlink(missing_ok=True)
        if voxels is not None:
            image, _, vdepth = splat_points(voxels[0], voxels[1], camera_in_map, k, d, width, height, voxels[2])
            cv2.imwrite(str(folder / "voxels.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            np.save(folder / "voxel_depth.npy", vdepth.astype(np.float16))  # unfilled: true outlines
        (folder / "view.json").write_text(json.dumps({
            "name": view["name"], "file": view["file"], "ts": view["ts"], "camera_in_map": camera_in_map.tolist(),
            "offset": list(args.offset), "width": width, "height": height, "K": k.ravel().tolist(), "D": d.tolist(),
        }, indent=1))
        print(f"{view['name']}: done ({time.time() - started:.1f} s)")
    if scene is not None:
        scene.close()
    (out / "render.json").write_text(json.dumps({
        "scene": [str(Path(p).resolve()) for p in scenes if p != "none"] or None,
        "renderer": ("Blender Eevee (blender_backend.py), pinhole canvas remapped through the lens" if args.backend == "blender" else ("the sim's native camera (sim2_camera_stills: its USD reader, wgpu renderer and CameraLook "
                     "defaults), pinhole canvas remapped through the lens") ) if scene else None,
        "voxels": None if args.no_voxels else str((sim_build / "colored_voxels.npz").resolve()),
        "offset": list(args.offset), "pose_correction": correction.tolist(),
        "viewframes": [v["name"] for v in views], "rendered_at": time.strftime("%Y-%m-%d %H:%M"),
    }, indent=1))


if __name__ == "__main__":
    main()
