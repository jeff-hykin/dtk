"""Coarse geometry check: the real lidar re-projected into each viewframe against the sim's depth there. Heat = lidar
points the sim geometry gets badly wrong: a real surface the sim is missing (sim depth farther, or nothing) or a sim
surface in front of what the lidar saw (an extra blocker).

    python lidar_heat.py SIM_BUILD ROUND [--vf vf20 ...] [--source scans|map] [--window 0.5]

ROUND: a render_viewframes.py out folder, as a path or relative to SIM_BUILD/verify (e.g. round6, mat_test/lod_high).

It is a COARSE check for really bad or missing surfaces (a missing canopy, a gap in a wall, a building where there is
road). Lidar noise, moving people and cars, glass, the 0.1 s scan timing and small pose errors all leave some heat on
a correct scene. Do not tune the scene to make the number small.

Lidar (--source scans, default): the deskewed Point-LIO scans (/pointlio_lidar, livox_frame, deskewed to the scan's
end) whose end lies within --window s of the image, put into the map frame with the loop-corrected odom->mid360_link
/tf edge at that time and the static mid360_link->livox_frame chain. --source map uses SIM_BUILD/map_points.npz
(the corrected global map) instead: everything the camera could see, not just what the lidar saw at that moment.
Points within 1 m of the lidar (the operator, the handle bar) are dropped.

Occlusion: points are projected through the lens (project_in_view, so never outside the lens's valid view), the
nearest per 4 px cell wins, and a point much farther than the nearest surface in the 3x3 cells around it is seen
through a gap and dropped. Each point's depth z (along the optical axis, like sim_depth.npy) is compared with the
sim depth in a 5x5 px window around its pixel (the closest sim value, so a point on a depth edge is not flagged for a
pixel of misalignment). With tolerance tol = max(--tol-m, --tol-frac * z):
    ok      some sim depth in the window within tol
    missing sim depth farther than z + tol, or no sim geometry (sky): a real surface the sim lacks
    extra   sim depth nearer than z - tol: the sim has something in front that is not there

Writes ROUND/<vf>/lidar_heat.jpg (real with points colored by |error| | real with the smoothed heat | sim with
points by class), lidar_heat_real.jpg and lidar_heat_sim.jpg at full size, lidar_heat.json (counts, shares, the
largest bad regions and what the sim shows there), and ROUND/lidar_heat.md + lidar_heat.json (the whole-scene table).
"""

import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from labels import put_label
from render_viewframes import project_in_view

MISSING_BGR = (255, 0, 255)  # magenta
EXTRA_BGR = (255, 200, 0)  # cyan
OK_BGR = (80, 200, 80)


def find_mcap(sim_build: Path) -> Path:
    found = sorted(p for p in sim_build.parent.glob("*.mcap"))
    if len(found) != 1:
        raise SystemExit(f"expected one .mcap next to {sim_build}, found {[p.name for p in found]}: pass --mcap")
    return found[0]


def transform_matrix(t) -> np.ndarray:
    matrix = np.eye(4)
    q = t.rotation
    matrix[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    matrix[:3, 3] = [t.translation.x, t.translation.y, t.translation.z]
    return matrix


class ScanSource:
    """Deskewed scans in the map frame, read by time from the recording's index."""

    def __init__(self, mcap: Path, cloud_topic: str, lidar_frame: str, body_frame: str):
        from mcap.reader import make_reader
        from mcap_ros2.decoder import DecoderFactory

        self.reader = make_reader(open(mcap, "rb"), decoder_factories=[DecoderFactory()])
        self.cloud_topic, self.body_frame = cloud_topic, body_frame
        static = {}
        for _, _, _, message in self.reader.iter_decoded_messages(topics=["/tf_static"]):
            for t in message.transforms:
                static[t.child_frame_id] = (t.header.frame_id, transform_matrix(t.transform))
        self.body_from_lidar = self.chain(static, body_frame, lidar_frame)

    @staticmethod
    def chain(static: dict, parent: str, child: str) -> np.ndarray:
        """T_parent_child through the static tree (both frames under a common ancestor)."""
        def to_root(frame):
            matrix, path = np.eye(4), [frame]
            while frame in static:
                frame, edge = static[frame][0], static[frame][1]
                matrix = edge @ matrix
                path.append(frame)
            return matrix, path

        root_from_parent, parent_path = to_root(parent)
        root_from_child, child_path = to_root(child)
        if parent_path[-1] != child_path[-1]:
            raise SystemExit(f"{parent} and {child} are not in one static tree")
        return np.linalg.inv(root_from_parent) @ root_from_child

    def points(self, ts: float, window: float, scan_length: float = 0.1, min_range: float = 1.0):
        """Map-frame points of every scan whose end (header stamp + scan_length) is within window of ts."""
        start, end = ts - window - scan_length - 0.3, ts + window + 0.3
        poses, clouds = [], []
        for _, channel, _, message in self.reader.iter_decoded_messages(
            topics=["/tf", self.cloud_topic], start_time=int(start * 1e9), end_time=int(end * 1e9)
        ):
            stamp = message.header.stamp.sec + message.header.stamp.nanosec * 1e-9 if channel.topic != "/tf" else None
            if channel.topic == "/tf":
                for t in message.transforms:
                    if t.child_frame_id == self.body_frame:
                        poses.append((t.header.stamp.sec + t.header.stamp.nanosec * 1e-9, transform_matrix(t.transform)))
            elif abs(stamp + scan_length - ts) <= window:
                xyz = np.frombuffer(message.data, np.uint8).reshape(-1, message.point_step)
                offsets = {f.name: f.offset for f in message.fields}
                xyz = np.stack([xyz[:, offsets[a]: offsets[a] + 4].copy().view(np.float32)[:, 0] for a in "xyz"], 1)
                clouds.append((stamp + scan_length, xyz))
        if not poses or not clouds:
            return np.zeros((0, 3)), 0
        poses.sort(key=lambda p: p[0])
        times = np.array([p[0] for p in poses])
        rotations = Rotation.from_matrix(np.stack([p[1][:3, :3] for p in poses]))
        slerp = Slerp(times, rotations) if len(times) > 1 else None
        out = []
        for scan_end, xyz in clouds:
            xyz = xyz[np.isfinite(xyz).all(axis=1)]
            xyz = xyz[np.linalg.norm(xyz, axis=1) > min_range].astype(np.float64)
            t = float(np.clip(scan_end, times[0], times[-1]))
            body = np.eye(4)
            body[:3, :3] = slerp([t]).as_matrix()[0] if slerp else poses[0][1][:3, :3]
            body[:3, 3] = [np.interp(t, times, [p[1][i, 3] for p in poses]) for i in range(3)]
            world = body @ self.body_from_lidar
            out.append(xyz @ world[:3, :3].T + world[:3, 3])
        return np.concatenate(out), len(clouds)


def visible_points(points_map, view, max_range, cell=4, hidden_ratio=1.25, hidden_m=0.3):
    """(pixel, z, map xyz) of the points the camera sees: nearest per cell, not behind a nearer surface in the 3x3 cells."""
    camera = np.array(view["camera_in_map"])
    width, height = view["width"], view["height"]
    near = np.abs(points_map[:, :2] - camera[:2, 3]).max(axis=1) < max_range
    to_camera = np.linalg.inv(camera)
    points_map = points_map[near]
    local = points_map @ to_camera[:3, :3].T + to_camera[:3, 3]
    k, d = np.array(view["K"]).reshape(3, 3), np.array(view["D"])
    seen, pixel = project_in_view(local, k, d, width, height, min_z=0.5)
    z = local[seen, 2]
    keep = z < max_range
    pixel, z, xyz = pixel[keep], z[keep], points_map[seen][keep]
    if len(z) == 0:
        return pixel, z, xyz
    cx, cy = np.floor(pixel[:, 0] + 0.5).astype(int) // cell, np.floor(pixel[:, 1] + 0.5).astype(int) // cell
    grid_w, grid_h = width // cell + 1, height // cell + 1
    nearest = np.full(grid_h * grid_w, np.inf)
    np.minimum.at(nearest, cy * grid_w + cx, z)
    nearest = nearest.reshape(grid_h, grid_w).astype(np.float32)
    around = cv2.erode(np.where(np.isfinite(nearest), nearest, 1e6).astype(np.float32), np.ones((3, 3), np.uint8))
    ok = (z <= nearest[cy, cx] + np.maximum(hidden_m, 0.05 * z)) & (z <= around[cy, cx] * hidden_ratio + hidden_m)
    return pixel[ok], z[ok], xyz[ok]


def pixel_rays(k, d, width, height):
    """(x/z, y/z, 1) of every real (distorted) pixel's ray."""
    u, v = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    normalized = cv2.undistortPointsIter(np.stack([u.ravel(), v.ravel()], 1)[:, None, :], k, d, None, None,
                                         (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, 1e-9)).reshape(height, width, 2)
    return np.concatenate([normalized, np.ones((height, width, 1), np.float32)], axis=2)


def sim_slant(sim_depth, rays, min_cos=0.2):
    """Per pixel |n . ray| for the sim surface's normal n (from the depth image): multiplies an error in z into the
    distance off the surface, so a grazing view of ground or a wall does not turn a few cm of height into meters.
    Never below min_cos (an edge's normal is noise); 1 where there is no surface."""
    points = rays * sim_depth[..., None]
    du = np.zeros_like(points)
    dv = np.zeros_like(points)
    du[:, 1:-1] = points[:, 2:] - points[:, :-2]
    dv[1:-1] = points[2:] - points[:-2]
    normal = np.cross(du, dv)
    length = np.linalg.norm(normal, axis=2)
    filled = sim_depth > 0
    valid = filled & (length > 1e-9)
    for shift in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        valid &= np.roll(filled, shift, axis=(0, 1))
    slant = np.abs((normal * rays).sum(axis=2)) / np.maximum(length, 1e-9)
    return np.where(valid, np.maximum(slant, min_cos), 1.0).astype(np.float32)


def classify(pixel, z, sim_depth, slant, tol_m, tol_frac, window=5):
    """Per point: signed distance off the sim surface (sim depth minus z, times the slant; +inf when the sim has
    nothing), taken at the pixel in the window closest to it, and the class."""
    height, width = sim_depth.shape
    u = np.clip(np.floor(pixel[:, 0] + 0.5).astype(int), 0, width - 1)
    v = np.clip(np.floor(pixel[:, 1] + 0.5).astype(int), 0, height - 1)
    r = window // 2
    padded = np.pad(np.where(sim_depth > 0, sim_depth, np.nan), r, constant_values=np.nan)
    padded_slant = np.pad(slant, r, constant_values=1.0)
    best = np.full(len(z), np.nan)
    for dy in range(window):
        for dx in range(window):
            candidate = (padded[v + dy, u + dx] - z) * padded_slant[v + dy, u + dx]
            better = np.isnan(best) | (np.abs(candidate) < np.abs(best))
            best = np.where(better & ~np.isnan(candidate), candidate, best)
    error = np.where(np.isnan(best), np.inf, best)
    tol = np.maximum(tol_m, tol_frac * z)
    kind = np.zeros(len(z), np.int8)  # 0 ok, 1 missing, 2 extra
    kind[error > tol] = 1
    kind[error < -tol] = 2
    return error, kind, u, v


def dots(image, u, v, colors, radius):
    for x, y, c in zip(u.tolist(), v.tolist(), colors.tolist()):
        cv2.circle(image, (x, y), radius, c, -1, lineType=cv2.LINE_AA)
    return image


def heat_colors(magnitude, clip_m):
    scaled = np.clip(magnitude / clip_m, 0, 1)
    return cv2.applyColorMap((scaled * 255).astype(np.uint8)[:, None], cv2.COLORMAP_TURBO)[:, 0, :]


def smooth_heat(shape, u, v, magnitude, clip_m, sigma=18.0, min_density=0.6):
    """Mean clipped |error| of the points around each pixel (Gaussian weights), and how many points back it."""
    height, width = shape
    total = np.zeros((height, width), np.float32)
    count = np.zeros((height, width), np.float32)
    np.add.at(total, (v, u), np.clip(magnitude, 0, clip_m).astype(np.float32))
    np.add.at(count, (v, u), 1.0)
    total = cv2.GaussianBlur(total, (0, 0), sigma)
    count = cv2.GaussianBlur(count, (0, 0), sigma)
    mean = np.where(count > 1e-4, total / np.maximum(count, 1e-6), 0.0)
    support = np.clip(count * (2 * np.pi * sigma ** 2) / (min_density * 40), 0, 1)
    return mean, support


def bad_regions(shape, u, v, kind, z, ids, instances, cell=16, min_points=40, keep=5):
    """Connected areas where bad points dominate, largest first: class, point count, box, median depth, sim copy."""
    height, width = shape
    grid_w, grid_h = width // cell + 1, height // cell + 1
    regions = []
    for which, name in ((1, "missing"), (2, "extra")):
        chosen = kind == which
        if chosen.sum() < min_points:
            continue
        bad = np.zeros((grid_h, grid_w), np.float32)
        allp = np.zeros((grid_h, grid_w), np.float32)
        np.add.at(bad, (v[chosen] // cell, u[chosen] // cell), 1)
        np.add.at(allp, (v // cell, u // cell), 1)
        mask = ((bad >= 2) & (bad >= 0.5 * allp)).astype(np.uint8)
        labels_count, labels = cv2.connectedComponents(mask, connectivity=8)
        point_label = labels[v // cell, u // cell]
        for label in range(1, labels_count):
            members = chosen & (point_label == label)
            n = int(members.sum())
            if n < min_points:
                continue
            x0, x1 = int(u[members].min()), int(u[members].max())
            y0, y1 = int(v[members].min()), int(v[members].max())
            copies = ids[v[members], u[members]] if ids is not None else np.zeros(n, int)
            values, counts = np.unique(copies, return_counts=True)
            top = values[np.argmax(counts)]
            shows = "nothing (sky)" if top == 0 else instances.get(str(int(top)), {}).get("prim", f"copy {top}")
            col = "left" if (x0 + x1) / 2 < width / 3 else ("right" if (x0 + x1) / 2 > 2 * width / 3 else "center")
            row = "top" if (y0 + y1) / 2 < height / 3 else ("bottom" if (y0 + y1) / 2 > 2 * height / 3 else "middle")
            regions.append({"class": name, "points": n, "where": f"{row} {col}", "box_xyxy": [x0, y0, x1, y1],
                            "real_depth_m": round(float(np.median(z[members])), 1), "sim_shows": shows,
                            "sim_shows_share": round(float(counts.max() / n), 2)})
    regions.sort(key=lambda r: -r["points"])
    return regions[:keep]


def load_walls(sim_build: Path):
    """Wall lines (id, end a, end b in map xy): the layout's laid walls if present, else the facades' front lines."""
    laid = sim_build / "model" / "layout" / "walls.json"
    if laid.exists():
        return [(w["id"], np.array(w["f0"], float), np.array(w["f1"], float)) for w in json.loads(laid.read_text())["walls"]]
    index = json.loads((sim_build / "model" / "facades" / "index.json").read_text())
    return [(e["id"], np.array(e["box"]["front0"], float), np.array(e["box"]["front1"], float)) for e in index]


def ground_height(sim_build: Path):
    """z of the ground under map xy (nearest walked cell outside the grid's coverage)."""
    from scipy.ndimage import distance_transform_edt

    ground = np.load(sim_build / "ground.npz")
    height, cell, origin = ground["height"], float(ground["cell"]), ground["origin_xy"].astype(float)
    _, (ii, jj) = distance_transform_edt(np.isnan(height), return_indices=True)
    filled = height[ii, jj]

    def lookup(xy):
        i = np.clip(((xy[:, 0] - origin[0]) / cell).astype(int), 0, filled.shape[0] - 1)
        j = np.clip(((xy[:, 1] - origin[1]) / cell).astype(int), 0, filled.shape[1] - 1)
        return filled[i, j]
    return lookup


def nearest_wall(xy, walls):
    """Per point, the index of the nearest wall line (its segment)."""
    best, which = np.full(len(xy), np.inf), np.zeros(len(xy), int)
    for n, (_, a, b) in enumerate(walls):
        t = np.clip((xy - a) @ (b - a) / max((b - a) @ (b - a), 1e-9), 0, 1)
        d = np.linalg.norm(xy - (a + t[:, None] * (b - a)), axis=1)
        which = np.where(d < best, n, which)
        best = np.minimum(d, best)
    return which


def corner_candidates(xy, walls, end_m=1.5, between_m=1.0, pair_m=6.0, inner_m=1.5):
    """Which missing points lie at a wall's end (within end_m of it, not along the wall's middle) or between the ends
    of two walls closer than pair_m (within between_m of the line joining them). Returns a mask and, per point, the
    nearest end's wall index and the second wall's index (-1 when it is a lone end)."""
    ends = np.array([e for _, a, b in walls for e in (a, b)])
    owner = np.repeat(np.arange(len(walls)), 2)
    distance = np.linalg.norm(xy[:, None, :] - ends[None], axis=2)
    nearest = distance.argmin(axis=1)
    near_end = distance[np.arange(len(xy)), nearest] < end_m
    inside = np.zeros(len(xy), bool)
    for _, a, b in walls:
        direction = b - a
        length = np.linalg.norm(direction)
        if length < 2 * inner_m:
            continue
        unit = direction / length
        along = (xy - a) @ unit
        across = np.abs((xy - a) @ np.array([-unit[1], unit[0]]))
        inside |= (across < 0.6) & (along > inner_m) & (along < length - inner_m)
    first, second = owner[nearest], np.full(len(xy), -1)
    between = np.zeros(len(xy), bool)
    for m in range(len(ends)):
        for n in range(m + 1, len(ends)):
            if owner[m] == owner[n] or np.linalg.norm(ends[m] - ends[n]) > pair_m:
                continue
            a, b = ends[m], ends[n]
            t = np.clip((xy - a) @ (b - a) / max((b - a) @ (b - a), 1e-9), 0, 1)
            close = np.linalg.norm(xy - (a + t[:, None] * (b - a)), axis=1) < between_m
            between |= close
            first = np.where(close, owner[m], first)
            second = np.where(close, owner[n], second)
    return (near_end | between) & ~inside, first, second


def wall_gaps(missing, walls, ground_at, low=0.3, high=4.0, cell=0.5, min_points=80, min_top=2.0, corners=True):
    """Clusters of missing lidar points at wall height at a wall's end or between two walls: likely corner gaps.
    A cluster must reach min_top m above the ground (a gap in a wall is tall; a hydrant, bench or person is not).
    corners=False: every such cluster anywhere (a whole wall the scene never laid has no wall end near it), each
    named by the nearest laid wall. missing: list of (viewframe, map xyz array)."""
    if not missing:
        return []
    xyz = np.concatenate([m[1] for m in missing])
    source = np.concatenate([np.full(len(m[1]), n) for n, m in enumerate(missing)])
    above = xyz[:, 2] - ground_at(xyz[:, :2])
    wall_height = (above >= low) & (above <= high)
    xyz, source, above = xyz[wall_height], source[wall_height], above[wall_height]
    if len(xyz) == 0:
        return []
    if corners:
        chosen, first, second = corner_candidates(xyz[:, :2], walls)
        xyz, source, above, first, second = xyz[chosen], source[chosen], above[chosen], first[chosen], second[chosen]
    else:
        first, second = nearest_wall(xyz[:, :2], walls), np.full(len(xyz), -1)
    if len(xyz) < min_points:
        return []
    low_xy = xyz[:, :2].min(axis=0)
    ij = ((xyz[:, :2] - low_xy) / cell).astype(int)
    grid = np.zeros(ij.max(axis=0) + 1, np.int32)
    np.add.at(grid, (ij[:, 0], ij[:, 1]), 1)
    count, labels = cv2.connectedComponents((grid >= 3).astype(np.uint8), connectivity=8)
    point_label = labels[ij[:, 0], ij[:, 1]]
    gaps = []
    for label in range(1, count):
        members = point_label == label
        if members.sum() < min_points or np.percentile(above[members], 95) < min_top:
            continue
        pairs, pair_counts = np.unique(np.stack([first[members], second[members]], 1), axis=0, return_counts=True)
        a, b = pairs[pair_counts.argmax()]
        ids = [walls[a][0]] + ([walls[b][0]] if b >= 0 else [])
        names, per_view = np.unique(source[members], return_counts=True)
        box = xyz[members]
        gaps.append({
            "facades": ids, "kind": ("between" if b >= 0 else "wall end") if corners else "anywhere",
            "center_xy": [round(float(c), 2) for c in box[:, :2].mean(axis=0)],
            "extent_xy_m": [round(float(c), 2) for c in np.ptp(box[:, :2], axis=0)],
            "height_above_ground_m": [round(float(np.percentile(above[members], 5)), 2), round(float(np.percentile(above[members], 95)), 2)],
            "points": int(members.sum()),
            "viewframes": {missing[int(n)][0]: int(c) for n, c in sorted(zip(names, per_view), key=lambda x: -x[1])},
        })
    gaps.sort(key=lambda g: -g["points"])
    return gaps


def label(image, text):
    return put_label(image, text, (8, 8), size=18)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sim_build", type=Path)
    parser.add_argument("round", help="render_viewframes.py out folder: a path, or relative to SIM_BUILD/verify")
    parser.add_argument("--vf", nargs="*", help="viewframe name prefixes (vf20 ...); default all")
    parser.add_argument("--source", choices=["scans", "map"], default="scans")
    parser.add_argument("--mcap", type=Path, help="default: the one .mcap next to SIM_BUILD")
    parser.add_argument("--cloud-topic", default="/pointlio_lidar")
    parser.add_argument("--lidar-frame", default="livox_frame")
    parser.add_argument("--body-frame", default="mid360_link", help="child of the corrected odom edge in /tf")
    parser.add_argument("--window", type=float, default=0.5, help="s around the image for scans")
    parser.add_argument("--max-range", type=float, default=40.0)
    parser.add_argument("--tol-m", type=float, default=0.3)
    parser.add_argument("--tol-frac", type=float, default=0.05)
    parser.add_argument("--clip-m", type=float, default=2.0, help="|error| at full heat")
    args = parser.parse_args()

    sim_build = args.sim_build.expanduser().resolve()
    round_dir = Path(args.round).expanduser()
    if not round_dir.is_dir():
        round_dir = sim_build / "verify" / args.round
    folders = sorted(p.parent for p in round_dir.glob("*/view.json") if (p.parent / "sim_depth.npy").exists())
    if args.vf:
        folders = [f for f in folders if any(f.name.startswith(prefix) for prefix in args.vf)]
    if not folders:
        raise SystemExit(f"no viewframes with sim_depth.npy in {round_dir}")

    started = time.time()
    if args.source == "scans":
        source = ScanSource(args.mcap or find_mcap(sim_build), args.cloud_topic, args.lidar_frame, args.body_frame)
    else:
        map_points = np.load(sim_build / "map_points.npz")["xyz"].astype(np.float64)

    rows, rays, missing = [], None, []
    for folder in folders:
        tick = time.time()
        view = json.loads((folder / "view.json").read_text())
        sim_depth = np.load(folder / "sim_depth.npy").astype(np.float32)
        real = cv2.imread(str(folder / "real.jpg"))
        sim = cv2.imread(str(folder / "sim.png"))
        ids_path = folder / "sim_ids.png"
        ids = cv2.imread(str(ids_path), cv2.IMREAD_UNCHANGED) if ids_path.exists() else None
        instances = json.loads((folder / "instances.json").read_text()) if (folder / "instances.json").exists() else {}
        if args.source == "scans":
            points, scans = source.points(view["ts"], args.window)
        else:
            points, scans = map_points, 0
        pixel, z, xyz = visible_points(points, view, args.max_range)
        if rays is None:
            rays = pixel_rays(np.array(view["K"]).reshape(3, 3), np.array(view["D"]), view["width"], view["height"])
        error, kind, u, v = classify(pixel, z, sim_depth, sim_slant(sim_depth, rays), args.tol_m, args.tol_frac)
        missing.append((folder.name, xyz[kind == 1]))
        magnitude = np.where(np.isinf(error), args.clip_m, np.abs(error))
        n = max(len(z), 1)
        summary = {
            "viewframe": folder.name, "source": args.source, "scans": scans, "points": int(len(z)),
            "ok": round(float((kind == 0).sum() / n), 3), "missing": round(float((kind == 1).sum() / n), 3),
            "extra": round(float((kind == 2).sum() / n), 3),
            "missing_sky": round(float(np.isinf(error).sum() / n), 3),
            "median_abs_error_m": round(float(np.median(np.minimum(magnitude, 99))), 3) if len(z) else None,
            "regions": bad_regions(sim_depth.shape, u, v, kind, z, ids, instances),
        }

        order = np.argsort(magnitude)  # hottest drawn last
        real_dots = dots((real * 0.55).astype(np.uint8), u[order], v[order], heat_colors(magnitude[order], args.clip_m), 2)
        mean, support = smooth_heat(sim_depth.shape, u, v, magnitude, args.clip_m)
        heat_rgb = cv2.applyColorMap((np.clip(mean / args.clip_m, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        alpha = (support * np.clip(mean / args.clip_m * 1.6, 0, 1) * 0.75)[..., None]
        real_heat = (real * (1 - alpha) * 0.85 + heat_rgb * alpha).astype(np.uint8)
        class_colors = np.array([OK_BGR, MISSING_BGR, EXTRA_BGR], np.uint8)[kind]
        order = np.argsort(kind != 0)
        sim_dots = dots((sim * 0.6).astype(np.uint8), u[order], v[order], class_colors[order], 2)
        cv2.imwrite(str(folder / "lidar_heat_real.jpg"), real_dots, [cv2.IMWRITE_JPEG_QUALITY, 88])
        cv2.imwrite(str(folder / "lidar_heat_sim.jpg"), sim_dots, [cv2.IMWRITE_JPEG_QUALITY, 88])
        for region in summary["regions"]:
            x0, y0, x1, y1 = region["box_xyxy"]
            color = MISSING_BGR if region["class"] == "missing" else EXTRA_BGR
            cv2.rectangle(real_heat, (x0, y0), (x1, y1), color, 2)
        top_row = np.concatenate([label(cv2.resize(real, None, fx=0.9, fy=0.9), "real"),
                                  label(cv2.resize(sim, None, fx=0.9, fy=0.9), "sim")], axis=1)
        scale = 0.6
        panels = [
            label(cv2.resize(real_dots, None, fx=scale, fy=scale), f"real + lidar, color = |sim - lidar| (0 to {args.clip_m:g} m)"),
            label(cv2.resize(real_heat, None, fx=scale, fy=scale), "heat (boxes: magenta missing, cyan extra)"),
            label(cv2.resize(sim_dots, None, fx=scale, fy=scale), "sim + lidar: green ok, magenta missing, cyan extra"),
        ]
        strip = np.concatenate(panels, axis=1)
        top_row = cv2.resize(top_row, (strip.shape[1], round(top_row.shape[0] * strip.shape[1] / top_row.shape[1])))
        header = put_label(np.zeros((40, strip.shape[1], 3), np.uint8), f"{folder.name}    {summary['points']} lidar points ({args.source}"
                           f"{', ' + str(scans) + ' scans' if scans else ''})    ok {summary['ok']:.0%}    missing {summary['missing']:.0%} "
                           f"(sky {summary['missing_sky']:.0%})    extra {summary['extra']:.0%}    coarse check only: do not tune the scene to it",
                           (10, 9), size=20)
        strip = np.concatenate([top_row, strip])
        cv2.imwrite(str(folder / "lidar_heat.jpg"), np.concatenate([header, strip]), [cv2.IMWRITE_JPEG_QUALITY, 85])
        summary["seconds"] = round(time.time() - tick, 1)
        (folder / "lidar_heat.json").write_text(json.dumps(summary, indent=1))
        rows.append(summary)
        top = summary["regions"][0] if summary["regions"] else None
        print(f"{folder.name:32s} {summary['points']:7d} pts ok {summary['ok']:.0%} missing {summary['missing']:.0%} "
              f"extra {summary['extra']:.0%}  {summary['seconds']}s"
              + (f"  top: {top['class']} {top['points']} pts {top['where']} ({top['real_depth_m']} m, sim shows {top['sim_shows']})" if top else ""),
              flush=True)

    lines = ["# lidar heat (coarse: really bad or missing surfaces only; do not tune the scene to this number)", "",
             f"source {args.source}, window {args.window} s, tol max({args.tol_m} m, {args.tol_frac:.0%} of depth)", "",
             "| viewframe | points | ok | missing (sky) | extra | largest bad region |", "|---|---|---|---|---|---|"]
    for row in rows:
        top = row["regions"][0] if row["regions"] else None
        where = f"{top['class']} {top['points']} pts, {top['where']}, {top['real_depth_m']} m, sim shows {top['sim_shows']}" if top else ""
        lines.append(f"| {row['viewframe']} | {row['points']} | {row['ok']:.0%} | {row['missing']:.0%} ({row['missing_sky']:.0%}) | {row['extra']:.0%} | {where} |")
    total = sum(r["points"] for r in rows) or 1
    lines.append(f"| all | {total} | {sum(r['ok'] * r['points'] for r in rows) / total:.0%} | "
                 f"{sum(r['missing'] * r['points'] for r in rows) / total:.0%} | {sum(r['extra'] * r['points'] for r in rows) / total:.0%} | |")
    gaps = wall_gaps(missing, load_walls(sim_build), ground_height(sim_build))
    lines += ["", "## likely wall gaps", "",
              "Missing lidar points 0.3-4 m above the ground at a facade's end or between two facades' ends, clustered, reaching "
              "2 m up "
              "(lidar_heat_gaps.json). A real alley or driveway shows up here too: check the photos.", ""]
    if gaps:
        lines += ["| # | facades | kind | center xy | extent m | height m | points | viewframes |", "|---|---|---|---|---|---|---|---|"]
        for n, g in enumerate(gaps):
            lines.append(f"| {n} | {', '.join(g['facades'])} | {g['kind']} | {g['center_xy']} | {g['extent_xy_m']} | "
                         f"{g['height_above_ground_m']} | {g['points']} | {', '.join(f'{k} ({c})' for k, c in g['viewframes'].items())} |")
    else:
        lines.append("none")
    # the gaps above only look at wall ends: a wall the scene never laid at all is missed there, so list every tall cluster
    tall = wall_gaps(missing, load_walls(sim_build), ground_height(sim_build), corners=False)
    lines += ["", "## missing tall surfaces, anywhere", "",
              "Every cluster of missing lidar points 0.3-4 m above the ground reaching 2 m up, wherever it is (lidar_heat_missing.json), "
              "largest first, with the nearest laid wall: a wall never laid, a pillar, a doorway, an open bay. Check the photos.", ""]
    if tall:
        lines += ["| # | nearest wall | center xy | extent m | height m | points | viewframes |", "|---|---|---|---|---|---|---|"]
        for n, g in enumerate(tall):
            lines.append(f"| {n} | {g['facades'][0]} | {g['center_xy']} | {g['extent_xy_m']} | {g['height_above_ground_m']} | {g['points']} | "
                         f"{', '.join(f'{k} ({c})' for k, c in list(g['viewframes'].items())[:4])} |")
    else:
        lines.append("none")
    if not args.vf:
        (round_dir / "lidar_heat_missing.json").write_text(json.dumps(tall, indent=1))
        (round_dir / "lidar_heat_gaps.json").write_text(json.dumps(gaps, indent=1))
        (round_dir / "lidar_heat.md").write_text("\n".join(lines) + "\n")
        (round_dir / "lidar_heat.json").write_text(json.dumps(rows, indent=1))
    print("\n".join(lines[4:]))
    print(f"{len(rows)} viewframes in {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
