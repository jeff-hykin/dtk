"""Find the building facade planes along the walk from the map: cells of a top-down grid whose points stand tall
(many height bins filled above head height) are wall candidates; sequential RANSAC fits lines to them, each line
is split into contiguous runs, and each run becomes a vertical plane (refit on its 3D points) with its extent,
bottom (ground) and top, its outward normal (toward the cameras straight in front of it), its median camera color,
and the keyframes that see it best. A plane standing close in front of a longer facade and facing it (the walk-side
surface of a row of street trees) is dropped. A cell with no ground seen in it (a wall's foot the lidar never reached
the floor at) takes the nearest ground seen. Writes facades.json.

With --keep-ids (a rerun into a facades.json that modelling already uses, its decisions keyed by facade id): every
facade already there keeps its id and record, and only planes that match none of them (parallel, on its line,
overlapping it) are added, with new ids after the last."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
from detect_common import ground_height, load_camera, load_ground, load_keyframes, project, voxel_downsample  # noqa: E402


def ransac_line(pts, tol, iters, rng):
    """Best 2D line (point, unit direction) through pts by inlier count."""
    best, best_n = None, -1
    for _ in range(iters):
        i, j = rng.choice(len(pts), 2, replace=False)
        d = pts[j] - pts[i]
        n = np.linalg.norm(d)
        if n < 0.5:
            continue
        d /= n
        dist = np.abs((pts - pts[i]) @ np.array([-d[1], d[0]]))
        k = int((dist < tol).sum())
        if k > best_n:
            best, best_n = (pts[i], d), k
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("build", type=Path, help="sim_build folder")
    ap.add_argument("out", type=Path, help="facades.json to write")
    ap.add_argument("--cell", type=float, default=0.15, help="top-down grid cell (m)")
    ap.add_argument("--min-above", type=float, default=2.2, help="only points this high above the ground count (m)")
    ap.add_argument("--min-bins", type=int, default=8, help="0.25 m height bins a wall cell must fill")
    ap.add_argument("--tol", type=float, default=0.2, help="line inlier distance (m)")
    ap.add_argument("--min-length", type=float, default=3.0, help="shortest facade kept (m)")
    ap.add_argument("--max-facing", type=float, default=8.0, help="a plane this close in front of a longer facade, facing it, is dropped (m)")
    ap.add_argument("--max-gap", type=float, default=1.5, help="a gap longer than this along a line splits it (m)")
    ap.add_argument("--keep-ids", action="store_true", help="keep every facade already in <out> (its id and record) and only add new ones")
    a = ap.parse_args()
    rng = np.random.default_rng(0)

    xyz_all = np.load(a.build / "map_points.npz")["xyz"]
    is_ground_all, height, origin, gcell = load_ground(a.build)
    # no ground seen in a cell (a wall's foot): the nearest ground seen, else every point there failed the height test
    seen = np.isfinite(height)
    if seen.any() and not seen.all():
        _, (ni, nj) = ndimage.distance_transform_edt(~seen, return_indices=True)
        height = height[ni, nj]
    sub = voxel_downsample(xyz_all, 0.1)
    xyz, ground = xyz_all[sub].astype(np.float64), is_ground_all[sub]
    del xyz_all
    gz = ground_height(xyz[:, :2], height, origin, gcell)
    keep = ~ground & np.isfinite(gz) & (xyz[:, 2] - gz > a.min_above)
    tall = xyz[keep]
    print(f"{len(tall)} points above {a.min_above} m", flush=True)

    # wall cells: many distinct height bins in one top-down cell
    lo = tall[:, :2].min(0)
    ij = np.floor((tall[:, :2] - lo) / a.cell).astype(np.int64)
    zb = np.floor(tall[:, 2] / 0.25).astype(np.int64)
    ny = ij[:, 1].max() + 1
    cell_id = ij[:, 0] * ny + ij[:, 1]
    pairs = np.unique(cell_id * 100000 + (zb - zb.min()))
    cells, nbins = np.unique(pairs // 100000, return_counts=True)
    wall_cells = cells[nbins >= a.min_bins]
    cxy = np.stack([wall_cells // ny, wall_cells % ny], 1) * a.cell + lo + a.cell / 2
    print(f"{len(cxy)} wall cells", flush=True)

    # sequential RANSAC: take the strongest line, split it into runs, remove its cells, repeat
    remaining = np.ones(len(cxy), bool)
    segments = []
    while remaining.sum() > a.min_length / a.cell:
        pts = cxy[remaining]
        line = ransac_line(pts, a.tol, 400, rng)
        if line is None:
            break
        p0, d = line
        nrm = np.array([-d[1], d[0]])
        inl = np.abs((pts - p0) @ nrm) < a.tol
        # refit by PCA on the inliers
        q = pts[inl]
        c = q.mean(0)
        _, _, vt = np.linalg.svd(q - c, full_matrices=False)
        d = vt[0]
        nrm = np.array([-d[1], d[0]])
        inl = np.abs((pts - c) @ nrm) < a.tol
        idx = np.flatnonzero(remaining)[inl]
        if inl.sum() < a.min_length / a.cell * 0.5:
            remaining[idx] = False
            continue
        t = (cxy[idx] - c) @ d
        order = np.argsort(t)
        runs = np.split(order, np.flatnonzero(np.diff(t[order]) > a.max_gap) + 1)
        for r in runs:
            if t[r].max() - t[r].min() >= a.min_length and len(r) * a.cell > 0.5 * (t[r].max() - t[r].min()):
                segments.append((c + d * t[r].min(), c + d * t[r].max()))
        remaining[idx] = False
    print(f"{len(segments)} facade segments", flush=True)

    # per segment: 3D refit, extent, normal toward the walk, color, best keyframes
    keyframes = load_keyframes(a.build)
    cam_pos = np.array([k["T_map_cam"][:3, 3] for k in keyframes])
    K, D, w, h = load_camera(a.build)
    cv = np.load(a.build / "colored_voxels.npz")
    cv_xyz, cv_rgb = cv["xyz"], cv["rgb"]
    color_tree = cKDTree(cv_xyz)
    tree2 = cKDTree(xyz[:, :2])
    facades = []
    for si, (s0, s1) in enumerate(segments):
        if si % 10 == 0:
            print(f"segment {si}/{len(segments)}", flush=True)
        mid, length = (s0 + s1) / 2, np.linalg.norm(s1 - s0)
        d = (s1 - s0) / length
        nrm = np.array([-d[1], d[0]])
        near = np.array(tree2.query_ball_point(mid, length / 2 + 0.5))
        rel = xyz[near, :2] - mid
        on = (np.abs(rel @ nrm) < a.tol) & (np.abs(rel @ d) <= length / 2) & ~ground[near]
        p = xyz[near[on]]
        if len(p) < 50:
            continue
        c = p[:, :2].mean(0)
        _, _, vt = np.linalg.svd(p[:, :2] - c, full_matrices=False)
        d = vt[0] * np.sign(vt[0] @ d)
        nrm = np.array([-d[1], d[0]])
        t = (p[:, :2] - c) @ d
        t0, t1 = np.percentile(t, [1, 99])
        g = ground_height((c + d * np.linspace(t0, t1, 9)[:, None]), height, origin, gcell)
        bottom = float(np.nanmedian(g)) if np.isfinite(g).any() else float(np.percentile(p[:, 2], 1))
        top = float(np.percentile(p[:, 2], 99))
        # outward = the side the walk was on: the cameras straight in front of the plane (within its extent, 20 m)
        ct, cs = (cam_pos[:, :2] - c) @ d, (cam_pos[:, :2] - c) @ nrm
        front = (ct > t0) & (ct < t1) & (np.abs(cs) < 20)
        if not front.any():
            front = np.linalg.norm(cam_pos[:, :2] - c, axis=1) < 30
        if front.any() and (cs[front] > 0).sum() < (cs[front] < 0).sum():
            nrm = -nrm
        cs = (cam_pos[:, :2] - c) @ nrm
        behind = float(np.mean(cs[front] < -1.0)) if front.any() else 0.0
        flatness = float(np.std((p[:, :2] - c) @ nrm))
        # ground floor: share of 0.5 m slots along the wall with points 0.5-2.2 m up (arcades, open parking and glass
        # storefronts leave it low, so the plane says nothing about what stands behind it at street level)
        low = (p[:, 2] > bottom + 0.5) & (p[:, 2] < bottom + 2.2)
        ground_fill = len(np.unique(np.floor((t[low] - t0) / 0.5))) / max(1, int(np.ceil((t1 - t0) / 0.5)))
        _, ci = color_tree.query(p[:: max(1, len(p) // 2000)], distance_upper_bound=0.1)
        ci = ci[ci < len(cv_xyz)]
        rgb = np.median(cv_rgb[ci], 0).astype(int).tolist() if len(ci) else None
        # best views: sample the plane, count how much of it each keyframe sees head-on and in range
        uu, vv = np.meshgrid(np.linspace(t0, t1, 12), np.linspace(bottom + 0.3, min(top, bottom + 8), 6))
        grid = np.column_stack([(c + np.outer(uu.ravel(), d)), vv.ravel()])
        scores = []
        for k, (kf, cp) in enumerate(zip(keyframes, cam_pos)):
            off = (cp[:2] - c) @ nrm
            if off < 0.5 or np.linalg.norm(cp[:2] - c) > (t1 - t0) / 2 + 25:
                continue
            T = kf["T_map_cam"]
            pc = (grid - T[:3, 3]) @ T[:3, :3]
            ok = (pc[:, 2] > 1.0) & (pc[:, 2] < 30)
            if ok.sum() == 0:
                continue
            uv = project(pc[ok], K, D)
            seen = ((uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)).sum() / len(grid)
            facing = max(0.0, -(T[:3, 2][:2] @ nrm) / (np.linalg.norm(T[:3, 2][:2]) + 1e-9))
            scores.append((seen * (0.3 + 0.7 * facing), k))
        best = [k for _, k in sorted(scores, reverse=True)[:5]]
        facades.append({
            "id": len(facades),
            "p0": (c + d * t0).round(3).tolist(), "p1": (c + d * t1).round(3).tolist(),
            "length": round(float(t1 - t0), 2), "normal": nrm.round(4).tolist(),
            "yaw": round(float(np.arctan2(d[1], d[0])), 4),
            "bottom_z": round(bottom, 2), "top_z": round(top, 2), "height": round(top - bottom, 2),
            "n_points": int(len(p)), "flatness_std_m": round(flatness, 3), "rgb_median": rgb,
            "cameras_behind_frac": round(behind, 3),
            "ground_floor_fill": round(ground_fill, 2), "ground_floor_open": bool(ground_fill < 0.65),
            "best_keyframes": [{"index": k, "file": keyframes[k]["file"]} for k in best],
        })
    # a plane facing a longer facade from less than --max-facing m away (parallel, normals opposite, overlapping) is
    # the walk-side surface of street trees or a shelter at the curb, not a building: the next building is across the street
    def facing(f, g):
        if g["length"] <= f["length"]:
            return False
        nf, ng = np.array(f["normal"]), np.array(g["normal"])
        if nf @ ng > -np.cos(np.deg2rad(15)):
            return False
        g0, g1 = np.array(g["p0"]), np.array(g["p1"])
        dg = (g1 - g0) / g["length"]
        mid = (np.array(f["p0"]) + np.array(f["p1"])) / 2
        off, along = (mid - g0) @ ng, (mid - g0) @ dg
        return 0 < off < a.max_facing and -1 < along < g["length"] + 1
    dropped = [f for f in facades if any(facing(f, g) for g in facades if g is not f)]
    facades = [f for f in facades if f not in dropped]
    for i, f in enumerate(facades):
        f["id"] = i
    print(f"dropped {len(dropped)} curb-side planes facing a facade", flush=True)
    if a.keep_ids and a.out.exists():
        previous = json.loads(a.out.read_text())["facades"]

        def covered(f, g):
            """The span of f (s0, s1 along it) that g covers: g parallel, on f's line (within the inlier distance and a
            gap), overlapping it; else None."""
            g0, g1, f0, f1 = (np.array(x) for x in (g["p0"], g["p1"], f["p0"], f["p1"]))
            df = (f1 - f0) / np.linalg.norm(f1 - f0)
            dg = (g1 - g0) / np.linalg.norm(g1 - g0)
            if abs(df @ dg) < np.cos(np.deg2rad(15)):
                return None
            nf = np.array([-df[1], df[0]])
            if np.abs(np.array([(g0 - f0) @ nf, (g1 - f0) @ nf])).max() > 2 * a.tol + a.max_gap:
                return None
            s = sorted([(g0 - f0) @ df, (g1 - f0) @ df])
            s0, s1 = max(s[0], 0.0), min(s[1], f["length"])
            return (s0, s1) if s1 > s0 else None

        # longest first, each new plane keeps only the spans no kept facade or earlier new plane covers (a long plane
        # running on past a short facade at its far end added nothing at all before)
        added = []
        for f in sorted(facades, key=lambda f: -f["length"]):
            spans = sorted(c for g in previous + added if (c := covered(f, g)))
            free, at = [], 0.0
            for s0, s1 in spans + [(f["length"], f["length"])]:
                if s0 - at >= a.min_length:
                    free.append((at, s0))
                at = max(at, s1)
            f0, f1 = np.array(f["p0"]), np.array(f["p1"])
            d = (f1 - f0) / np.linalg.norm(f1 - f0)
            for s0, s1 in free:
                part = dict(f, p0=(f0 + d * s0).round(3).tolist(), p1=(f0 + d * s1).round(3).tolist(), length=round(float(s1 - s0), 2))
                if (s0, s1) != (0.0, f["length"]):
                    part["split_from"] = [f["p0"], f["p1"]]
                added.append(part)
        # after the last detected id, skipping ids the model gave walls it added itself (model/facades_extra.json, f100+)
        extra = a.build / "model" / "facades_extra.json"
        taken = {g["id"] for g in previous} | ({g["id"] for g in json.loads(extra.read_text())["facades"]} if extra.exists() else set())
        nxt = max((g["id"] for g in previous), default=-1) + 1
        for f in added:
            while nxt in taken:
                nxt += 1
            f["id"] = nxt
            taken.add(nxt)
        print(f"--keep-ids: {len(previous)} facades kept as they were, {len(added)} new: "
              + ", ".join(f"{f['id']} ({f['length']} m)" for f in added), flush=True)
        facades = previous + added
    a.out.write_text(json.dumps({
        "frame": "odom (m, +z up)",
        "how": "vertical planes from tall map points (> min_above m over the ground); p0/p1 are the ends of the wall "
               "line at ground level, normal points toward the walk (the street side), bottom_z is the ground under it; "
               "cameras_behind_frac > 0.05 means the walk also passed behind it (an arcade, or not a wall): don't trust it as a wall; "
               "ground_floor_open means its street level is mostly open or glass (arcade, parking under the building, storefront)",
        "facades": facades}, indent=1))
    print(f"wrote {a.out}: {len(facades)} facades, {sum(f['length'] for f in facades):.0f} m total", flush=True)


if __name__ == "__main__":
    main()
