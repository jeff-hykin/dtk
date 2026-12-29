"""Road vs sidewalk from the curb, not from color: stage A's labels (ground.npz, darker than the median = road) leave
asphalt blotches on shadowed sidewalk and concrete blotches on lit road. Here a 0.1 m height raster is made from the
ground points (ground.npz is smoothed at 0.25 m and loses the curb), and from every 0.5 m of the walk a ray goes out
each side (15 m, until a gap: a wall, a parked car hiding the ground) and finds the curb: its first step, a drop of
--step to 0.35 m within 0.6 m. The curb distance is smoothed along the walk (running median of 9 rays, rays off it
by 0.4 m dropped), so the line follows the real curb; each ray votes sidewalk from the walk to the curb and road
beyond it (to the next rise). Within 15 m of a curb line its side decides (sidewalk side / street side, the
street's far sidewalk kept where rays found it); elsewhere the nearest voted cell's label. Each curb's paint (yellow,
red, white, blue, or plain) comes from the camera's colors on its face against the sidewalk just inside it.
Writes <out>/ground/labels.npz (labels like ground.npz's: 1 road, 2 sidewalk, 3 grass), labels.png (top-down, curbs
drawn) and curbs.json (the curb lines, for ground_model.py's curb models).

usage: python ground_labels.py <sim_build> <out>
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

parser = argparse.ArgumentParser()
parser.add_argument("sim_build", type=Path)
parser.add_argument("out", type=Path)
parser.add_argument("--step", type=float, default=0.08, help="height change (m) within 0.6 m that is a curb")
parser.add_argument("--reach", type=float, default=15.0, help="ray length (m) each side of the walk")
parser.add_argument("--no-paint", action="store_true", help="skip the curb paint colors")
args = parser.parse_args()

g = np.load(args.sim_build / "ground.npz")
height, old, cell, origin = g["height"], g["labels"], float(g["cell"]), g["origin_xy"].astype(np.float64)
valid = ~np.isnan(height)
points = np.load(args.sim_build / "map_points.npz")["xyz"]
ground = points[np.unpackbits(g["is_ground"])[: len(points)].astype(bool)]

# ---- 0.1 m height raster: mean ground z per pixel, small holes filled from neighbours
r = 0.1
nx, ny = int(height.shape[0] * cell / r), int(height.shape[1] * cell / r)
i = np.clip(((ground[:, 0] - origin[0]) / r).astype(int), 0, nx - 1)
j = np.clip(((ground[:, 1] - origin[1]) / r).astype(int), 0, ny - 1)
flat = i * ny + j
z = np.bincount(flat, ground[:, 2], nx * ny) / np.maximum(np.bincount(flat, minlength=nx * ny), 1)
z[np.bincount(flat, minlength=nx * ny) == 0] = np.nan
z = z.reshape(nx, ny)
seen = ~np.isnan(z)
dist, (fi, fj) = ndimage.distance_transform_edt(~seen, return_indices=True)
z = np.where(dist <= 3, z[fi, fj], np.nan)  # bridge gaps up to 0.3 m
z = np.where(np.isnan(z), z, ndimage.median_filter(np.nan_to_num(z), 3))
print(f"height raster {nx}x{ny} at {r} m from {len(ground):,} ground points")

# ---- rays across the walk
path = np.load(args.sim_build / "traj.npz")["T_map_cam"][:, :3, 3]
walked = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1))]
samples = np.searchsorted(walked, np.arange(0, walked[-1], 0.5))
votes = np.zeros((2,) + height.shape, np.int32)  # [road, sidewalk]
s = np.arange(0, args.reach + r / 2, r)  # outward from the walk
base = 3  # 0.3 m each side: the 0.6 m baseline of a step
wide = 6  # 0.6 m each side: a rolled curb's 1.2 m
def curb_up(seg, st):
    """A rise that is a curb seen from the street: 8 to 35 cm up, level for the 1 m before it and on top after it (a
    walk in the street meets it). Ground climbing steeper and steeper (vf06: a wide sidewalk sloping up to its
    curb) is not one, and does not make the walk's own ground road."""
    before, after = seg[max(0, st - 2 * base - 10) : max(1, st - base)], seg[st + base : st + base + 10]
    before, after = before[~np.isnan(before)], after[~np.isnan(after)]
    if len(before) < 5 or len(after) < 5:
        return False
    rise = np.median(after) - np.median(before)
    level = lambda z: np.ptp(z) < 0.05
    return args.step <= rise <= 0.35 and level(before) and level(after)


rays = []  # per sample: (k, normal)
found = {+1: [], -1: []}  # per side: curb distance (m) or nan, top z, bottom z
profiles = {+1: [], -1: []}
for k in samples:
    a, b = max(0, k - 15), min(len(path) - 1, k + 15)
    tangent = path[b, :2] - path[a, :2]
    if np.linalg.norm(tangent) < 0.5:
        tangent = np.array([1.0, 0.0])
    tangent /= np.linalg.norm(tangent)
    normal = np.array([-tangent[1], tangent[0]])
    rays.append((k, normal))
    for side in (+1, -1):
        xy = path[k, :2] + side * s[:, None] * normal
        pi = ((xy[:, 0] - origin[0]) / r).astype(int)
        pj = ((xy[:, 1] - origin[1]) / r).astype(int)
        inside = (pi >= 0) & (pi < nx) & (pj >= 0) & (pj < ny)
        zp = np.full(len(s), np.nan)
        zp[inside] = z[pi[inside], pj[inside]]
        # the ray stops at its first gap (a wall, a parked car hiding the ground)
        end = int(np.argmax(np.isnan(zp))) if np.isnan(zp).any() else len(s)
        profiles[side].append((zp, end))
        t = top = bot = np.nan
        if end > 2 * base + 2:
            seg = zp[:end]
            dz = np.zeros(end)
            dz[base:-base] = seg[2 * base :] - seg[: -2 * base]
            # the curb: the first step outward, a drop of --step to 0.35 m (a rise first = the walk is in the street)
            peak = (np.abs(dz) > args.step) & (np.abs(dz) == ndimage.maximum_filter1d(np.abs(dz), 2 * base + 1))
            steps = np.nonzero(peak)[0]
            if not len(steps) and end > 2 * wide + 2:
                # a rolled curb into a gutter (vf09: 12 cm down over 1.2 m, the road crowned up past it): a drop of
                # --step over 1.2 m into the profile's low line, the ground rising again past it
                dzw = np.zeros(end)
                dzw[wide:-wide] = seg[2 * wide :] - seg[: -2 * wide]
                low = np.nonzero((dzw < -args.step) & (dzw == ndimage.minimum_filter1d(dzw, 2 * wide + 1)))[0]
                for st in low:
                    after = seg[st + wide : st + 3 * wide]
                    if len(after) >= wide and np.nanmin(after) >= seg[min(st + wide, end - 1)] - 0.02:
                        steps = np.array([st])
                        dz = dzw
                        break
            if len(steps) and -0.35 < dz[steps[0]] < 0:
                st = steps[0]
                t, top, bot = s[st], np.nanmedian(seg[max(0, st - 4) : max(1, st - 1)]), np.nanmedian(seg[st + 2 : st + 5])
            # no curb on this side: flat to the ray's end is the walk's own sidewalk (a building's side, a plaza);
            # a rise first means the walk is in the street (a crossing): road up to the rise
            xy = path[k, :2] + side * s[:end, None] * normal
            ci = np.clip(((xy[:, 0] - origin[0]) / cell).astype(int), 0, height.shape[0] - 1)
            cj = np.clip(((xy[:, 1] - origin[1]) / cell).astype(int), 0, height.shape[1] - 1)
            good = valid[ci, cj] & (s[:end] > 0.3)
            if not len(steps):
                # a sidewalk's width (5 m): past it a ray with no step is as likely out over a street whose curb it
                # did not see (vf09, vf07: the far street voted sidewalk)
                np.add.at(votes[1], (ci[good & (s[:end] < 5.0)], cj[good & (s[:end] < 5.0)]), 1)
            elif dz[steps[0]] > 0 and curb_up(seg, steps[0]):
                before = good & (s[:end] < s[steps[0]] - 0.15)
                np.add.at(votes[0], (ci[before], cj[before]), 1)
        found[side].append((t, top, bot))

# the curb line per side: a running median of the curb distance over 9 rays (4.5 m), a ray off it by more than
# 0.4 m dropped (a driveway, a parked car's shadow in the points), 4 of 9 needed
curbs = []
for side in (+1, -1):
    t = np.array([f[0] for f in found[side]])
    med = np.full(len(t), np.nan)
    for i in range(len(t)):
        w = t[max(0, i - 4) : i + 5]
        w = w[~np.isnan(w)]
        if len(w) >= 4:
            med[i] = np.median(w)
    ok = ~np.isnan(med) & (np.isnan(t) | (np.abs(t - med) < 0.4))
    # label along each ray: sidewalk from the walk to the curb, road beyond it until the next rise or the ray's end
    for i, (k, normal) in enumerate(rays):
        zp, end = profiles[side][i]
        if not ok[i]:
            continue
        tm = med[i]
        xy = path[k, :2] + side * s[:end, None] * normal
        ci = np.clip(((xy[:, 0] - origin[0]) / cell).astype(int), 0, height.shape[0] - 1)
        cj = np.clip(((xy[:, 1] - origin[1]) / cell).astype(int), 0, height.shape[1] - 1)
        seg = zp[:end]
        far = s[:end] > tm + 0.15
        # the road ends where the ground stands --step over the road at the curb's foot (its first metre): a far
        # sidewalk's curb, or ground climbing away with no step (vf06: against the median of the whole far part, a
        # long climb voted its lower half road, out onto a wide sloped sidewalk)
        foot = np.nanmedian(seg[far & (s[:end] < tm + 1.15)]) if (far & (s[:end] < tm + 1.15)).any() else np.nan
        rise = np.nonzero(far & (seg > foot + args.step))[0] if far.any() and not np.isnan(foot) else []
        road_end = s[rise[0]] if len(rise) else s[end - 1] + r
        road = far & (s[:end] < road_end)
        walkside = s[:end] < tm - 0.15
        good = valid[ci, cj]
        np.add.at(votes[0], (ci[road & good], cj[road & good]), 1)
        np.add.at(votes[1], (ci[walkside & good], cj[walkside & good]), 1)
    # curb segments: consecutive rays on the line, the points within 1.5 m of each other
    run = []
    for i, (k, normal) in enumerate(rays + [(None, None)]):
        point = None
        if k is not None and ok[i]:
            _, top, bot = found[side][i]
            xy = path[k, :2] + side * med[i] * normal
            zp, end = profiles[side][i]
            j = int(round(med[i] / r))
            top = np.nanmedian(zp[max(0, j - 4) : max(1, j - 1)]) if np.isnan(top) else top
            bot = np.nanmedian(zp[j + 2 : min(end, j + 5)]) if np.isnan(bot) and end > j + 2 else bot
            if not (np.isnan(top) or np.isnan(bot)):
                point = [float(xy[0]), float(xy[1]), float(top), float(bot), float(-side * normal[0]), float(-side * normal[1])]
        if point is not None and (not run or np.hypot(point[0] - run[-1][0], point[1] - run[-1][1]) < 1.5):
            run.append(point)
            continue
        if len(run) >= 4:
            curbs.append(run)
        run = [point] if point is not None else []
# the walk passes some curbs twice: drop points within 0.3 m of an earlier run's, and runs left too short
kept, seen_pts = [], []
for run in curbs:
    if seen_pts:
        tree_seen = cKDTree(np.array(seen_pts))
        run = [p for p in run if not tree_seen.query_ball_point(p[:2], 0.3)]
    if len(run) >= 4:
        kept.append(run)
        seen_pts += [p[:2] for p in run]
curbs = kept
print(f"curb lines: {len(curbs)} runs, {sum(len(c) for c in curbs) * 0.5:.0f} m")

voted = votes.sum(0) > 0
labels = np.where(votes[0] > votes[1], 1, 2).astype(np.uint8)
labels[~voted] = 0
print(f"rays voted on {voted.sum():,} of {valid.sum():,} ground cells")
# majority over 1 m
road_share = ndimage.uniform_filter((labels == 1).astype(float), 5)
side_share = ndimage.uniform_filter((labels == 2).astype(float), 5)
smooth = np.where(road_share > side_share, 1, 2).astype(np.uint8)
smooth[(road_share + side_share) == 0] = 0
d, (ni, nj) = ndimage.distance_transform_edt(smooth == 0, return_indices=True)
# cells no ray reached (behind a parked car, past a gap) take the nearest voted cell's label
final = np.where(smooth.any(), smooth[ni, nj], old).astype(np.uint8)
# near a curb line its side decides, so the road/sidewalk edge is the curb itself, not a ragged vote boundary:
# the sidewalk side of the nearest curb point is sidewalk, the street side road, unless the rays found a rise back to
# sidewalk there (the far side of the street, 4 m or more out)
if curbs:
    pts = np.array([p for run in curbs for p in run])
    gi, gj = np.nonzero(valid)
    centers = origin + (np.c_[gi, gj] + 0.5) * cell
    dist, near = cKDTree(pts[:, :2]).query(centers)
    inward = ((centers - pts[near, :2]) * pts[near, 4:6]).sum(1)
    close = dist < 15
    side_votes = ndimage.uniform_filter((labels == 2).astype(float), 9)[gi, gj]
    far_sidewalk = (inward < -4) & (side_votes > 0.3)
    final[gi[close], gj[close]] = np.where((inward[close] > 0) | far_sidewalk[close], 2, 1)
final[old == 3] = 3
final[~valid] = 0
changed = (final != old) & valid & (old > 0)
print(f"labels: road {np.sum(final == 1):,}, sidewalk {np.sum(final == 2):,}, grass {np.sum(final == 3):,}; "
      f"{changed.sum():,} cells changed from stage A's color labels")
(args.out / "ground").mkdir(parents=True, exist_ok=True)
np.savez_compressed(args.out / "ground" / "labels.npz", labels=final, votes=votes, cell=cell, origin_xy=origin,
                    label_names=np.array(["unknown", "road", "sidewalk", "grass"]))
img = np.full(final.shape + (3,), 255, np.uint8)
img[valid] = (200, 200, 200)
img[final == 1], img[final == 2], img[final == 3] = (60, 60, 60), (150, 200, 240), (0, 160, 0)
for run in curbs:
    pts = np.array([[(p[0] - origin[0]) / cell, (p[1] - origin[1]) / cell] for p in run]).astype(np.int32)
    img_t = None
    for (i0, j0), (i1, j1) in zip(pts[:-1], pts[1:]):
        cv2.line(img, (int(j0), int(i0)), (int(j1), int(i1)), (0, 0, 255), 1)
cv2.imwrite(str(args.out / "ground" / "labels.png"), np.flipud(np.transpose(img, (1, 0, 2))))

# ---- curb paint: the camera's colors on each curb's face and top against the sidewalk's just inside it; a curb
# clearly more saturated than its sidewalk, in the yellow or red hues, is painted (SF: yellow loading, red no
# stopping, white passenger, blue disabled); a 9-point (4.5 m) majority keeps the paint in stretches

paint_names = ["plain", "yellow", "red", "white", "blue"]
if not args.no_paint and curbs:
    c = np.load(args.sim_build / "colored_voxels.npz")
    cx, crgb = c["xyz"], c["rgb"]
    ci = np.clip(((cx[:, 0] - origin[0]) / cell).astype(int), 0, height.shape[0] - 1)
    cj = np.clip(((cx[:, 1] - origin[1]) / cell).astype(int), 0, height.shape[1] - 1)
    near = np.abs(cx[:, 2] - np.nan_to_num(height[ci, cj], nan=-99)) < 0.5
    cx, crgb = cx[near], crgb[near]
    tree = cKDTree(cx[:, :2])
    hsv_of = lambda rgb: cv2.cvtColor(np.uint8([[rgb]]), cv2.COLOR_RGB2HSV)[0, 0].astype(float)
    for run in curbs:
        # per point: the most saturated voxel color across the curb (0.25 m street side to 0.15 m in; the paint is
        # thin and voxel colors are averages) against the sidewalk 0.7 m in. One point is a weak vote (the night
        # camera washes the paint out), so paint is decided per run
        votes_p = np.zeros((len(run), 5))
        for n_, (x, y, top, bot, ix, iy) in enumerate(run):
            spots = []
            for off in (-0.25, -0.15, -0.05, 0.05, 0.15):
                idx = tree.query_ball_point((x + off * ix, y + off * iy), 0.1)
                if len(idx) >= 5:
                    spots.append(hsv_of(np.median(crgb[idx], 0)))
            inner = tree.query_ball_point((x + 0.7 * ix, y + 0.7 * iy), 0.3)
            if not spots or len(inner) < 5:
                continue
            h, sat, val = max(spots, key=lambda v: v[1])
            _, sat_in, val_in = hsv_of(np.median(crgb[inner], 0))
            if sat - sat_in > 15:
                cls = 1 if 14 <= h <= 35 else 2 if (h < 8 or h > 165) else 4 if 95 <= h <= 130 else 0
            elif max(v[2] for v in spots) - val_in > 45 and sat < 40:
                cls = 3
            else:
                cls = 0
            votes_p[n_, cls] = 1
        measured = votes_p.sum(1) > 0
        # one paint per curb run (a run is one stretch of curb between gaps: a block face, a corner): painted when
        # 35% of its measured points read that paint (white 40%, blue 60%: the night camera tints all blue), it is
        # 6 m or longer and 8 points or more were measured
        need = np.array([1.0, 0.35, 0.35, 0.4, 0.6])
        paint = np.zeros(len(run), int)
        if measured.sum() >= 8 and len(run) >= 12:
            share = votes_p.sum(0) / measured.sum()
            ok_ = np.nonzero(share[1:] >= need[1:])[0]
            if len(ok_):
                paint[:] = 1 + ok_[np.argmax(share[1:][ok_])]
        for point, cl in zip(run, paint):
            point.append(int(cl))
else:
    for run in curbs:
        for point in run:
            point.append(0)
import json  # noqa: E402

(args.out / "ground" / "curbs.json").write_text(json.dumps({
    "how": "curb lines from ground_labels.py: per point x, y, top z, bottom z, the unit direction toward the sidewalk (ix, iy), paint (index into paint_names)",
    "paint_names": paint_names,
    "curbs": [[[round(v, 3) for v in p[:6]] + [p[6]] for p in run] for run in curbs],
}))
counts = np.bincount([p[6] for run in curbs for p in run], minlength=5)
print("curb paint (m): " + ", ".join(f"{n} {c * 0.5:.0f}" for n, c in zip(paint_names, counts)))
