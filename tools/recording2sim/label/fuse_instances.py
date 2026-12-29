"""Fuse lifted detections (lift.npz) into 3D object instances and denoise them into a hypothesis list.

Fusion, per class family (car/suv/van/pickup fuse; a tree never fuses with a pole):
  1. each detection becomes a set of 0.25 m voxels; two detections link when their voxel sets overlap
     (shared / smaller >= 0.5 and shared / larger >= 0.15, so one mask spanning a whole row of cars can't chain
     the row together); linked groups are found by union-find
  2. in each group only voxels seen from >= 2 frames are kept, and the kept voxels are split into 3D connected
     components: each component is one instance (two parked cars with any gap between them come apart)
  3. a car-family instance longer than a car is a row of touching cars: it is split where its detections' centers
     along its length leave a gap > 1.2 m; a bin-family instance longer than one bin (and not voted a dumpster) is a
     row of bins standing shoulder to shoulder (vf18's green, gray and blue): it is cut into bin-wide slices
Denoise rules (each dropped instance records the first rule it failed, see stats.json):
  R1 seen in >= --min-frames distinct keyframes, from camera positions >= --min-spread m apart
  R2 enough points (>= 25 for vehicles and other large classes, >= 8 for small ones)
  R3 its oriented box fits the class size prior (height and longest side, detect_common.SIZE); when the top label
     doesn't fit but a runner-up in its vote does (or, for vehicles, another vehicle of its family), it takes that label
  R4 not mostly a facade: <= 50% of its points within 0.25 m of a facade plane (classes that live on facades exempt;
     R4/R5 use only facades the walk stayed in front of and whose street level is closed wall, see facades.py)
  R5 not inside/behind a facade: <= 30% of its points more than 0.3 m behind a facade plane (inside its extent;
     1.5 m for things that live on facades, since entrances are recessed), and a vehicle's box may not reach more
     than 0.5 m into a facade (facade_clearance_m in the output: the box corners' distance in front of the nearest facade)
  R6 things that must stand on the ground (vehicles, bins, benches, bollards, ...) have their lowest point <= 0.8 m
     above the ground under them
  R7 overlaps: two vehicles whose boxes overlap (> 25% of the smaller footprint) merge when they are the same
     family, else the weaker one (summed detection weight) is dropped; same for any other same-family pair (> 50%);
     two short same-family vehicle pieces (< 3.5 m each, points < 0.8 m apart, together car-sized) also merge
  R8 confidence (vote share x mean detector score of the winning label) >= --min-conf
Writes objects.json, objects_dropped.json, stats.json, points/<id>.npz (xyz + map_points indices), crops/.
With --keep-ids (a rerun over a detect/ folder that modelling already uses): every object already in objects.json
keeps its id and record (decisions and placements are keyed by them), and only instances that match none of them
(same family, footprints overlapping > 50% of the smaller) are added, with new ids after the last."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
from detect_common import FAMILY, GROUND_CLASSES, ON_FACADE, SIZE, THIN, ground_height, load_ground, load_keyframes  # noqa: E402

VEHICLES = {"vehicle", "big_vehicle"}
LARGE = VEHICLES | {"tree", "dumpster", "storefront", "awning", "fence", "door", "planter", "stairs", "ramp", "barrier", "railing"}
# must touch the ground (trees and lights are often seen only at their tops; bushes sit in planters)
GROUNDED = VEHICLES | {"two_wheeler", "street_box", "dumpster", "bench", "bollard", "fire hydrant", "box", "parking meter",
                       "traffic cone", "barrier", "bike rack"}


class UnionFind:
    def __init__(self, n):
        self.p = np.arange(n)

    def find(self, i):
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, i, j):
        self.p[self.find(i)] = self.find(j)


def oriented_box(xyz, gz):
    """Oriented box of points: center (ground-based z), size (length >= width, height), yaw of the length axis."""
    xy = xyz[:, :2]
    med = np.median(xy, 0)
    r = np.linalg.norm(xy - med, axis=1)
    core = xy[r <= np.percentile(r, 97) + 0.05]
    (cx, cy), (sw, sh), ang = cv2.minAreaRect(core.astype(np.float32))
    yaw = np.deg2rad(ang)
    if sh > sw:
        sw, sh, yaw = sh, sw, yaw + np.pi / 2
    yaw = (yaw + np.pi / 2) % np.pi - np.pi / 2
    bottom = gz if np.isfinite(gz) else float(np.percentile(xyz[:, 2], 1))
    top = float(np.percentile(xyz[:, 2], 99))
    return np.array([cx, cy, (bottom + top) / 2]), np.array([sw, sh, top - bottom]), float(yaw), bottom


def box_polygon(center, size, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    u, v = np.array([c, s]) * size[0] / 2, np.array([-s, c]) * size[1] / 2
    return np.array([center[:2] + u + v, center[:2] - u + v, center[:2] - u - v, center[:2] + u - v], np.float32)


def footprint_overlap(a, b):
    """Overlap area of two boxes' footprints over the smaller footprint."""
    pa, pb = box_polygon(a["center"], a["size"], a["yaw"]), box_polygon(b["center"], b["size"], b["yaw"])
    inter, _ = cv2.intersectConvexConvex(pa, pb)
    return inter / max(1e-6, min(cv2.contourArea(pa), cv2.contourArea(pb)))


def facade_relation(xyz, facades):
    """Per point: signed distance to the nearest facade plane whose extent covers it (+ = street side), NaN if none."""
    best = np.full(len(xyz), np.nan)
    for f in facades:
        p0, p1, n = np.array(f["p0"]), np.array(f["p1"]), np.array(f["normal"])
        d = (p1 - p0) / max(1e-6, np.linalg.norm(p1 - p0))
        t = (xyz[:, :2] - p0) @ d
        s = (xyz[:, :2] - p0) @ n
        inside = (t >= -0.2) & (t <= f["length"] + 0.2) & (xyz[:, 2] >= f["bottom_z"] - 0.5) & (xyz[:, 2] <= f["top_z"] + 0.5) & (np.abs(s) < 8)
        closer = inside & (np.isnan(best) | (np.abs(s) < np.abs(best)))
        best[closer] = s[closer]
    return best


def faces_observed(center, size, yaw, cams, xyz):
    """Which faces of the box a camera saw from outside, with points near that face to back it up."""
    c, s = np.cos(yaw), np.sin(yaw)
    axes = {"+length": np.array([c, s]), "-length": -np.array([c, s]), "+width": np.array([-s, c]), "-width": -np.array([-s, c])}
    half = {"+length": size[0] / 2, "-length": size[0] / 2, "+width": size[1] / 2, "-width": size[1] / 2}
    out = []
    for name, n in axes.items():
        cam_out = ((cams[:, :2] - center[:2]) @ n > half[name] + 0.2).any()
        near = (np.abs((xyz[:, :2] - center[:2]) @ n - half[name]) < 0.3).mean() > 0.05
        if cam_out and near:
            out.append(name)
    if (cams[:, 2] > center[2] + size[2] / 2).any():
        out.append("top")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("build", type=Path, help="sim_build folder")
    ap.add_argument("lift", type=Path, help="lift.npz from lift_detections.py")
    ap.add_argument("facades", type=Path, help="facades.json from facades.py")
    ap.add_argument("out", type=Path, help="output folder (sim_build/detect)")
    ap.add_argument("--voxel", type=float, default=0.25, help="fusion voxel (m)")
    ap.add_argument("--min-frames", type=int, default=3)
    ap.add_argument("--min-spread", type=float, default=0.7, help="camera positions spread (m)")
    ap.add_argument("--min-conf", type=float, default=0.2)
    ap.add_argument("--min-det-conf", type=float, default=0.3, help="detections below this score are ignored")
    ap.add_argument("--keep-ids", action="store_true", help="keep every object already in <out>/objects.json (its id and record) and only add new ones")
    a = ap.parse_args()

    L = dict(np.load(a.lift))  # npz members decompress on every access, so read them once
    vocab = [str(v) for v in L["vocab"]]
    xyz_all = np.load(a.build / "map_points.npz")["xyz"]
    sub = L["sub"]
    xyz = xyz_all[sub].astype(np.float64)
    del xyz_all
    is_ground_all, height, origin, gcell = load_ground(a.build)
    upright = ~is_ground_all[sub]
    del is_ground_all
    tree2 = cKDTree(xyz[:, :2])

    def ground_under(p):
        """Median ground height under points (NaN outside the ground grid)."""
        g = ground_height(p[:, :2], height, origin, gcell)
        return float(np.nanmedian(g)) if np.isfinite(g).any() else float("nan")

    def fit_box(p, gz, fam, label=None):
        """Oriented box of the instance's points; for free-standing things on the ground (vehicles, bins, ...) its top
        is raised through the map points above it that still fill its footprint (glass and roofs often fall outside
        the masks, so masked points stop low), no higher than its label can be (a vehicle: its family's tallest)."""
        center, size, yaw, bottom = oriented_box(p, gz)
        if fam not in GROUNDED:
            return center, size, yaw, bottom
        near = np.array(tree2.query_ball_point(center[:2], np.hypot(*size[:2]) / 2), dtype=np.int64)
        if len(near):
            near = near[upright[near]]
            q = xyz[near]
            rel = q[:, :2] - center[:2]
            c, s_ = np.cos(yaw), np.sin(yaw)
            inside = (np.abs(rel @ [c, s_]) < 0.45 * size[0]) & (np.abs(rel @ [-s_, c]) < 0.45 * size[1])
            top = center[2] + size[2] / 2
            fp = q[inside]
            if len(fp) and np.isfinite(bottom):
                # footprint occupancy per 0.1 m height slice (distinct 0.2 m cells): a body fills its footprint, a pole
                # or trunk beside it fills little; climb from the masked top while slices stay >= 30% of the body's
                zb = np.floor((fp[:, 2] - bottom) / 0.1).astype(int)
                cells = np.floor(fp[:, :2] / 0.2).astype(np.int64)
                ok = zb >= 0
                key = np.unique(np.stack([zb[ok], cells[ok, 0], cells[ok, 1]], 1), axis=0)
                occ = np.bincount(key[:, 0])
                k = int((top - bottom) / 0.1)
                body = occ[:k + 1].max() if len(occ) else 0
                # a bin against a pillar or wall climbed the wall to the family's tallest (1.8 m) and then failed R3
                cap = SIZE[label][0][1] if label in SIZE and fam not in VEHICLES else max((SIZE[n][0][1] for n in SIZE if FAMILY.get(n, n) == fam), default=3.0)
                while k + 1 < len(occ) and occ[k + 1] >= 0.3 * body and (k + 2) * 0.1 <= cap:
                    k += 1
                new_top = max(top, bottom + (k + 1) * 0.1)
                size = size.copy()
                size[2] = new_top - bottom
                center = center.copy()
                center[2] = (bottom + new_top) / 2
        return center, size, yaw, bottom
    keyframes = load_keyframes(a.build)
    # a plane the walk also passed behind (an arcade, or not a wall) can't say what is inside a building
    # (and one whose street level is open: cars park under buildings with columns, behind the upper facade's plane)
    facades = [f for f in json.loads(a.facades.read_text())["facades"]
               if f.get("cameras_behind_frac", 0) < 0.05 and not f.get("ground_floor_open", False)]
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "points").mkdir(exist_ok=True)
    (a.out / "crops").mkdir(exist_ok=True)

    labels = np.array([vocab[i] for i in L["label"]])
    conf, blur, offsets, points = L["conf"], L["blur"], L["offsets"], L["points"]
    blur_w = np.clip(blur / np.median(blur), 0.25, 1.0)
    weight = conf * blur_w
    usable = conf >= a.min_det_conf
    det_count = Counter(labels[usable])
    print(f"{usable.sum()} of {len(conf)} lifted detections over --min-det-conf", flush=True)

    # voxel keys of every detection's points
    vkey_all = np.floor(xyz / a.voxel).astype(np.int64)
    vkey_all -= vkey_all.min(0)
    dims = vkey_all.max(0) + 1
    vflat = (vkey_all[:, 0] * dims[1] + vkey_all[:, 1]) * dims[2] + vkey_all[:, 2]

    candidates = []
    families = defaultdict(list)
    for i in np.flatnonzero(usable):
        families[FAMILY.get(labels[i], labels[i])].append(i)
    for fam, dets in families.items():
        dets = np.array(dets)
        rows, cols = [], []
        for r, i in enumerate(dets):
            v = np.unique(vflat[points[offsets[i]:offsets[i + 1]]])
            rows.append(np.full(len(v), r))
            cols.append(v)
        rows, cols = np.concatenate(rows), np.concatenate(cols)
        uniq, cols = np.unique(cols, return_inverse=True)
        M = csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(dets), len(uniq)))
        size = np.asarray(M.sum(1)).ravel()
        S = (M @ M.T).tocoo()
        uf = UnionFind(len(dets))
        for r, c, inter in zip(S.row, S.col, S.data):
            if r < c and inter / min(size[r], size[c]) >= 0.5 and inter / max(size[r], size[c]) >= 0.15:
                uf.union(r, c)
        groups = defaultdict(list)
        for r in range(len(dets)):
            groups[uf.find(r)].append(r)
        for members in groups.values():
            if len(members) < 2:
                continue
            Mg = M[members]
            frames_g = L["frame"][dets[members]]
            # voxels seen from >= 2 distinct frames
            frame_of_row = csr_matrix((np.ones(len(members)), (np.searchsorted(np.unique(frames_g), frames_g), np.arange(len(members)))))
            per_frame = (frame_of_row @ Mg) > 0
            support = np.asarray(per_frame.sum(0)).ravel()
            vox = np.flatnonzero(support >= 2)
            if len(vox) == 0:
                continue
            # 3D connected components of the kept voxels
            keys = uniq[vox]
            kz = keys % dims[2]
            ky = (keys // dims[2]) % dims[1]
            kx = keys // (dims[1] * dims[2])
            mn = np.array([kx.min(), ky.min(), kz.min()])
            grid = np.zeros((kx.max() - mn[0] + 1, ky.max() - mn[1] + 1, kz.max() - mn[2] + 1), bool)
            grid[kx - mn[0], ky - mn[1], kz - mn[2]] = True
            comp, ncomp = ndi.label(grid, structure=np.ones((3, 3, 3)))
            comp_of_vox = comp[kx - mn[0], ky - mn[1], kz - mn[2]]
            Mv = Mg[:, vox].tocsr()
            for ci in range(1, ncomp + 1):
                in_c = comp_of_vox == ci
                hits = np.asarray(Mv[:, in_c].sum(1)).ravel()
                own = hits / np.maximum(size[members], 1)
                mrows = [members[k] for k in np.flatnonzero(own >= 0.3)]
                if len(mrows) < 2:
                    continue
                cvox = set(keys[in_c].tolist())
                candidates.append({"family": fam, "dets": dets[mrows].tolist(), "voxels": cvox})
    print(f"{len(candidates)} candidate instances", flush=True)

    def make_obj(fam, dets, pidx):
        """An instance's attributes from its detections and points."""
        p = xyz[pidx]
        votes = defaultdict(float)
        for i in dets:
            votes[str(labels[i])] += float(weight[i])
        label = str(max(votes, key=votes.get))
        share = votes[label] / sum(votes.values())
        win = [i for i in dets if labels[i] == label]
        cams = L["cam"][dets].astype(np.float64)
        spread = float(np.max(np.linalg.norm(cams[:, None, :2] - cams[None, :, :2], axis=2))) if len(cams) > 1 else 0.0
        gz = ground_under(p)
        center, size, yaw, _ = fit_box(p, gz, fam, label)
        return {
            "family": fam, "label": label, "share": share, "mean_conf": float(np.mean(conf[win])),
            "confidence": float(share * np.mean(conf[win])), "weight": float(weight[dets].sum()),
            "votes": {k: round(v / sum(votes.values()), 3) for k, v in sorted(votes.items(), key=lambda x: -x[1])},
            "dets": dets, "frames": np.unique(L["frame"][dets]), "spread": spread, "pidx": pidx, "center": center, "size": size,
            "yaw": yaw, "ground_z": gz, "lowest_above_ground": float(np.percentile(p[:, 2], 2) - gz) if np.isfinite(gz) else 0.0,
            "cams": cams,
        }

    def split_row(o):
        """A car-family instance longer than any car is a row of cars touching: split it where the detections'
        centers along its length leave a gap, and give each point to the nearest part."""
        axis = np.array([np.cos(o["yaw"]), np.sin(o["yaw"])])
        det_t = np.array([np.median(xyz[np.intersect1d(points[offsets[i]:offsets[i + 1]], o["pidx"])][:, :2] @ axis)
                          if np.intersect1d(points[offsets[i]:offsets[i + 1]], o["pidx"]).size else np.nan for i in o["dets"]])
        ok = np.isfinite(det_t)
        order = np.argsort(det_t[ok])
        t_sorted, d_sorted = det_t[ok][order], o["dets"][ok][order]
        parts = np.split(np.arange(len(t_sorted)), np.flatnonzero(np.diff(t_sorted) > 1.2) + 1)
        if len(parts) < 2:
            return [o]
        centers = np.array([np.median(t_sorted[q]) for q in parts])
        pt = xyz[o["pidx"]][:, :2] @ axis
        owner = np.argmin(np.abs(pt[:, None] - centers[None]), 1)
        out = []
        for k, q in enumerate(parts):
            if (owner == k).sum() and len(q) >= 2:
                out.append(make_obj(o["family"], d_sorted[q], o["pidx"][owner == k]))
        return out or [o]

    def split_bins(o):
        """A bin-family instance longer than one bin is a row of bins touching (the masks of neighbours overlap, so
        they fuse): cut it into bin-wide slices along its length, each slice taking the detections with >= 30% of
        their points in it. Run before R3, which no row of bins fits."""
        longest = SIZE["trash can"][1][1]
        if o["family"] != "street_box" or o["label"] == "dumpster" or o["size"][0] <= longest:
            return [o]
        axis = np.array([np.cos(o["yaw"]), np.sin(o["yaw"])])
        t = xyz[o["pidx"]][:, :2] @ axis
        t0, t1 = np.percentile(t, [2, 98])
        n = max(2, int(round((t1 - t0) / 0.7)))
        edges = np.linspace(t0, t1, n + 1)
        edges[0], edges[-1] = -np.inf, np.inf
        out = []
        for k in range(n):
            mine = o["pidx"][(t >= edges[k]) & (t < edges[k + 1])]
            dets = [i for i in o["dets"] if np.isin(points[offsets[i]:offsets[i + 1]], mine).mean() >= 0.3]
            if len(mine) and len(dets) >= 2:
                out.append(make_obj(o["family"], np.array(dets), mine))
        return out or [o]

    # instance attributes (rows of touching cars, and of touching bins, split first)
    objs = []
    for cand in candidates:
        dets = np.array(cand["dets"])
        pidx = np.unique(np.concatenate([points[offsets[i]:offsets[i + 1]] for i in dets]))
        pidx = pidx[np.isin(vflat[pidx], np.fromiter(cand["voxels"], np.int64))]
        if len(pidx) == 0:
            continue
        o = make_obj(cand["family"], dets, pidx)
        if o["family"] == "vehicle" and o["size"][0] > SIZE["car"][1][1]:
            objs.extend(split_row(o))
        elif o["family"] == "street_box":
            objs.extend(split_bins(o))
        else:
            objs.append(o)

    def refit(o):
        p = xyz[o["pidx"]]
        o["ground_z"] = ground_under(p)
        o["center"], o["size"], o["yaw"], _ = fit_box(p, o["ground_z"], o["family"], o["label"])

    def clearance(o):
        """Smallest signed distance of the box's footprint corners to a facade covering them (negative = inside)."""
        corners = np.column_stack([box_polygon(o["center"], o["size"], o["yaw"]), np.full(4, o["center"][2])])
        rel = facade_relation(corners, facades)
        return float(np.nanmin(rel)) if np.isfinite(rel).any() else 99.0

    def options(o):
        """Labels an instance may take: its votes first, then (vehicles only) the rest of its family, since a van the
        detector calls "car" in every frame is still a vehicle of a van's size."""
        extra = [k for k in SIZE if FAMILY.get(k) == o["family"] and k not in o["votes"]] if o["family"] in VEHICLES else []
        return list(o["votes"]) + extra

    def fits(o, lab):
        """Does the instance's box fit the size prior of this label (labels without a prior always fit)?"""
        if lab not in SIZE:
            return True
        (h0, h1), (l0, l1) = SIZE[lab]
        return h0 <= o["size"][2] <= h1 and l0 <= o["size"][0] <= l1

    # rules R1-R6, R8 per instance
    dropped = []
    kept = []
    for o in objs:
        lab, fam = o["label"], o["family"]
        p = xyz[o["pidx"]]
        rel = facade_relation(p, facades)
        o["frac_on_facade"] = float(np.mean(np.abs(np.nan_to_num(rel, nan=99)) < 0.25))
        # doors and storefronts often sit in a recess, so they may be up to 1.5 m behind the facade line
        o["facade_clearance"] = clearance(o)
        o["frac_behind_facade"] = float(np.mean(np.nan_to_num(rel, nan=99) < (-1.5 if lab in ON_FACADE else -0.3)))
        reason = None
        if len(o["frames"]) < a.min_frames or o["spread"] < a.min_spread:
            reason = f"R1 seen in {len(o['frames'])} frames over {o['spread']:.1f} m"
        elif len(o["pidx"]) < (25 if fam in LARGE else 8):
            reason = f"R2 only {len(o['pidx'])} points"
        elif not any(fits(o, k) for k in options(o)):
            reason = f"R3 size {o['size'][0]:.1f} x {o['size'][1]:.1f} x {o['size'][2]:.1f} m doesn't fit a {lab}"
        elif lab not in ON_FACADE and lab not in GROUND_CLASSES and o["frac_on_facade"] > 0.5:
            reason = f"R4 {o['frac_on_facade']:.0%} of points on a facade plane"
        elif lab not in GROUND_CLASSES and o["frac_behind_facade"] > 0.3:
            reason = f"R5 {o['frac_behind_facade']:.0%} of points behind a facade"
        elif fam in VEHICLES and o["facade_clearance"] < -0.5:
            reason = f"R5 its box goes {-o['facade_clearance']:.1f} m into a facade"
        elif fam in GROUNDED and o["lowest_above_ground"] > 0.8:
            reason = f"R6 floats {o['lowest_above_ground']:.1f} m above the ground"
        elif o["confidence"] < a.min_conf:
            reason = f"R8 confidence {o['confidence']:.2f}"
        if not reason and not fits(o, lab):
            # the top label doesn't fit its size but a runner-up does (a mailbox called "trash can"): the hint becomes that
            alt = next(k for k in options(o) if fits(o, k))
            voted = [conf[i] for i in o["dets"] if labels[i] == alt]
            o["label"] = alt
            o["confidence"] = o["votes"].get(alt, 0.0) * float(np.mean(voted)) if voted else o["confidence"]
        if reason:
            o["reason"] = reason
            dropped.append(o)
        else:
            kept.append(o)

    def halves(o, f):
        """Two short pieces of one vehicle (front and back seen from different spots): both under 3.5 m, their points
        within 0.8 m of each other, and together no bigger than a car."""
        if max(o["size"][0], f["size"][0]) > 3.5:
            return False
        gap = cKDTree(xyz[f["pidx"]]).query(xyz[o["pidx"]], distance_upper_bound=0.8)[0].min()
        if not np.isfinite(gap):
            return False
        both = xyz[np.concatenate([o["pidx"], f["pidx"]])]
        _, size, _, _ = oriented_box(both, f["ground_z"])
        return size[0] <= SIZE["car"][1][1] and size[1] <= 2.5

    # R7 overlaps: strongest first; a same-family overlap merges, a cross-family vehicle overlap drops the weaker one
    kept.sort(key=lambda o: -o["weight"])
    final = []
    for o in kept:
        merged = False
        for f in final:
            both_vehicles = o["family"] in VEHICLES and f["family"] in VEHICLES
            same = o["family"] == f["family"]
            if not (both_vehicles or same):
                continue
            ov = footprint_overlap(o, f)
            if ov > (0.25 if both_vehicles else 0.5) or (same and both_vehicles and halves(o, f)):
                if same:
                    m = dict(f, dets=np.unique(np.concatenate([f["dets"], o["dets"]])), pidx=np.unique(np.concatenate([f["pidx"], o["pidx"]])),
                             frames=np.unique(np.concatenate([f["frames"], o["frames"]])), cams=np.concatenate([f["cams"], o["cams"]]),
                             weight=f["weight"] + o["weight"])
                    refit(m)
                    if f["label"] in SIZE and m["size"][0] > SIZE[f["label"]][1][1]:
                        o["reason"] = f"R7 overlaps a stronger {f['label']} (merged it would be too long)"
                        dropped.append(o)
                    else:
                        f.update(m)
                else:
                    o["reason"] = f"R7 overlaps a stronger {f['label']} ({ov:.0%} of footprint)"
                    dropped.append(o)
                merged = True
                break
        if not merged:
            final.append(o)

    # outputs
    final.sort(key=lambda o: (o["family"], -o["confidence"]))
    previous, judged = [], []
    if a.keep_ids and (a.out / "objects.json").exists():
        previous = json.loads((a.out / "objects.json").read_text())["objects"]
        # what verify_labels.py already dropped from the crops (R9) stays dropped, not re-added as new
        dropped_path = a.out / "objects_dropped.json"
        judged = [d for d in (json.loads(dropped_path.read_text()) if dropped_path.exists() else []) if d["reason"].startswith("R9") and d["label"] not in THIN]

        def same(o, p):
            pb = p.get("box", p)
            # verify_labels.py may have moved it to another family (a "column" that is a street light): either counts
            fams = {p.get("family", FAMILY.get(p["label"], p["label"])), FAMILY.get(p.get("label_detector", p["label"]), p.get("label_detector", p["label"]))}
            if o["family"] not in fams:
                return False
            # cv2.intersectConvexConvex gives 0 for two identical boxes (coincident edges), so the same box is matched by its center
            if np.hypot(*(np.array(pb["center"][:2]) - o["center"][:2])) < 0.05:
                return True
            return footprint_overlap(o, {"center": np.array(pb["center"]), "size": np.array(pb["size"]), "yaw": pb.get("yaw", 0.0)}) > 0.5
        new = [o for o in final if not any(same(o, p) for p in previous + judged)]
        print(f"--keep-ids: {len(previous)} objects kept as they were, {len(new)} new: {Counter(o['label'] for o in new)}", flush=True)
        final = new
    first = 1 + max((int(p["id"][3:]) for p in previous), default=-1)
    out_objs = list(previous)
    for k, o in enumerate(final, start=first):
        oid = f"obj{k:04d}"
        dets = o["dets"]
        np.savez_compressed(a.out / "points" / f"{oid}.npz", xyz=xyz[o["pidx"]].astype(np.float32), map_index=sub[o["pidx"]].astype(np.int64))
        frames = []
        for i in dets:
            frames.append({"index": int(L["frame"][i]), "file": keyframes[int(L["frame"][i])]["file"], "label": labels[i],
                           "conf": round(float(conf[i]), 3), "blur": round(float(blur[i]), 1), "bbox": L["box"][i].tolist(),
                           "touches_border": bool(L["border"][i]), "depth_m": round(float(L["depth"][i]), 2)})
        # best 3 crops: sharp, confident, big, not cut by the image border, from distinct frames
        score = [(blur_w[i] * conf[i] * min(1.0, np.sqrt(np.prod(L["box"][i][2:] - L["box"][i][:2])) / 200) * (0.5 if L["border"][i] else 1.0), i) for i in dets]
        crops, used = [], set()
        for _, i in sorted(score, reverse=True):
            fi = int(L["frame"][i])
            if fi in used:
                continue
            used.add(fi)
            img = cv2.imread(str(a.build / keyframes[fi]["file"]))
            x0, y0, x1, y1 = L["box"][i].astype(int)
            pw, ph = int(0.15 * (x1 - x0)) + 4, int(0.15 * (y1 - y0)) + 4
            crop = img[max(0, y0 - ph):y1 + ph, max(0, x0 - pw):x1 + pw]
            scale = 256 / max(crop.shape[:2])
            if scale < 1:
                crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            name = f"crops/{oid}_{len(crops)}.jpg"
            cv2.imwrite(str(a.out / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
            crops.append({"file": name, "frame": fi, "bbox": [int(x0), int(y0), int(x1), int(y1)]})
            if len(crops) == 3:
                break
        out_objs.append({
            "id": oid, "label": o["label"], "family": o["family"], "confidence": round(o["confidence"], 3),
            "label_votes": o["votes"], "n_frames": int(len(o["frames"])), "n_detections": int(len(dets)),
            "camera_spread_m": round(o["spread"], 2), "n_points": int(len(o["pidx"])), "points_file": f"points/{oid}.npz",
            "box": {"center": np.round(o["center"], 3).tolist(), "size": np.round(o["size"], 3).tolist(), "yaw": round(o["yaw"], 4)},
            "ground_z": round(o["ground_z"], 3) if np.isfinite(o["ground_z"]) else None,
            "faces_observed": faces_observed(o["center"], o["size"], o["yaw"], o["cams"], xyz[o["pidx"]]),
            "frac_on_facade": round(o["frac_on_facade"], 3), "facade_clearance_m": round(clearance(o), 2),
            "crops": crops, "frames": frames,
        })
    (a.out / "objects.json").write_text(json.dumps({
        "frame": "odom (m, +z up)",
        "note": "hypotheses, not placements: each is a cluster of map points that >= 3 keyframes called the same family; "
                "box.center z is mid-height above the ground, size = [length, width, height], yaw = length axis",
        "objects": out_objs}, indent=1))
    (a.out / "objects_dropped.json").write_text(json.dumps([{
        "label": o["label"], "reason": o["reason"], "n_frames": int(len(o["frames"])), "confidence": round(o["confidence"], 3),
        "center": np.round(o["center"], 2).tolist(), "size": np.round(o["size"], 2).tolist(),
        "frames": sorted(set(int(f) for f in o["frames"]))[:20]} for o in dropped] + judged, indent=0))
    stats = {
        "detections_per_label": dict(det_count.most_common()),
        "candidates_per_label": dict(Counter(o["label"] for o in objs).most_common()),
        "kept_per_label": dict(Counter(o["label"] for o in out_objs).most_common()),
        "added_by_keep_ids": [o["id"] for o in out_objs[len(previous):]] if a.keep_ids else None,
        "dropped_by_rule": dict(Counter(o["reason"].split()[0] for o in dropped).most_common()),
        "dropped_by_label_rule": {f"{lab} {r}": n for (lab, r), n in Counter((o["label"], o["reason"].split()[0]) for o in dropped).most_common()},
    }
    (a.out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats["kept_per_label"]), flush=True)
    print(f"kept {len(out_objs)} of {len(objs)} candidates; dropped by rule {stats['dropped_by_rule']}", flush=True)


if __name__ == "__main__":
    main()
