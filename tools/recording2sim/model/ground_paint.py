"""Paint on the ground from the lidar's reflectivity (model/ground/intensity.npz, lidar_intensity.py): road paint is
retro-reflective, so a stall line, a stencil, a disabled bay stands out over the ground 1 m around it even where the
night camera washed it out. road_markings.py lays what this finds; recording2sim_verify's markings_check.py lists
what it found that the markings layer does not cover.

    from ground_paint import paint_components
    comps, grid = paint_components(sim_build)   # [{"cells": (i, j) arrays, "shape": "line"|"blob", "rect", "color", "area_m2"}]

A cell is paint when its mean reflectivity stands --contrast over the ground around it (the mean over 1 m, seen
cells only) by at least `min_rise` and `rel_rise` of it, seen by 2 returns or more. Paint cells closed over 5 cm
and joined (8-connected) are one mark: a line when its rotated box is 0.6 m or longer and 6-40 cm wide and fills
half its box (a stall line, a lane dash), else a blob (a stencil's glyph, a bay symbol, a painted zone) up to 6 m2.
Its colour is the camera's there (colored_voxels.npz): yellow, blue or red when the voxels are saturated in that
hue, else white.
"""
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree


def paint_components(sim, min_rise=6.0, rel_rise=0.35, min_count=2, near=None, near_m=30.0):
    sim = Path(sim)
    d = np.load(sim / "model" / "ground" / "intensity.npz")
    mean, count, cell, origin = d["mean"], d["count"], float(d["cell"]), d["origin_xy"].astype(float)
    seen = np.isfinite(mean) & (count >= min_count)
    v = np.where(seen, mean, 0).astype(np.float32)
    k = int(round(1.0 / cell)) | 1
    bg = cv2.boxFilter(v, -1, (k, k), normalize=False) / np.maximum(cv2.boxFilter(seen.astype(np.float32), -1, (k, k), normalize=False), 1e-3)
    rise = v - bg
    # by unseen ground (a parked car's or a bin's shadow in the scans) the 1 m mean is from one side only: an edge
    # there is not paint
    k3 = int(round(0.5 / cell)) | 1
    full = cv2.boxFilter(seen.astype(np.float32), -1, (k3, k3)) > 0.85
    strong = seen & full & (rise >= np.maximum(min_rise, rel_rise * bg))
    # thin lines (a stall line worn to a faint stripe) at a lower rise, kept only if line-shaped below
    faint = seen & full & (rise >= np.maximum(min_rise / 2, rel_rise * bg / 2))
    # the camera's paint: worn yellow or blue paint on concrete reflects little, but its colour stands out (the
    # camera's ground voxels, colored_voxels.npz, on the same grid): saturation over the ground 1 m around it, in a
    # paint hue (yellow 12-40, blue 95-130, red under 8 or over 165 on OpenCV's 0-180)
    cam_paint, cam_hue = camera_paint(sim, origin, cell, mean.shape)
    # per-frame votes (ground_ortho.py): a cell 3+ frames saw, a third or more of them as paint, is paint in that hue
    op_ = Path(sim) / "model" / "ground" / "ortho.npz"
    if op_.exists():
        ov = np.load(op_)
        if "votes" in ov.files and ov["votes"].shape[1:] == mean.shape:
            vt = ov["votes"].astype(np.float32)
            fr = vt.sum(0)
            share = vt[1:] / np.maximum(fr, 1)
            best = share.argmax(0)
            voted = (fr >= 5) & (share.max(0) >= 0.5)
            n_v, lab_v, st_v, _ = cv2.connectedComponentsWithStats(voted.astype(np.uint8), connectivity=8)
            voted = np.isin(lab_v, np.nonzero(st_v[:, cv2.CC_STAT_AREA] >= 6)[0][1:])
            cam_paint = cam_paint | voted
            # hue codes: votes 1 white -> 0 (no hue), 2 yellow -> 1, 3 blue -> 2, 4 red -> 3
            cam_hue = np.where(voted & (best >= 1), best, cam_hue).astype(np.uint8)
    strong = strong | cam_paint
    faint = faint | cam_paint
    paint = strong
    if near is not None:
        # only around the walk (the map's far reach is a few sparse returns)
        pass

        ii, jj = np.nonzero(paint)
        xy = origin + (np.c_[ii, jj] + 0.5) * cell
        dist, _ = cKDTree(near).query(xy)
        keep = dist < near_m
        paint = np.zeros_like(paint)
        paint[ii[keep], jj[keep]] = True
        ii, jj = np.nonzero(faint)
        xy = origin + (np.c_[ii, jj] + 0.5) * cell
        dist, _ = cKDTree(near).query(xy)
        faint = np.zeros_like(faint)
        faint[ii[dist < near_m], jj[dist < near_m]] = True
    paint = cv2.morphologyEx(paint.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    faint = cv2.morphologyEx(faint.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    # the faint pass adds only its line-shaped marks (merged into the strong mask before labelling)
    nf, labf, statf, _ = cv2.connectedComponentsWithStats(faint, connectivity=8)
    for c in range(1, nf):
        x0, y0, w, h = statf[c, :4]
        ii, jj = np.nonzero(labf[y0 : y0 + h, x0 : x0 + w] == c)
        if len(ii) < 12:
            continue
        xy = origin + (np.c_[ii + y0, jj + x0] + 0.5) * cell
        (_, _), (rw, rh), _ = cv2.minAreaRect(xy.astype(np.float32))
        if max(rw, rh) >= 1.0 and min(rw, rh) <= 0.25 and len(ii) * cell * cell / max(rw * rh, 1e-6) >= 0.4:
            paint[ii + y0, jj + x0] = 1
    # worn stall lines show only in pieces: the ridge (a thin bright stripe over the ground right beside it: the
    # reflectivity minus its opening over 35 cm, which keeps what is under 35 cm wide and drops the scan pattern's
    # broad bands) carries each line mark on along its own axis across gaps under 30 cm (extend() below)
    vf = np.where(seen & full, v, 0).astype(np.float32)
    k35 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(0.35 / cell) | 1,) * 2)
    tophat = vf - cv2.morphologyEx(vf, cv2.MORPH_OPEN, k35)
    ridge = (((tophat >= np.maximum(0.75 * min_rise, 0.75 * rel_rise * bg)) & seen & full) | cam_paint).astype(np.uint8)
    if near is not None:
        ii, jj = np.nonzero(ridge)
        xy = origin + (np.c_[ii, jj] + 0.5) * cell
        dist, _ = cKDTree(near).query(xy)
        ridge[ii[dist >= near_m], jj[dist >= near_m]] = 0
    n, lab, stats, _ = cv2.connectedComponentsWithStats(paint, connectivity=8)
    cv_ = np.load(sim / "colored_voxels.npz")
    vx, vrgb = cv_["xyz"], cv_["rgb"]
    vi, vj = ((vx[:, 0] - origin[0]) / cell).astype(int), ((vx[:, 1] - origin[1]) / cell).astype(int)
    inb = (vi >= 0) & (vi < lab.shape[0]) & (vj >= 0) & (vj < lab.shape[1])
    vlab = np.zeros(len(vx), np.int32)
    vlab[inb] = lab[vi[inb], vj[inb]]
    order = np.argsort(vlab)
    starts = np.searchsorted(vlab[order], np.arange(n + 1))
    comps = []
    for c in range(1, n):
        area = stats[c, cv2.CC_STAT_AREA] * cell * cell
        if area < 0.04:
            continue
        x0, y0, w, h = stats[c, cv2.CC_STAT_LEFT], stats[c, cv2.CC_STAT_TOP], stats[c, cv2.CC_STAT_WIDTH], stats[c, cv2.CC_STAT_HEIGHT]
        # (cv2's x is the array's column = j, y its row = i)
        ii, jj = np.nonzero(lab[y0 : y0 + h, x0 : x0 + w] == c)
        ii, jj = ii + y0, jj + x0
        xy = origin + (np.c_[ii, jj] + 0.5) * cell
        (cx, cy), (rw, rh), ang = cv2.minAreaRect(xy.astype(np.float32))
        long_, wide = max(rw, rh), min(rw, rh)
        fill = area / max(rw * rh, 1e-6)
        if long_ >= 0.6 and 0.06 <= wide <= 0.3 and fill >= 0.5:
            shape = "line"
        elif area <= 6.0 and solid(xy, area) >= 0.5 and float(np.median(rise[ii, jj])) >= 10:
            shape = "blob"  # compact and clearly brighter (ragged faint blobs are scan noise)
        else:
            continue  # a bright patch of ground (fresh concrete, a wet sheen), not paint
        th = np.radians(ang) if rw >= rh else np.radians(ang + 90)
        axis = np.array([np.cos(th), np.sin(th)])
        rgb = vrgb[order[starts[c] : starts[c + 1]]]
        color = "white"
        hues = cam_hue[ii, jj]
        hues = hues[hues > 0]
        if len(hues) >= max(3, 0.25 * len(ii)):
            color = {1: "yellow", 2: "blue", 3: "red"}[int(np.bincount(hues.astype(int)).argmax())]
            rgb = rgb[:0]  # decided by the paint map
        if len(rgb) >= 3:
            hsv = cv2.cvtColor(np.median(rgb, 0).astype(np.uint8)[None, None], cv2.COLOR_RGB2HSV)[0, 0].astype(float)
            if hsv[1] > 60:
                color = "yellow" if 14 <= hsv[0] <= 35 else "blue" if 95 <= hsv[0] <= 130 else "red" if hsv[0] < 8 or hsv[0] > 165 else "white"
        comps.append({"cells": (ii, jj), "xy": xy, "shape": shape, "rect": (np.array([cx, cy]), axis, long_, wide), "color": color,
                      "area_m2": round(float(area), 3), "center": [round(float(cx), 2), round(float(cy), 2)]})
    # each line mark carried on along its axis while the ridge goes on (gaps under 30 cm), then overlapping
    # collinear lines merged: a stall line seen in three pieces is one line
    def ridge_at(p, ax):
        # on the line or one cell to either side of it, and not across a broad bright patch (2 cells further out dark)
        nrm = np.array([-ax[1], ax[0]]) * cell
        hit = lambda q: (0 <= int((q[0] - origin[0]) / cell) < ridge.shape[0] and 0 <= int((q[1] - origin[1]) / cell) < ridge.shape[1]
                         and ridge[int((q[0] - origin[0]) / cell), int((q[1] - origin[1]) / cell)])
        return any(hit(p + k * nrm) for k in (-1, 0, 1)) and not (hit(p + 3 * nrm) and hit(p - 3 * nrm))

    for x in comps:
        if x["shape"] != "line":
            continue
        c0, ax, L, w = x["rect"]
        ends = []
        for sgn in (-1, 1):
            t, last, gap = L / 2, L / 2, 0.0
            while gap < 0.3 and t < L / 2 + 2.5:
                t += cell
                if ridge_at(c0 + sgn * ax * t, ax):
                    last, gap = t, 0.0
                else:
                    gap += cell
            ends.append(last)
        lo, hi = -ends[0], ends[1]
        x["rect"] = (c0 + ax * (lo + hi) / 2, ax, hi - lo, w)
    merged = []
    for x in sorted([x for x in comps if x["shape"] == "line"], key=lambda x: -x["rect"][2]):
        c0, ax, L, w = x["rect"]
        host = next((m for m in merged if abs(ax @ m["rect"][1]) > 0.98 and abs(np.cross(m["rect"][1], c0 - m["rect"][0])) < 0.12
                     and abs((c0 - m["rect"][0]) @ m["rect"][1]) < (m["rect"][2] + L) / 2 + 0.3), None)
        if host is None:
            merged.append(x)
            continue
        hc, hax, hL, hw = host["rect"]
        ts = [(c0 - hc) @ hax + s_ * L / 2 for s_ in (-1, 1)] + [-hL / 2, hL / 2]
        host["rect"] = (hc + hax * (min(ts) + max(ts)) / 2, hax, max(ts) - min(ts), max(hw, w))
    # the two sources must agree: paint is bright in the lidar AND bright or paint-coloured in the photos; a mark only
    # one of them shows bright while the other sees that spot plainly is not paint (a tar seam or a sealed crack is
    # lidar-bright and photo-dark: vf11's diagonal). Where one source did not see the spot, the shape decides: a
    # line of steady width is paint, a ragged one a seam
    op = Path(sim) / "model" / "ground" / "ortho.npz"
    o_ = np.load(op) if op.exists() else None
    has_photo = o_ is not None and o_["rgb"].shape[:2] == lab.shape
    if has_photo:
        val = cv2.cvtColor(o_["rgb"], cv2.COLOR_RGB2GRAY).astype(np.float32)
        seen_o = np.isfinite(o_["range"]).astype(np.float32)
        k1 = int(round(1.0 / cell)) | 1
        vbg = cv2.boxFilter(val * seen_o, -1, (k1, k1), normalize=False) / np.maximum(cv2.boxFilter(seen_o, -1, (k1, k1), normalize=False), 1e-3)
        pv = o_["votes"].astype(np.float32) if "votes" in o_.files else None
        frames = pv.sum(0) if pv is not None else None

    def samples(x):
        c0, ax, L, w = x["rect"]
        pts = np.array([c0 + ax * t for t in np.linspace(-L / 2, L / 2, 25)]) if x["shape"] == "line" else x["xy"]
        ij = ((pts - origin) / cell).astype(int)
        ok_ = (ij[:, 0] >= 0) & (ij[:, 0] < lab.shape[0]) & (ij[:, 1] >= 0) & (ij[:, 1] < lab.shape[1])
        return ij[ok_]

    def photo_says(x):
        """True paint / False not paint / None the photos did not see it."""
        if not has_photo:
            return None
        ij = samples(x)
        ok_ = seen_o[ij[:, 0], ij[:, 1]] > 0
        if ok_.sum() < 6:
            return None
        ij = ij[ok_]
        if pv is not None:
            fr = frames[ij[:, 0], ij[:, 1]]
            paint_frames = pv[1:, ij[:, 0], ij[:, 1]].sum(0)
            if (fr >= 3).mean() >= 0.5:
                return bool(np.median(paint_frames / np.maximum(fr, 1)) >= 0.2)
        rise_ = val[ij[:, 0], ij[:, 1]] - vbg[ij[:, 0], ij[:, 1]]
        return bool(np.median(rise_) >= 3) or bool(cam_paint[ij[:, 0], ij[:, 1]].mean() >= 0.3)

    def lidar_says(x):
        ij = samples(x)
        ok_ = seen[ij[:, 0], ij[:, 1]]
        if ok_.sum() < 6:
            return None
        ij = ij[ok_]
        return bool(np.median(rise[ij[:, 0], ij[:, 1]]) >= 0.5 * np.maximum(min_rise, rel_rise * np.median(bg[ij[:, 0], ij[:, 1]])))

    def steady(x):
        """A line whose width (its cells across the axis, per 20 cm along it) varies under 40%."""
        if x["shape"] != "line" or not len(x["cells"][0]):
            return x["shape"] == "line"
        c0, ax, L, w = x["rect"]
        p_ = x["xy"] - c0
        t_, s_ = p_ @ ax, p_ @ np.array([-ax[1], ax[0]])
        widths = [np.ptp(s_[(t_ >= a_) & (t_ < a_ + 0.2)]) for a_ in np.arange(-L / 2, L / 2, 0.2) if ((t_ >= a_) & (t_ < a_ + 0.2)).sum() >= 2]
        return len(widths) >= 3 and np.std(widths) <= 0.4 * max(np.mean(widths), cell)

    def agree(x):
        if x["color"] == "yellow":
            return True  # its paint hue is the photos' own evidence (a seam has no hue); it may be dull in the lidar
        if x["color"] in ("blue", "red"):
            # rare paints, and the night photos' blue cast and red tail lights make false hues: the lidar must see it
            # too (vf14, vf15: blue slivers on plain sidewalk)
            return bool(lidar_says(x))
        ph, li = photo_says(x), lidar_says(x)
        if ph is not None and li is not None:
            return ph and li
        if ph is None and li is None:
            return False
        return steady(x) if x["shape"] == "line" else bool(ph or li)

    merged = [x for x in merged if agree(x)]
    comps = [x for x in comps if x["shape"] == "line" or agree(x)]
    # a painted line on the ground is a stall line, a dash, a bar: 8 m or shorter (lane and edge lines come from the
    # street plan); a longer bright run is a joint's sealant or a kerb shadow edge
    comps = [x for x in merged if x["rect"][2] <= 8.0] + [x for x in comps if x["shape"] != "line"]
    return comps, (origin, cell, lab.shape)


def camera_paint(sim, origin, cell, shape):
    """(paint mask, hue code 1 yellow / 2 blue / 3 red / 0 none) on the grid from the camera's ground voxels."""
    cv_ = np.load(Path(sim) / "colored_voxels.npz")
    g = np.load(Path(sim) / "ground.npz")
    H, go, gc = g["height"], g["origin_xy"].astype(float), float(g["cell"])
    X, C = cv_["xyz"], cv_["rgb"]
    gi, gj = ((X[:, 0] - go[0]) / gc).astype(int), ((X[:, 1] - go[1]) / gc).astype(int)
    ok = (gi >= 0) & (gi < H.shape[0]) & (gj >= 0) & (gj < H.shape[1])
    ok[ok] &= np.abs(X[ok, 2] - H[gi[ok], gj[ok]]) < 0.08
    X, C = X[ok], C[ok]
    hsv = cv2.cvtColor(C.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(np.float32)
    ci, cj = ((X[:, 0] - origin[0]) / cell).astype(int), ((X[:, 1] - origin[1]) / cell).astype(int)
    ok = (ci >= 0) & (ci < shape[0]) & (cj >= 0) & (cj < shape[1])
    ci, cj, hsv = ci[ok], cj[ok], hsv[ok]
    n = np.zeros(shape, np.float32)
    sat = np.zeros(shape, np.float32)
    np.add.at(n, (ci, cj), 1)
    np.add.at(sat, (ci, cj), hsv[:, 1])
    code = np.where((hsv[:, 0] >= 12) & (hsv[:, 0] <= 40), 1, np.where((hsv[:, 0] >= 95) & (hsv[:, 0] <= 130), 2,
                    np.where((hsv[:, 0] < 8) | (hsv[:, 0] > 165), 3, 0)))
    votes = np.zeros((4,) + shape, np.float32)
    np.add.at(votes, (code, ci, cj), 1)
    # the ground photo (ground_ortho.py: each cell from the nearest keyframe, sharp at the walker's feet) where it
    # saw the cell: its colour counts as 3 voxels
    op = Path(sim) / "model" / "ground" / "ortho.npz"
    if op.exists():
        o_ = np.load(op)
        if o_["rgb"].shape[:2] == shape and abs(float(o_["cell"]) - cell) < 1e-9:
            # where the averaged ground photo saw the cell it decides (the voxels' colour averages the paint into
            # the ground beside it; added to them, faded yellow and blue fell under the threshold)
            seen_o = np.isfinite(o_["range"])
            ohsv = cv2.cvtColor(o_["rgb"], cv2.COLOR_RGB2HSV).astype(np.float32)
            n[seen_o] = 1
            sat[seen_o] = ohsv[..., 1][seen_o]
            h_ = ohsv[..., 0]
            oc = np.where((h_ >= 12) & (h_ <= 40), 1, np.where((h_ >= 95) & (h_ <= 130), 2, np.where((h_ < 8) | (h_ > 165), 3, 0)))
            for c_ in range(4):
                votes[c_][seen_o] = (oc == c_)[seen_o]
    seen = n > 0
    sat = np.where(seen, sat / np.maximum(n, 1), 0)
    k = int(round(1.0 / cell)) | 1
    bg = cv2.boxFilter(sat, -1, (k, k), normalize=False) / np.maximum(cv2.boxFilter(seen.astype(np.float32), -1, (k, k), normalize=False), 1e-3)
    hue = votes[1:].argmax(0) + 1
    in_hue = votes[1:].max(0) >= 0.6 * np.maximum(n, 1)
    mask = seen & in_hue & (sat >= 40) & (sat - bg >= 15)
    # single specks are noise; a 10 cm line is 2 cells wide, so no opening (it would erase a diagonal line)
    n_m, lab_m, st_m, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    mask = np.isin(lab_m, np.nonzero(st_m[:, cv2.CC_STAT_AREA] >= 6)[0][1:])
    return mask, np.where(mask, hue, 0).astype(np.uint8)


def solid(xy, area):
    """Area over the convex hull's area."""
    hull = cv2.convexHull(xy.astype(np.float32))
    return area / max(cv2.contourArea(hull), 1e-6)


def runs(comp, cell):
    """A blob's cells as row runs: (x0, x1, y) per run of consecutive cells along x (each a cell-tall strip)."""
    ii, jj = comp["cells"]
    out = []
    for j in np.unique(jj):
        row = np.sort(ii[jj == j])
        breaks = np.nonzero(np.diff(row) > 1)[0]
        for a, b in zip(np.r_[0, breaks + 1], np.r_[breaks, len(row) - 1]):
            out.append((row[a], row[b], j))
    return out


def stencil_candidates(sim, near=None, near_m=30.0, texts=None, heights=(0.35, 0.45, 0.55, 0.65), min_score=0.45):
    """Painted legends (a stall number, a survey "25") found in the per-frame paint votes (ground_ortho.py's votes,
    yellow and white) by template matching: each compact group of voted paint cells is scored against every text in
    `texts` (default the digits and two-digit numbers 00-99 seen as one or two glyphs) rendered at each height and
    every 10 degrees (normalised cross-correlation on the 5 cm grid); the best fit over min_score, with a margin over
    the next text, is a stencil: {"text", "center", "heading" (rad, the glyph's up), "height", "color", "score"}."""
    import itertools

    o_ = np.load(Path(sim) / "model" / "ground" / "ortho.npz")
    if "votes" not in o_.files:
        return []
    origin, cell = o_["origin_xy"].astype(float), float(o_["cell"])
    vt = o_["votes"].astype(np.float32)
    fr = vt.sum(0)
    share = {"white": vt[1] / np.maximum(fr, 1), "yellow": vt[2] / np.maximum(fr, 1)}
    texts = texts or [str(d) for d in range(10)]
    out = []
    for color, sh in share.items():
        mask = ((sh >= 0.1) & (fr >= 20)).astype(np.uint8)  # a glyph seen by many frames, faintly in each
        # stall and lane lines out first (long thin runs), so a glyph beside a line is its own group
        n_l, lab_l, st_l, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for k in range(1, n_l):
            ii, jj = np.nonzero(lab_l == k) if st_l[k, cv2.CC_STAT_AREA] > 30 else ((), ())
            if len(ii) > 30:
                (_, _), (rw, rh), _ = cv2.minAreaRect(np.c_[jj, ii].astype(np.float32))
                if max(rw, rh) * cell >= 1.0 and min(rw, rh) * cell <= 0.25:
                    mask[ii, jj] = 0
        grp = cv2.dilate(mask, np.ones((int(0.12 / cell),) * 2, np.uint8))  # one glyph's strokes, not its neighbour
        n, lab, st, _ = cv2.connectedComponentsWithStats(grp, connectivity=8)
        for k in range(1, n):
            x0, y0, w, h = st[k, :4]
            if not 0.2 <= max(w, h) * cell <= 0.9:  # one glyph
                continue
            if mask[y0 : y0 + h, x0 : x0 + w].sum() * cell * cell < 0.03:
                continue
            cy, cx = y0 + h / 2, x0 + w / 2  # (row = i, column = j)
            ctr = origin + (np.array([cy, cx]) + 0.5) * cell
            if near is not None and cKDTree(near).query(ctr)[0] > near_m:
                continue
            pad = int(0.5 / cell)
            i0, j0 = int(cy) - (h // 2) - pad, int(cx) - (w // 2) - pad
            win = sh[max(0, i0) : i0 + h + 2 * pad, max(0, j0) : j0 + w + 2 * pad].astype(np.float32)
            if win.size == 0 or win.std() < 1e-3:
                continue
            best = []
            for text in texts:
                top = -1.0
                for hgt in heights:
                    hp = max(6, int(hgt / cell))
                    scale = hp / 22.0
                    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, max(1, int(hp / 7)))
                    canvas = np.zeros((th + 8, tw + 8), np.uint8)
                    cv2.putText(canvas, text, (4, th + 4), cv2.FONT_HERSHEY_SIMPLEX, scale, 255, max(1, int(hp / 7)))
                    for ang in range(0, 360, 10):
                        M = cv2.getRotationMatrix2D((canvas.shape[1] / 2, canvas.shape[0] / 2), ang, 1.0)
                        side = int(np.hypot(*canvas.shape)) + 2
                        M[0, 2] += (side - canvas.shape[1]) / 2
                        M[1, 2] += (side - canvas.shape[0]) / 2
                        # the grid is (row = x, column = y): world-up-is-north text is the image transposed
                        tpl = cv2.warpAffine(canvas, M, (side, side)).astype(np.float32).T / 255
                        if tpl.shape[0] > win.shape[0] or tpl.shape[1] > win.shape[1]:
                            continue
                        r = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
                        _, mx, _, loc = cv2.minMaxLoc(r)
                        if mx > top:
                            top = mx
                            # the template's centre in the grid; the glyph's up: the canvas's -row axis turned by ang
                            ci = max(0, i0) + loc[1] + side / 2
                            cj = max(0, j0) + loc[0] + side / 2
                            th_ = np.radians(ang)
                            # the canvas's up (-row) after cv2's rotation by ang (counter-clockwise on screen), as
                            # (row, col); transposed onto the grid that is (x, y)
                            up_img = np.array([-np.cos(th_), -np.sin(th_)])  # (row, col) on the canvas
                            up_xy = np.array([up_img[1], up_img[0]])
                            fit = (text, origin + (np.array([ci, cj]) + 0.5) * cell, float(np.arctan2(up_xy[1], up_xy[0])), hgt, mx)
                best.append((top, fit))
            best.sort(key=lambda b: -b[0])
            if best and best[0][0] >= min_score:
                text, c_, head, hgt, sc = best[0][1]
                out.append({"text": text, "center": [round(float(c_[0]), 2), round(float(c_[1]), 2)], "heading": round(head, 3),
                            "height": hgt, "color": color, "score": round(float(sc), 3)})
    # glyphs side by side (same height and heading, their centres along the reading direction 0.4-1.0 glyph heights
    # apart) are one legend, read left to right
    out.sort(key=lambda g: -g["score"])
    used, legends = set(), []
    for a_, g in enumerate(out):
        if a_ in used:
            continue
        up = np.array([np.cos(g["heading"]), np.sin(g["heading"])])
        right = np.array([up[1], -up[0]])
        row = [(0.0, a_)]
        for b_, q in enumerate(out):
            if b_ in used or b_ == a_ or q["color"] != g["color"] or abs((q["heading"] - g["heading"] + np.pi) % (2 * np.pi) - np.pi) > np.radians(25):
                continue
            d_ = np.array(q["center"]) - np.array(g["center"])
            along, across = d_ @ right, abs(d_ @ up)
            if across < 0.3 * g["height"] and 0.4 * g["height"] <= abs(along) <= 1.6 * g["height"] * 1.0:
                row.append((along, b_))
        row.sort()
        used |= {k for _, k in row}
        glyphs = [out[k] for _, k in row]
        ctr = np.mean([gl["center"] for gl in glyphs], 0)
        legends.append({"text": "".join(gl["text"] for gl in glyphs), "center": [round(float(ctr[0]), 2), round(float(ctr[1]), 2)],
                        "heading": g["heading"], "height": g["height"], "color": g["color"],
                        "score": round(float(np.mean([gl["score"] for gl in glyphs])), 3)})
    return legends
