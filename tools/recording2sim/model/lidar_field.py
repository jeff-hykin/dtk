"""The ground's height from the lidar: LidarField, a raster of the ground points' mean height blurred over flat ground
only, so a curb's face never smears into the road or the sidewalk beside it. street_builder.py takes every height of
the street from it; street_templates.py measures the road's crown with it.

    F = LidarField(SIM_BUILD)      # ground.npz's ground flags over map_points.npz
    F.top(xy)                      # height per point, nan where no flat ground was seen within the blur
    F.noise                        # (median, p90) of a cell's height off its 3x3 neighbours' mean
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

LIDAR_R = 0.1  # m: the raster (the layout's own)
LIDAR_BLUR = 0.15  # m: the blur over flat ground


def push_pull(Z, W):
    """Z filled where W (0..1) is 0: each level 2x2 weighted means of the one below (weights clipped to 1), the gaps
    taking the coarser level's fill, upsampled bilinearly."""
    import cv2

    Z, W = np.asarray(Z, np.float32), np.asarray(W, np.float32)
    if W.min() >= 1 or not W.any():
        return Z
    if min(Z.shape) <= 2:
        return np.where(W > 0, Z, float((Z * W).sum() / W.sum())).astype(np.float32)
    h, w = Z.shape
    H, Wd = h + h % 2, w + w % 2
    zp, wp = np.zeros((H, Wd), np.float32), np.zeros((H, Wd), np.float32)
    zp[:h, :w], wp[:h, :w] = Z * W, W
    zs = zp.reshape(H // 2, 2, Wd // 2, 2).sum((1, 3))
    ws = wp.reshape(H // 2, 2, Wd // 2, 2).sum((1, 3))
    coarse = push_pull(zs / np.maximum(ws, 1e-9), np.minimum(ws, 1.0))
    up = cv2.resize(coarse, (Wd, H), interpolation=cv2.INTER_LINEAR)[:h, :w]
    return W * Z + (1 - W) * up


class LidarField:
    """The ground's height from the lidar's ground points: a LIDAR_R raster of their mean height, blurred (LIDAR_BLUR,
    normalized) over flat cells only (a 0.5 m window of 3x3 means spanning under 4 cm: a curb face's cells hold heights between top
    and foot). top(xy) is nan where no flat point lies within the blur. noise: the median and p90 of a cell's height
    off its 3x3 neighbours' mean, which set the medium/high row tolerances."""

    def __init__(self, root: Path):
        import cv2
        from scipy import ndimage

        g = np.load(root / "ground.npz")
        P = np.load(root / "map_points.npz")["xyz"]
        pts = P[np.unpackbits(g["is_ground"])[: len(P)].astype(bool)]
        self.o = pts[:, :2].min(0) - 1.0
        n = np.ceil((pts[:, :2].max(0) + 1.0 - self.o) / LIDAR_R).astype(int)
        ij = ((pts[:, :2] - self.o) / LIDAR_R).astype(int)
        flat = ij[:, 0] * n[1] + ij[:, 1]
        cnt = np.bincount(flat, minlength=n[0] * n[1]).reshape(n)
        Z = (np.bincount(flat, pts[:, 2], n[0] * n[1]).reshape(n) / np.maximum(cnt, 1)).astype(np.float32)
        seen = cnt > 0
        # the lowest ground point per cell (two or more points): the floor, never a dock top or a wall's foot counted in
        lo = np.full(n[0] * n[1], np.inf)
        np.minimum.at(lo, flat, pts[:, 2])
        lo = lo.reshape(n)
        self.Zlow = np.where(cnt >= 2, lo, np.nan).astype(np.float32)
        w3 = ndimage.uniform_filter(seen.astype(np.float32), 3)
        mu3 = ndimage.uniform_filter(np.where(seen, Z, 0).astype(np.float32), 3) / np.maximum(w3, 1e-6)
        res = np.abs(Z - mu3)[seen & (w3 > 0.6)]
        self.noise = (float(np.median(res)), float(np.percentile(res, 90)))
        zf = np.where(seen, Z, np.nan)
        # the step test on the 3x3 mean (a single cell's noise is no step)
        big = np.where(seen, mu3, -1e9)
        small = np.where(seen, mu3, 1e9)
        rng = ndimage.maximum_filter(big, 5) - ndimage.minimum_filter(small, 5)
        ok = seen & (rng < 0.04)
        sig = LIDAR_BLUR / LIDAR_R
        wsum = cv2.GaussianBlur(ok.astype(np.float32), (0, 0), sig)
        zs = cv2.GaussianBlur(np.where(ok, zf, 0).astype(np.float32), (0, 0), sig) / np.maximum(wsum, 1e-6)
        self.Z = np.where(wsum > 0.05, zs, np.nan).astype(np.float32)
        self.Z3 = np.where(seen & (w3 > 0.3), mu3, np.nan).astype(np.float32)  # every seen cell's 3x3 mean (steps kept)
        self.n = n
        print(f"lidar field: {len(pts)} ground points, {ok.sum()} flat {LIDAR_R} m cells; cell noise median {self.noise[0] * 1000:.1f} mm, p90 {self.noise[1] * 1000:.1f} mm")

    def top(self, xy):
        """Bilinear height at each point (nan where any of the 4 cells is unseen)."""
        xy = np.atleast_2d(xy)
        f = (xy - self.o) / LIDAR_R - 0.5
        i0 = np.floor(f).astype(int)
        t = f - i0
        i0[:, 0] = np.clip(i0[:, 0], 0, self.n[0] - 2)
        i0[:, 1] = np.clip(i0[:, 1], 0, self.n[1] - 2)
        Z = self.Z
        a, b = Z[i0[:, 0], i0[:, 1]], Z[i0[:, 0] + 1, i0[:, 1]]
        c, d = Z[i0[:, 0], i0[:, 1] + 1], Z[i0[:, 0] + 1, i0[:, 1] + 1]
        return (a * (1 - t[:, 0]) + b * t[:, 0]) * (1 - t[:, 1]) + (c * (1 - t[:, 0]) + d * t[:, 0]) * t[:, 1]

    def lowest(self, xy):
        """The lowest ground point's height in each point's cell, a 3x3 median of it over the seen cells; where the lidar
        saw none, the seen floor around the gap spread smoothly across it (push-pull: each coarser level the weighted
        mean of the finer, filled back down bilinearly), so the nearest floor rules a gap's edge and the far ones blend
        in its middle. The nearest seen cell's drew a cliff where two seen floors' reaches met (under a building)."""
        if not hasattr(self, "_low_f"):
            from scipy import ndimage

            ok = np.isfinite(self.Zlow)
            self._low_f = ndimage.median_filter(push_pull(np.where(ok, self.Zlow, 0.0), ok.astype(np.float32)), size=3)
        ij = np.floor((np.atleast_2d(xy) - self.o) / LIDAR_R).astype(int)
        ij[:, 0] = np.clip(ij[:, 0], 0, self.n[0] - 1)
        ij[:, 1] = np.clip(ij[:, 1], 0, self.n[1] - 1)
        return self._low_f[ij[:, 0], ij[:, 1]].astype(float)

    def nearest(self, xy):
        """The height of the nearest cell the lidar saw as flat ground (where it saw none here: under a car, by a wall)."""
        if not hasattr(self, "_near"):
            from scipy import ndimage

            self._near = ndimage.distance_transform_edt(~np.isfinite(self.Z), return_distances=False, return_indices=True)
        ij = np.floor((np.atleast_2d(xy) - self.o) / LIDAR_R).astype(int)
        ij[:, 0] = np.clip(ij[:, 0], 0, self.n[0] - 1)
        ij[:, 1] = np.clip(ij[:, 1], 0, self.n[1] - 1)
        ni, nj = self._near[0][ij[:, 0], ij[:, 1]], self._near[1][ij[:, 0], ij[:, 1]]
        return self.Z[ni, nj].astype(float)

    def raw(self, xy):
        """The 3x3 mean height at each point's cell, curb faces and all (nan where unseen): for finding steps."""
        xy = np.atleast_2d(xy)
        ij = np.floor((xy - self.o) / LIDAR_R).astype(int)
        ok = (ij >= 0).all(1) & (ij[:, 0] < self.n[0]) & (ij[:, 1] < self.n[1])
        out = np.full(len(xy), np.nan)
        out[ok] = self.Z3[ij[ok, 0], ij[ok, 1]]
        return out
