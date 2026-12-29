"""Does a textured ground repeat visibly? A top-down picture of a piece's asphalt (its own triangles, textured as
the level's material: the colour map at its UVs times the per-vertex variation), its autocorrelation, and the
highest peak away from the centre: a texture tiling every P metres shows a peak near 1 at a lag of P. The bar is
measured, not chosen: the same peak in a real asphalt photograph (the material's source, one photo, no repeats),
over the lags that photo holds. A piece fails when its peak stands above that.

    from tiling_check import tiling_check
    r = tiling_check(pool, looks["high"], look="asphalt", source="~/.cache/.../asphalt/color.png", source_tile_m=3.0)
    r["pass"], r["peak"], r["lag_m"], r["bar"]

Lags looked at: from 0.5 m (the grain's own lobe) to 12 m (asphalt's grain is resolved at street level within
about that distance from the camera; farther, mip-mapping averages it away), and at most half the picture.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

PX = 0.02  # m per pixel: the grain's scale
LAG_MIN, LAG_MAX = 0.5, 12.0


def _autocorr(img):
    """Normalised autocorrelation of a picture (mean removed, Hann-windowed), 1 at zero lag; and its lags in px."""
    a = img - img.mean()
    h, w = a.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    a = a * win
    F = np.fft.fft2(a, s=(2 * h, 2 * w))
    ac = np.fft.ifft2(F * np.conj(F)).real
    ac = np.fft.fftshift(ac)
    # the window's own autocorrelation, so a lag's value is a correlation, not the overlap's size
    W = np.fft.fft2(win, s=(2 * h, 2 * w))
    wn = np.fft.fftshift(np.fft.ifft2(W * np.conj(W)).real)
    ac = ac / np.maximum(wn, wn.max() * 0.05) / max(ac.max() / wn.max(), 1e-12)
    cy, cx = h, w
    yy, xx = np.mgrid[0: 2 * h, 0: 2 * w]
    r = np.hypot(yy - cy, xx - cx)
    return ac, r


def peak(img, lag_min=LAG_MIN, lag_max=LAG_MAX, px=PX):
    ac, r = _autocorr(img.astype(np.float64))
    lim = min(lag_max / px, min(img.shape) / 2)
    ring = (r >= lag_min / px) & (r <= lim)
    if not ring.any():
        return 0.0, 0.0
    k = np.argmax(np.where(ring, ac, -np.inf))
    return float(ac.flat[k]), float(r.flat[k] * px)


def render(pool, spec, look="asphalt", variation=None, px=PX):
    """The look's triangles from above at px m a pixel: the colour map's luminance at each pixel's UV (st / tile;
    world xy when the look is textured in the plan's frame) times the variation; nan off the look."""
    from PIL import Image

    tex = np.asarray(Image.open(spec["color"]).convert("L"), np.float32) / 255.0
    th, tw = tex.shape
    tile = spec.get("tile_m", 1.0)
    F = [(f, st) for f, st in zip(pool.F, pool.ST) if f[3] == look]
    if not F:
        return None
    V = np.array(pool.V)
    P = np.array([[V[a][:2], V[b][:2], V[c][:2]] for (a, b, c, _), _st in F])
    ST = np.array([[V[a][:2], V[b][:2], V[c][:2]] if spec.get("world_uv") else st for (a, b, c, _), st in F], float)
    lo, hi = P.reshape(-1, 2).min(0), P.reshape(-1, 2).max(0)
    w, h = int(np.ceil((hi[0] - lo[0]) / px)), int(np.ceil((hi[1] - lo[1]) / px))
    img = np.full((h, w), np.nan, np.float32)
    for tri, st in zip(P, ST):
        x0, y0 = np.floor((tri.min(0) - lo) / px).astype(int)
        x1, y1 = np.ceil((tri.max(0) - lo) / px).astype(int)
        yy, xx = np.mgrid[max(y0, 0): min(y1, h), max(x0, 0): min(x1, w)]
        if not yy.size:
            continue
        q = np.c_[xx.ravel() + 0.5, yy.ravel() + 0.5] * px + lo
        a, b, c = tri
        den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(den) < 1e-12:
            continue
        l1 = ((b[1] - c[1]) * (q[:, 0] - c[0]) + (c[0] - b[0]) * (q[:, 1] - c[1])) / den
        l2 = ((c[1] - a[1]) * (q[:, 0] - c[0]) + (a[0] - c[0]) * (q[:, 1] - c[1])) / den
        l3 = 1 - l1 - l2
        inside = (l1 >= -1e-9) & (l2 >= -1e-9) & (l3 >= -1e-9)
        if not inside.any():
            continue
        uv = (l1[:, None] * st[0] + l2[:, None] * st[1] + l3[:, None] * st[2])[inside] / tile
        tx = ((uv[:, 0] % 1.0) * tw).astype(int) % tw
        ty = (((1 - uv[:, 1]) % 1.0) * th).astype(int) % th
        val = tex[ty, tx]
        if variation is not None:
            val = val * variation(q[inside])
        img[yy.ravel()[inside], xx.ravel()[inside]] = val
    return img


def biggest_box(mask):
    """The largest axis-aligned rectangle of True in a mask (rows x cols), by the histogram method."""
    h, w = mask.shape
    heights = np.zeros(w, int)
    best = (0, 0, 0, 0, 0)
    for y in range(h):
        heights = np.where(mask[y], heights + 1, 0)
        stack = []
        for x in range(w + 1):
            cur = heights[x] if x < w else 0
            start = x
            while stack and stack[-1][1] >= cur:
                start, hh = stack.pop()
                area = hh * (x - start)
                if area > best[0]:
                    best = (area, y - hh + 1, start, y + 1, x)
            stack.append((start, cur))
    _, y0, x0, y1, x1 = best
    return y0, x0, y1, x1


def tiling_check(pool, spec, look="asphalt", source=None, source_tile_m=3.0, variation=None):
    img = render(pool, spec, look, variation)
    if img is None:
        return {"pass": True, "why": f"no {look}"}
    y0, x0, y1, x1 = biggest_box(np.isfinite(img))
    win = img[y0:y1, x0:x1]
    pk, lag = peak(win)
    # the bar: the real photograph's own peak over the lags it holds (one photo: nothing in it repeats)
    from PIL import Image

    src = np.asarray(Image.open(Path(source).expanduser()).convert("L"), np.float32) / 255.0
    spx = source_tile_m / src.shape[1]
    bar, bar_lag = peak(src, LAG_MIN, source_tile_m / 2, spx)
    return {"pass": bool(pk <= bar), "peak": round(pk, 3), "lag_m": round(lag, 2), "bar": round(bar, 3), "bar_lag_m": round(bar_lag, 2),
            "window_m": [round((x1 - x0) * PX, 1), round((y1 - y0) * PX, 1)]}
