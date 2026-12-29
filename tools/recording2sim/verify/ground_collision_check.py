"""The street layer's ground colliders against the ground they stand for: the collision prisms' top faces and the low
level's drawn ground (what the colliders are built from), both sampled every --step m from above. A gap is a sample
the drawn ground covers and no collider does (a robot falls through); a sag is a collider top under the drawn ground,
or under its neighbour, by more than the map's voxel size (a robot trips or sinks). Overlays (paint, joints, wells,
covers) are not ground.

usage: ground_collision_check.py STREET.usda [--map map_points.npz] [--step 0.1] [--box X0 Y0 X1 Y1] [--png OUT]
exit 1 when any gap or sag.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

OVERLAYS = ("joints", "wells", "covers", "paint", "decal")


def triangles(prim, xc) -> np.ndarray:
    from pxr import UsdGeom

    m = UsdGeom.Mesh(prim)
    pts = np.asarray(m.GetPointsAttr().Get() or [], float)
    counts = np.asarray(m.GetFaceVertexCountsAttr().Get() or [], int)
    if not len(pts) or not len(counts):
        return np.zeros((0, 3, 3))
    M = np.asarray(xc.GetLocalToWorldTransform(prim), float)
    w = pts @ M[:3, :3] + M[3, :3]
    idx = np.asarray(m.GetFaceVertexIndicesAttr().Get(), int)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    return w[np.array([(idx[s], idx[s + k], idx[s + k + 1]) for s, c in zip(starts, counts) for k in range(1, c - 1)])]


def collider_tops(prim, xc) -> np.ndarray:
    """A collision prism's top face (its first face), fanned into triangles."""
    from pxr import UsdGeom

    m = UsdGeom.Mesh(prim)
    pts = np.asarray(m.GetPointsAttr().Get(), float)
    M = np.asarray(xc.GetLocalToWorldTransform(prim), float)
    w = pts @ M[:3, :3] + M[3, :3]
    n = int(m.GetFaceVertexCountsAttr().Get()[0])
    top = w[np.asarray(m.GetFaceVertexIndicesAttr().Get()[:n], int)]
    return np.array([[top[0], top[k], top[k + 1]] for k in range(1, n - 1)])


def raster(tris: np.ndarray, x0: float, y0: float, step: float, shape: tuple) -> np.ndarray:
    """The highest z of tris over each sample (NaN where none)."""
    Z = np.full(shape, np.nan)
    for t in tris:
        lo, hi = t[:, :2].min(0), t[:, :2].max(0)
        i0, j0 = np.maximum(np.ceil((lo - (x0, y0)) / step).astype(int), 0)
        i1, j1 = np.minimum(np.floor((hi - (x0, y0)) / step).astype(int), np.array(shape) - 1)
        if i1 < i0 or j1 < j0:
            continue
        X, Y = np.meshgrid(x0 + np.arange(i0, i1 + 1) * step, y0 + np.arange(j0, j1 + 1) * step, indexing="ij")
        a, b, c = t
        d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(d) < 1e-12:
            continue
        l1 = ((b[1] - c[1]) * (X - c[0]) + (c[0] - b[0]) * (Y - c[1])) / d
        l2 = ((c[1] - a[1]) * (X - c[0]) + (a[0] - c[0]) * (Y - c[1])) / d
        l3 = 1 - l1 - l2
        eps = -1e-9
        inside = (l1 >= eps) & (l2 >= eps) & (l3 >= eps)
        z = l1 * a[2] + l2 * b[2] + l3 * c[2]
        sub = Z[i0:i1 + 1, j0:j1 + 1]
        upd = inside & ~(sub >= z)
        sub[upd] = z[upd]
    return Z


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("street", type=Path)
    ap.add_argument("--map", type=Path, default=None)
    ap.add_argument("--step", type=float, default=0.1)
    ap.add_argument("--box", type=float, nargs=4, default=None)
    ap.add_argument("--png", type=Path, default=None)
    a = ap.parse_args()
    from pxr import Usd, UsdGeom

    tol = float(np.load(a.map or a.street.resolve().parents[2] / "map_points.npz")["voxel_size"])
    st = Usd.Stage.Open(str(a.street))
    base = f"/{st.GetDefaultPrim().GetName()}/ground/street"
    # the colliders are built from the low level: select it
    st.GetPrimAtPath(base).GetVariantSets().GetVariantSet("lod").SetVariantSelection("low")
    xc = UsdGeom.XformCache()
    low = st.GetPrimAtPath(f"{base}/low/visual")
    ground = [triangles(p, xc) for p in low.GetChildren() if p.IsA(UsdGeom.Mesh) and not any(o in p.GetName() for o in OVERLAYS)]
    ground = np.concatenate([g for g in ground if len(g)])
    cols = np.concatenate([collider_tops(p, xc) for p in st.GetPrimAtPath(f"{base}/collision").GetChildren() if p.IsA(UsdGeom.Mesh)])
    if a.box:
        x0, y0, x1, y1 = a.box
    else:
        (x0, y0), (x1, y1) = ground[:, :, :2].reshape(-1, 2).min(0), ground[:, :, :2].reshape(-1, 2).max(0)
    keep = lambda T: T[(T[:, :, 0].max(1) >= x0) & (T[:, :, 0].min(1) <= x1) & (T[:, :, 1].max(1) >= y0) & (T[:, :, 1].min(1) <= y1)]
    ground, cols = keep(ground), keep(cols)
    shape = (int((x1 - x0) / a.step) + 1, int((y1 - y0) / a.step) + 1)
    G, C = raster(ground, x0, y0, a.step, shape), raster(cols, x0, y0, a.step, shape)
    drawn = ~np.isnan(G)
    gap = drawn & np.isnan(C)
    under = drawn & ~gap & (C < G - tol)
    # a drop between neighbouring samples of the colliders that the drawn ground does not make
    step_c = np.zeros(shape)
    step_g = np.zeros(shape)
    for di, dj in ((1, 0), (0, 1)):
        dc = np.abs(C[di:, dj:] - C[:shape[0] - di, :shape[1] - dj])
        dg = np.abs(G[di:, dj:] - G[:shape[0] - di, :shape[1] - dj])
        step_c[:shape[0] - di, :shape[1] - dj] = np.fmax(step_c[:shape[0] - di, :shape[1] - dj], np.nan_to_num(dc))
        step_g[:shape[0] - di, :shape[1] - dj] = np.fmax(step_g[:shape[0] - di, :shape[1] - dj], np.nan_to_num(dg))
    jump = drawn & ~gap & (step_c > step_g + tol)
    sag = np.nan_to_num(G - C, nan=0.0)[drawn & ~gap]
    print(f"{drawn.sum()} samples of drawn ground every {a.step} m: {gap.sum()} gap(s) (no collider), "
          f"{under.sum()} under the ground by more than {tol:.3f} m (max sag {sag.max() if len(sag) else 0:.3f} m), "
          f"{jump.sum()} with a step to a neighbour the ground does not have")
    if a.png:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        img = np.zeros(shape + (3,))
        img[drawn] = (0.85, 0.85, 0.85)
        img[under | jump] = (1, 0.6, 0)
        img[gap] = (1, 0, 0)
        plt.figure(figsize=(12, 12))
        plt.imshow(img.transpose(1, 0, 2), origin="lower", extent=(x0, x1, y0, y1))
        plt.title("ground colliders vs drawn ground: red = no collider, orange = sag or step")
        plt.savefig(a.png, dpi=100)
    sys.exit(1 if gap.any() or under.any() or jump.any() else 0)


if __name__ == "__main__":
    main()
