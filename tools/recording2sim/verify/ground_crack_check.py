"""Cracks in the street layer's drawn ground: samples from above every --step m that no ground triangle covers while
covered ground closes around them within --width m (a sliver between two pieces that lets what is under the street,
or a light, show through). Each level of detail is checked; overlays (paint, joints, wells, covers) are not ground.

usage: ground_crack_check.py STREET.usda [--level high] [--step 0.02] [--width 0.1] [--box X0 Y0 X1 Y1] [--png OUT]
       [--pieces]
exit 1 when any crack.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from ground_collision_check import OVERLAYS, raster, triangles  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("street", type=Path)
    ap.add_argument("--level", default="high")
    ap.add_argument("--step", type=float, default=0.02)
    ap.add_argument("--width", type=float, default=0.1)
    ap.add_argument("--box", type=float, nargs=4, default=None)
    ap.add_argument("--png", type=Path, default=None)
    ap.add_argument("--pieces", action="store_true", help="name the pieces on each side of every crack")
    a = ap.parse_args()
    from pxr import Usd, UsdGeom
    from scipy import ndimage

    st = Usd.Stage.Open(str(a.street))
    base = f"/{st.GetDefaultPrim().GetName()}/ground/street"
    st.GetPrimAtPath(base).GetVariantSets().GetVariantSet("lod").SetVariantSelection(a.level)
    xc = UsdGeom.XformCache()
    meshes = [p for p in st.GetPrimAtPath(f"{base}/{a.level}/visual").GetChildren() if p.IsA(UsdGeom.Mesh) and not any(o in p.GetName() for o in OVERLAYS)]
    pieces = [(p.GetName(), triangles(p, xc)) for p in meshes]
    pieces = [(n, t) for n, t in pieces if len(t)]
    allt = np.concatenate([t for _, t in pieces])
    if a.box:
        x0, y0, x1, y1 = a.box
    else:
        (x0, y0), (x1, y1) = allt[:, :, :2].reshape(-1, 2).min(0), allt[:, :, :2].reshape(-1, 2).max(0)
    shape = (int((x1 - x0) / a.step) + 1, int((y1 - y0) / a.step) + 1)
    keep = lambda T: T[(T[:, :, 0].max(1) >= x0) & (T[:, :, 0].min(1) <= x1) & (T[:, :, 1].max(1) >= y0) & (T[:, :, 1].min(1) <= y1)]
    owner = np.full(shape, -1)
    for k, (_, t) in enumerate(pieces):
        Z = raster(keep(t), x0, y0, a.step, shape)
        owner[~np.isnan(Z) & (owner < 0)] = k
    drawn = owner >= 0
    r = max(1, int(round(a.width / a.step / 2)))
    closed = ndimage.binary_closing(drawn, structure=np.ones((2 * r + 1, 2 * r + 1)), border_value=0)
    crack = closed & ~drawn
    labels, n = ndimage.label(crack, structure=np.ones((3, 3)))
    sizes = ndimage.sum(crack, labels, range(1, n + 1)) if n else np.zeros(0)
    print(f"{a.level}: {drawn.sum()} samples of drawn ground every {a.step} m, {crack.sum()} in {n} crack(s) narrower than {a.width} m")
    if n and a.pieces:
        grown = ndimage.grey_dilation(np.where(drawn, owner, -1), size=(2 * r + 3, 2 * r + 3))
        pairs: dict[tuple, int] = {}
        for lab, s in enumerate(sizes, 1):
            ys, xs = np.nonzero(labels == lab)
            near = set()
            for i, j in zip(ys, xs):
                lo_i, lo_j = max(i - r - 1, 0), max(j - r - 1, 0)
                near |= set(np.unique(owner[lo_i:i + r + 2, lo_j:j + r + 2])) - {-1}
            key = tuple(sorted(pieces[k][0] for k in near))
            pairs[key] = pairs.get(key, 0) + int(s)
        del grown
        for key, s in sorted(pairs.items(), key=lambda kv: -kv[1])[:20]:
            print(f"  {s:7d} samples between {' / '.join(key) or '(one piece)'}")
        big = np.argsort(-sizes)[:10]
        for lab in big + 1:
            ys, xs = np.nonzero(labels == lab)
            print(f"  crack at ({x0 + ys.mean() * a.step:.2f}, {y0 + xs.mean() * a.step:.2f}) {len(ys)} samples")
    if a.png:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        img = np.zeros(shape + (3,))
        img[drawn] = (0.85, 0.85, 0.85)
        img[ndimage.binary_dilation(crack, iterations=8)] = (1, 0, 0)
        plt.figure(figsize=(14, 14))
        plt.imshow(img.transpose(1, 0, 2), origin="lower", extent=(x0, x1, y0, y1))
        plt.title(f"drawn ground ({a.level}): red = crack narrower than {a.width} m")
        plt.savefig(a.png, dpi=120)
    sys.exit(1 if n else 0)


if __name__ == "__main__":
    main()
