"""The ground from straight above, at every detail level: what a camera looking down sees first at each point of the
walkable and road area the lidar measured (ground_surface.expected_ground: road and sidewalk), rasterized on the CPU
from the composed scene's meshes (no render, no GPU). Fails when, over a patch of `--min-area` m2 or more:
  uncovered   nothing is drawn there (no ground, no wall over it);
  base        the layout's own ground shows (its kit pieces or its fill: the street layer turns them off at every
              level, so seeing one means a piece of old per-slab floor or the asphalt bed under it is in view);
  z_fight     the top face and a face of another prim lie within --fight m of each other (the depth buffer cannot
              tell them apart: they flicker).
Exit code 1 when any level fails: scene_ws.py's `gen layout` refuses to publish then, and `validate` runs it.

    PY ground_cover_check.py SIM_LIVE [--layout DIR] [--street FILE] [--levels low medium high] [--out PREFIX]

--layout: a layout dir (layout.usda + pieces.json) to use in place of the live one; --street: a street layer
(street_builder.py's output) in place of the live one. Writes PREFIX.json and PREFIX_<level>.png (red uncovered,
magenta base, yellow z_fight, over the top surface's height).
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
from ground_surface import expected_ground  # noqa: E402

ROOT = "dimpi5_loop"
PX = 0.1  # m per pixel: a seam or a 10 cm gap between two pieces shows
SCOPES = ("ground", "markings", "decals")  # what lies on the ground; walls (ground/laid/walls) cover it


def compose(sim: Path, layout: Path | None, street: Path | None, tmp: Path) -> Path:
    """A root with the live scene's sublayers, the layout and street layers swapped for the given ones."""
    live = sim / "live"
    text = (live / "scene.usda").read_text()
    subs = text[text.index("subLayers"):].split("@")[1::2]
    out = []
    for s in subs:
        if s == "layers/layout.usda" and layout is not None:
            f = tmp / "layout_layer.usda"
            f.write_text(f'#usda 1.0\n(\n    defaultPrim = "{ROOT}"\n)\nover "{ROOT}"\n{{\n    over "ground"\n    {{\n'
                         f'        def Xform "laid" (\n            prepend references = @{layout.resolve() / "layout.usda"}@\n        )\n        {{\n        }}\n    }}\n}}\n')
            out.append(str(f))
        elif s == "layers/street.usda" and street is not None:
            out.append(str(street.resolve()))
        elif s.startswith(("layers/zones/", "layers/placement/", "layers/looks/")) or s in ("layers/sky.usda", "layers/look.usda", "layers/traffic.usda"):
            continue  # objects, looks and the sky are not ground
        else:
            out.append(str(live / s))
    if street is not None and "layers/street.usda" not in subs:
        out.insert(0, str(street.resolve()))
    root = tmp / "root.usda"
    root.write_text(f'#usda 1.0\n(\n    defaultPrim = "{ROOT}"\n    metersPerUnit = 1\n    upAxis = "Z"\n    subLayers = [\n'
                    + ",\n".join(f"        @{p}@" for p in out) + "\n    ]\n)\n")
    return root


def triangles(root: Path, level: str):
    """Every visible mesh triangle under SCOPES at this level: (n, 3, 3) world points, the prim index of each, the
    prim paths, and which prims are walls."""
    from pxr import Sdf, Usd, UsdGeom

    stage = Usd.Stage.Open(str(root), Usd.Stage.LoadAll)
    sess = stage.GetSessionLayer()
    with Usd.EditContext(stage, sess):
        for p in (f"/{ROOT}/ground/street", f"/{ROOT}/ground/laid"):
            prim = stage.GetPrimAtPath(p)
            if prim and prim.GetVariantSets().HasVariantSet("lod"):
                prim.GetVariantSets().GetVariantSet("lod").SetVariantSelection(level)
    cache = UsdGeom.XformCache()
    tris, owner, paths = [], [], []
    for scope in SCOPES:
        top = stage.GetPrimAtPath(f"/{ROOT}/{scope}")
        if not top:
            continue
        for p in Usd.PrimRange(top, Usd.TraverseInstanceProxies()):
            if not p.IsA(UsdGeom.Mesh):
                continue
            im = UsdGeom.Imageable(p)
            if im.ComputeVisibility() == UsdGeom.Tokens.invisible or im.ComputePurpose() not in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render):
                continue
            path = str(p.GetPath())
            if "/collision" in path:
                continue
            mesh = UsdGeom.Mesh(p)
            pts = np.asarray(mesh.GetPointsAttr().Get() or [], float)
            if not len(pts):
                continue
            op = p.GetAttribute("primvars:displayOpacity")
            if op and op.Get() is not None and len(op.Get()) and max(op.Get()) == 0:
                continue
            M = np.asarray(cache.GetLocalToWorldTransform(p), float)
            pts = pts @ M[:3, :3] + M[3, :3]
            counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), int)
            idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), int)
            starts = np.r_[0, np.cumsum(counts)[:-1]]
            k = len(paths)
            paths.append(path)
            for c in np.unique(counts):
                sel = starts[counts == c]
                for j in range(1, c - 1):
                    t = np.stack([pts[idx[sel]], pts[idx[sel + j]], pts[idx[sel + j + 1]]], 1)
                    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
                    up = n[:, 2] > 0.2 * np.linalg.norm(n, axis=1)  # faces seen from above
                    tris.append(t[up])
                    owner.append(np.full(up.sum(), k))
    T = np.concatenate(tris) if tris else np.zeros((0, 3, 3))
    return T, np.concatenate(owner) if owner else np.zeros(0, int), paths


def rasterize(T, owner, origin, shape):
    """Per pixel: the top z and its prim, and whether a face of another prim lies within `fight` under it (returned
    as the second-highest z among other prims)."""
    H = np.full(shape, -np.inf)
    O = np.full(shape, -1)
    samples = []
    # triangles grouped by their pixel box size, so each group runs as one array
    lo = np.floor((T[:, :, :2].min(1) - origin) / PX).astype(int)
    hi = np.floor((T[:, :, :2].max(1) - origin) / PX).astype(int)
    size = np.maximum(hi - lo + 1, 1)
    key = np.ceil(np.log2(size.max(1))).astype(int)
    for kk in np.unique(key):
        ids = np.nonzero(key == kk)[0]
        w = int(2 ** kk)
        for chunk in np.array_split(ids, max(1, len(ids) * w * w // 4_000_000 + 1)):
            if not len(chunk):
                continue
            gx, gy = np.meshgrid(np.arange(w), np.arange(w), indexing="ij")
            I = lo[chunk, 0][:, None] + gx.ravel()[None]
            J = lo[chunk, 1][:, None] + gy.ravel()[None]
            X = origin[0] + (I + 0.5) * PX
            Y = origin[1] + (J + 0.5) * PX
            a, b, c = T[chunk, 0][:, None], T[chunk, 1][:, None], T[chunk, 2][:, None]
            v0x, v0y = b[..., 0] - a[..., 0], b[..., 1] - a[..., 1]
            v1x, v1y = c[..., 0] - a[..., 0], c[..., 1] - a[..., 1]
            v2x, v2y = X - a[..., 0], Y - a[..., 1]
            den = v0x * v1y - v1x * v0y
            den = np.where(np.abs(den) < 1e-12, 1e-12, den)
            u = (v2x * v1y - v1x * v2y) / den
            v = (v0x * v2y - v2x * v0y) / den
            ok = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (I >= 0) & (J >= 0) & (I < shape[0]) & (J < shape[1])
            Z = a[..., 2] + u * (b[..., 2] - a[..., 2]) + v * (c[..., 2] - a[..., 2])
            ii, jj, zz = I[ok], J[ok], Z[ok]
            oo = np.broadcast_to(owner[chunk][:, None], ok.shape)[ok]
            samples.append((ii, jj, zz, oo))
            np.maximum.at(H, (ii, jj), zz)
    # the top prim per pixel, then the highest face of any other prim
    S = [np.concatenate(x) for x in zip(*samples)] if samples else [np.zeros(0, int)] * 4
    ii, jj, zz, oo = S
    top = zz >= H[ii, jj] - 1e-9
    O[ii[top], jj[top]] = oo[top]
    H2 = np.full(shape, -np.inf)
    other = O[ii, jj] != oo
    np.maximum.at(H2, (ii[other], jj[other]), zz[other])
    return H, O, H2


def patches(mask, min_px):
    lab, n = ndimage.label(mask)
    if not n:
        return []
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    cents = ndimage.center_of_mass(mask, lab, range(1, n + 1))
    return [(int(s), c) for s, c in zip(sizes, cents) if s >= min_px]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sim_live", type=Path)
    ap.add_argument("--layout", type=Path)
    ap.add_argument("--street", type=Path)
    ap.add_argument("--levels", nargs="+", default=["low", "medium", "high"])
    ap.add_argument("--min-area", type=float, default=0.5, help="m2: a patch this big fails")
    ap.add_argument("--fight", type=float, default=0.003, help="m: two faces closer than this flicker")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    sim = a.sim_live.resolve()
    out = a.out or sim / "verify" / "ground_cover_check"
    out.parent.mkdir(parents=True, exist_ok=True)
    exp, e_origin, e_cell = expected_ground(sim / "model")
    walk = exp > 0
    origin = np.asarray(e_origin, float)
    k = int(round(e_cell / PX))
    want = np.kron(walk, np.ones((k, k), bool))
    min_px = int(np.ceil(a.min_area / PX ** 2))
    report = {"how": __doc__.split("\n\n")[0], "levels": {}}
    failed = False
    with tempfile.TemporaryDirectory() as tmp:
        root = compose(sim, a.layout, a.street, Path(tmp))
        for level in a.levels:
            T, owner, paths = triangles(root, level)
            H, O, H2 = rasterize(T, owner, origin, want.shape)
            is_wall = np.array(["/laid/walls/" in p or "/walls/" in p for p in paths] + [False], bool)
            is_base = np.array([("/ground/laid/ground/" in p or "/ground/laid/fill/" in p) for p in paths] + [False], bool)
            drawn = O >= 0
            uncovered = want & ~drawn
            base = want & drawn & is_base[O]
            fight = want & drawn & ~is_wall[O] & np.isfinite(H2) & (H - H2 < a.fight)
            lv = {"triangles": int(len(T)), "prims": len(paths), "walkable_m2": round(float(want.sum()) * PX * PX, 1)}
            for name, m in (("uncovered", uncovered), ("base", base), ("z_fight", fight)):
                ps = patches(m, min_px)
                lv[name] = {"m2": round(float(m.sum()) * PX * PX, 2), "patches": [{"xy": [round(origin[0] + (c[0] + 0.5) * PX, 1), round(origin[1] + (c[1] + 0.5) * PX, 1)],
                                                                                    "m2": round(s * PX * PX, 2)} for s, c in sorted(ps, key=lambda q: -q[0])[:40]]}
                if name == "z_fight" and ps:
                    pr = {}
                    for s, c in ps:
                        i, j = int(c[0]), int(c[1])
                        pr[paths[O[i, j]]] = pr.get(paths[O[i, j]], 0) + 1
                    lv[name]["top_prims"] = dict(sorted(pr.items(), key=lambda q: -q[1])[:10])
                if ps:
                    failed = True
            report["levels"][level] = lv
            print(f"{level}: {len(T)} upward triangles; walkable {lv['walkable_m2']} m2; uncovered {lv['uncovered']['m2']} m2 ({len(lv['uncovered']['patches'])} patches >= {a.min_area} m2), "
                  f"base {lv['base']['m2']} m2 ({len(lv['base']['patches'])}), z-fight {lv['z_fight']['m2']} m2 ({len(lv['z_fight']['patches'])})")
            try:
                import cv2

                z = np.where(np.isfinite(H) & drawn, H, np.nan)
                lo_, hi_ = np.nanpercentile(z, [2, 98]) if np.isfinite(z).any() else (0, 1)
                g = np.clip((np.nan_to_num(z, nan=lo_) - lo_) / max(hi_ - lo_, 1e-6), 0, 1)
                img = np.stack([g * 200 + 30] * 3, -1)
                img[~drawn] = (0, 0, 0)
                img[uncovered] = (0, 0, 255)
                img[base] = (255, 0, 255)
                img[fight] = (0, 255, 255)
                cv2.imwrite(str(out.parent / f"{out.name}_{level}.png"), np.flipud(np.transpose(img, (1, 0, 2))).astype(np.uint8))
            except Exception as e:  # the picture is a convenience; the numbers are the check
                print(f"(no picture: {e})")
    report["passed"] = not failed
    out.with_suffix(".json").write_text(json.dumps(report, indent=1))
    print(f"{'PASS' if not failed else 'FAIL'}: {out.with_suffix('.json')}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
