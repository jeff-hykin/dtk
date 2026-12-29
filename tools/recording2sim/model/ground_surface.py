"""The walkable ground as the scene will show it: the upward faces of the composed ground layers (the laid kit and its
leftovers, the dock's platforms, a terrain), so a thing stands on the surface that is drawn, not on the map's points or
another ground model. build_objects.py settles every standing object on it; recording2sim_verify's ground_contact.py
checks the same thing in an assembled scene.

    from ground_surface import GroundSurface
    g = GroundSurface.from_layers([model / "layout" / "layout.usda", model / "dock" / "dock.usda"])
    g.top(xy, below=z + 1.0)   # per point: the highest ground face under it lower than `below` (nan where none)
"""

from pathlib import Path

import numpy as np


class GroundSurface:
    def __init__(self, tris: np.ndarray, src=None):
        """tris: (n, 3, 3) world triangles, upward faces only; src: the prim path each came from."""
        self.T = tris
        self.src = src if src is not None else np.array([""] * len(tris), object)
        lo = np.floor(tris[:, :, :2].min(1)).astype(int)
        hi = np.floor(tris[:, :, :2].max(1)).astype(int)
        self.grid: dict = {}
        for i in range(len(tris)):
            for gx in range(lo[i, 0], hi[i, 0] + 1):
                for gy in range(lo[i, 1], hi[i, 1] + 1):
                    self.grid.setdefault((gx, gy), []).append(i)

    @classmethod
    def from_prims(cls, prims, skip=("/walls/",)):
        """Upward faces of every visible (default/render purpose) mesh under the prims, instances included."""
        from pxr import Usd, UsdGeom

        cache = UsdGeom.XformCache()
        out, src = [], []
        for prim in prims:
            for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
                if not p.IsA(UsdGeom.Mesh) or any(s in str(p.GetPath()) for s in skip):
                    continue
                im = UsdGeom.Imageable(p)
                if im.ComputeVisibility() == UsdGeom.Tokens.invisible or im.ComputePurpose() not in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render):
                    continue
                mesh = UsdGeom.Mesh(p)
                pts = np.asarray(mesh.GetPointsAttr().Get() or [], float)
                if not len(pts):
                    continue
                M = np.asarray(cache.GetLocalToWorldTransform(p), float)
                pts = pts @ M[:3, :3] + M[3, :3]
                counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), int)
                idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), int)
                starts = np.r_[0, np.cumsum(counts)[:-1]]
                for c in np.unique(counts):
                    sel = starts[counts == c]
                    for k in range(1, c - 1):
                        t = np.stack([pts[idx[sel]], pts[idx[sel + k]], pts[idx[sel + k + 1]]], 1)
                        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
                        keep = t[np.abs(n[:, 2]) > 0.2 * np.linalg.norm(n, axis=1)]
                        out.append(keep)
                        src += [str(p.GetPath())] * len(keep)
        return cls(np.concatenate(out) if out else np.zeros((0, 3, 3)), np.array(src, object))

    @classmethod
    def from_layers(cls, paths):
        """The ground of standalone layers (a layout.usda, a dock.usda): their default prims, composed on their own."""
        from pxr import Usd

        prims, stages = [], []
        for path in paths:
            if Path(path).exists():
                st = Usd.Stage.Open(str(path))
                stages.append(st)  # keep the stage alive while its prims are read
                prims.append(st.GetDefaultPrim())
        g = cls.from_prims(prims) if prims else cls(np.zeros((0, 3, 3)))
        return g

    def hits(self, x, y, with_src=False):
        """The z of every ground face under (x, y) (and the prims they came from)."""
        ids = self.grid.get((int(np.floor(x)), int(np.floor(y))), [])
        if not ids:
            return (np.zeros(0), np.zeros(0, object)) if with_src else np.zeros(0)
        t = self.T[ids]
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        v0, v1, v2 = b[:, :2] - a[:, :2], c[:, :2] - a[:, :2], np.array([x, y]) - a[:, :2]
        den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
        ok = np.abs(den) > 1e-12
        den = np.where(ok, den, 1)
        u = np.where(ok, (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den, -1)
        v = np.where(ok, (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den, -1)
        inside = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
        z = a[inside, 2] + u[inside] * (b[inside, 2] - a[inside, 2]) + v[inside] * (c[inside, 2] - a[inside, 2])
        return (z, self.src[np.asarray(ids)[inside]]) if with_src else z

    def top(self, xy, below=np.inf):
        """Per point, the highest ground face under it lower than `below` (a scalar or one per point); nan where none."""
        xy = np.atleast_2d(np.asarray(xy, float))
        below = np.broadcast_to(np.asarray(below, float), (len(xy),))
        out = np.full(len(xy), np.nan)
        for k, (x, y) in enumerate(xy):
            h = self.hits(x, y)
            h = h[h < below[k]]
            if len(h):
                out[k] = h.max()
        return out

    def top_where(self, xy, below, accept):
        """Like top(), over only the faces whose source prim path `accept(path)` takes (e.g. the road alone)."""
        xy = np.atleast_2d(np.asarray(xy, float))
        below = np.broadcast_to(np.asarray(below, float), (len(xy),))
        out = np.full(len(xy), np.nan)
        for k, (x, y) in enumerate(xy):
            z, src = self.hits(x, y, with_src=True)
            ok = (z < below[k]) & np.array([accept(str(p)) for p in src], bool) if len(z) else np.zeros(0, bool)
            if ok.any():
                out[k] = z[ok].max()
        return out

    def __len__(self):
        return len(self.T)


def road_accept(pieces_json):
    """accept(path) for the road alone: layout pieces of a road kind, the road fill (asphalt, concrete driveway), and
    any ground that is not the layout's (a dock, a terrain) is not road."""
    import json

    kinds = {}
    if Path(pieces_json).exists():
        for i, p in enumerate(json.loads(Path(pieces_json).read_text())["pieces"]):
            kinds[p.get("name", f"k{i:05d}")] = kinds[f"p{i:05d}"] = p["kind"]
    road_kinds = {"road_slab", "road_slab_concrete", "paint", "cover"}

    def accept(path):
        parts = path.split("/")
        for part in parts:
            if part in kinds:
                return kinds[part] in road_kinds
        return parts[-1] in ("asphalt", "curb") and ("/fill" in path or "/leftovers" in path)

    return accept


def sidewalk_accept(pieces_json):
    """accept(path) for the raised walkway: sidewalk slabs, curbs, sidewalk fill."""
    import json

    kinds = {}
    if Path(pieces_json).exists():
        for i, p in enumerate(json.loads(Path(pieces_json).read_text())["pieces"]):
            kinds[p.get("name", f"k{i:05d}")] = kinds[f"p{i:05d}"] = p["kind"]

    def accept(path):
        parts = path.split("/")
        for part in parts:
            if part in kinds:
                return kinds[part] in ("sidewalk_slab", "curb", "curb_rolled")
        return parts[-1] == "slab" and ("/fill" in path or "/leftovers" in path)

    return accept


def vehicle_contact(G, P, road, side, sink=0.01):
    """A vehicle's contact with the road, from its world points P (n x 3): its frame from its footprint (the long
    axis is the length), each of the four wheels its tyre's bottom (the lowest point in its quarter
    of the footprint) over the road alone (`road` accept: never a curb or sidewalk face) under
    it. Returns {wheels: [{xy, tyre, road, gap}], plane (z at the middle, rise per m along, across), pitch, roll (rad),
    settle_dz (the move that puts the plane's tyres `sink` m into the road), overlap_m (how far its footprint reaches
    over sidewalk or curb faces), push (the xy move out into the road that clears it)}."""
    base = P[:, 2].min()
    low = P[P[:, 2] < base + 0.6][:, :2]
    c = low.mean(0)
    _, _, vt = np.linalg.svd(low - c, full_matrices=False)
    u, v = vt[0], vt[1]
    loc = (P[:, :2] - c) @ np.c_[u, v]
    lo, hi = loc.min(0), loc.max(0)
    mid = (lo + hi) / 2
    c = c + mid @ np.array([u, v])
    half = (hi - lo) / 2
    wheels = []
    rel = loc - mid
    for su, sv in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        # the tyre: the lowest point in its quarter of the footprint (wheelbases differ: a fixed fraction of the length
        # missed a van's axles and read its body sill as the tyre, so the van sank 13 cm)
        q = (np.sign(rel[:, 0]) == su) & (np.sign(rel[:, 1]) == sv)
        if not q.any():
            continue
        k = np.flatnonzero(q)[np.argmin(P[q, 2])]
        w_xy, tyre, w_loc = P[k, :2], float(P[k, 2]), rel[k]
        rz = float(G.top_where(w_xy[None], tyre + 0.6, road)[0])
        wheels.append({"xy": w_xy.round(3).tolist(), "loc": w_loc.round(3).tolist(), "tyre": round(tyre, 3),
                       "road": None if np.isnan(rz) else round(rz, 3), "gap": None if np.isnan(rz) else round(tyre - rz, 3)})
    have = [w for w in wheels if w["road"] is not None]
    out = {"wheels": wheels, "center": c.round(3).tolist(), "axes": [u.round(4).tolist(), v.round(4).tolist()], "half": half.round(3).tolist()}
    if len(have) >= 3:
        A = np.c_[[w["loc"] for w in have], np.ones(len(have))]
        a, b, z0 = np.linalg.lstsq(A, [w["road"] for w in have], rcond=None)[0]
        out["plane"] = [round(float(z0), 3), round(float(a), 4), round(float(b), 4)]
        out["pitch"], out["roll"] = float(np.arctan(a)), float(np.arctan(b))
        # flat car (no tilt applied): the lowest-sitting tyre on its road, the rest no deeper than that
        out["settle_dz"] = round(float(max(w["road"] - w["tyre"] for w in have) - sink), 3)
    # sidewalk under the footprint (shrunk 5 cm): how far in across its width, and the move out
    gu, gv = np.meshgrid(np.linspace(-1, 1, 9) * (half[0] - 0.05), np.linspace(-1, 1, 7) * (half[1] - 0.05))
    samp = c + gu.ravel()[:, None] * u + gv.ravel()[:, None] * v
    on = np.array([not np.isnan(G.top_where(s_[None], base + 1.0, side)[0]) and
                   G.top_where(s_[None], base + 1.0, side)[0] >= np.nan_to_num(G.top_where(s_[None], base + 1.0, road)[0], nan=-9) for s_ in samp])
    out["overlap_m"], out["push"] = 0.0, [0.0, 0.0]
    if on.any():
        vv = gv.ravel()[on]
        if vv.mean() > 0:  # sidewalk on the +v side: move toward -v until its innermost reach is clear
            depth = half[1] - vv.min()
            push = -(depth + 0.1) * v
        else:
            depth = half[1] + vv.max()
            push = (depth + 0.1) * v
        out["overlap_m"], out["push"] = round(float(min(depth, 2 * half[1])), 3), push.round(3).tolist()
    return out


def expected_ground(model_dir, side_reach=6.0, street_reach=15.0, agree=0.75, min_votes=3):
    """What the lidar says the ground is, on ground_labels.py's grid: 1 road, 2 sidewalk, 0 not clear. Near a
    lidar-measured curb (ground/curbs.json) its side decides (the sidewalk side within `side_reach` m, the street side
    within 4 m, and on to `street_reach` where the rays do not clearly see sidewalk, measured square to the curb, not off its ends); elsewhere the camera rays' votes decide
    when `agree` of at least `min_votes` agree. Where the votes and a curb disagree, the curb wins.
    Returns (grid, origin_xy, cell)."""
    import json
    from scipy.spatial import cKDTree

    model_dir = Path(model_dir)
    L = np.load(model_dir / "ground" / "labels.npz")
    from scipy import ndimage

    origin, cell = L["origin_xy"].astype(float), float(L["cell"])
    # the rays' votes pooled over 1 m (one ray is a thin line across the grid), on the ground the lidar saw
    votes = np.stack([ndimage.uniform_filter(v.astype(float), 5) * 25 for v in L["votes"]])
    total = votes.sum(0)
    grid = np.zeros(total.shape, np.uint8)
    clear = total >= min_votes
    grid[clear & (votes[0] >= agree * total)] = 1
    grid[clear & (votes[1] >= agree * total)] = 2
    cj = model_dir / "ground" / "curbs.json"
    runs = [np.array(r, float) for r in json.loads(cj.read_text())["curbs"]] if cj.exists() else []
    runs = [r for r in runs if len(r) >= 2]
    if runs:
        gi, gj = np.mgrid[0:grid.shape[0], 0:grid.shape[1]]
        centers = origin + (np.c_[gi.ravel(), gj.ravel()] + 0.5) * cell
        # each run as segments: a cell's nearest segment, square to it (not past its ends), says which side it is on
        a = np.concatenate([r[:-1, :2] for r in runs])
        b = np.concatenate([r[1:, :2] for r in runs])
        inward = np.concatenate([(r[:-1, 4:6] + r[1:, 4:6]) / 2 for r in runs])
        mid = (a + b) / 2
        half = np.linalg.norm(b - a, axis=1).max() / 2
        tree = cKDTree(mid)
        best = np.full(len(centers), np.inf)
        side = np.zeros(len(centers))
        near_d, near_k = tree.query(centers, k=8, distance_upper_bound=street_reach + half)
        for col in range(near_k.shape[1]):
            k = near_k[:, col]
            ok = k < len(mid)
            kk = np.where(ok, k, 0)
            ab = b[kk] - a[kk]
            t = ((centers - a[kk]) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-9)
            square = ok & (t >= 0) & (t <= 1)
            foot = a[kk] + np.clip(t, 0, 1)[:, None] * ab
            d = np.linalg.norm(centers - foot, axis=1)
            take = square & (d < best)
            best[take] = d[take]
            side[take] = ((centers[take] - foot[take]) * inward[kk[take]]).sum(1)
        by_curb = np.zeros(len(centers), np.uint8)
        by_curb[(best < side_reach) & (side > 0)] = 2
        # the street side is road near the curb (4 m: a lane); further out only where the rays do not clearly see
        # sidewalk (the far side of a street whose far curb was not measured)
        far_sw = grid.ravel() == 2
        by_curb[(side <= 0) & ((best < 4.0) | ((best < street_reach) & ~far_sw))] = 1
        by_curb = by_curb.reshape(grid.shape)
        grid = np.where(by_curb > 0, by_curb, grid)
    grid[L["labels"] == 0] = 0  # only the ground the lidar saw
    return grid, origin, cell
