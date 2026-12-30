"""Objects of one class (cars, say) pushed out of the walls they clip, toward the street, then set on the ground.

An object (a child of <root>/things whose semantic class, `semantics:labels:class`, or name, `<class>_obj...`, is
CLASS) clips a wall when its collision hull's box (the tightest box around the hull, upright, turned as the object is)
overlaps a wall's collider box (buildings/collision, ground/laid/walls/*/collider, ground/laid/collision). A clipping
object moves straight out of the wall it clips most (across the wall), to the street's side (where the ground a few
meters out is the road, else where there is ground), until it clips no wall and no other object (the other side when
that side never frees it); then every object of the class (or only those moved, --fit moved) is set on the ground under it:
tilted to the ground under its footprint's corners where that ground is one plane (its wheels'; not across a curb; at
most --max-tilt degrees, from --settle-tilt), then raised or lowered until the lowest of its hull's lowest points (a
car's tyres) touches the ground under it, only when it floats or sinks more than --settle.

Writes a layer of overrides (an `xformOp:transform:fit` on each changed object, in the world frame, its pose as it was
times the fit) to sublayer over the stage, a JSON report, and a top-down picture of each moved object before (red)
and after (green) among the wall boxes (grey). The stage itself is not changed.

usage: unclip_objects.py SCENE.usda [--class car] [--out fit.usda] [--report fit.json] [--pictures DIR]
       [--max-shift 8] [--step 0.05] [--max-tilt 10] [--fit all|moved] [--tolerance 0.02] [--settle 0.03]
exit 1 when an object could not be freed within --max-shift.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "verify"))
from ground_collision_check import OVERLAYS, triangles  # noqa: E402

WALL_ROOTS = ("buildings/collision", "ground/laid/walls", "ground/laid/collision")
GROUND_ROOTS = ("ground/street", "ground/dock")
ROAD_NAMES = ("asphalt", "road", "lane")


def box_of_points(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The tightest upright box around points: its center, its axes (rows: across the ground, across, up) and half
    extents, the horizontal turn the one of least footprint area (over the hull's edge directions)."""
    from scipy.spatial import ConvexHull

    xy = points[:, :2]
    try:
        hull = xy[ConvexHull(xy).vertices]
    except Exception:
        hull = xy
    best = None
    edges = np.diff(np.vstack([hull, hull[:1]]), axis=0)
    for e in edges:
        n = np.linalg.norm(e)
        if n < 1e-9:
            continue
        u = e / n
        v = np.array([-u[1], u[0]])
        a, b = hull @ u, hull @ v
        area = (a.max() - a.min()) * (b.max() - b.min())
        if best is None or area < best[0]:
            best = (area, u, v, (a.min() + a.max()) / 2, (b.min() + b.max()) / 2, (a.max() - a.min()) / 2, (b.max() - b.min()) / 2)
    if best is None:
        best = (0.0, np.array([1.0, 0.0]), np.array([0.0, 1.0]), xy[:, 0].mean(), xy[:, 1].mean(), 0.0, 0.0)
    _, u, v, ca, cb, ha, hb = best
    z0, z1 = points[:, 2].min(), points[:, 2].max()
    center = np.array([*(u * ca + v * cb), (z0 + z1) / 2])
    axes = np.array([[u[0], u[1], 0.0], [v[0], v[1], 0.0], [0.0, 0.0, 1.0]])
    return center, axes, np.array([ha, hb, (z1 - z0) / 2])


def boxes_overlap(c: np.ndarray, a: np.ndarray, h: np.ndarray, C: np.ndarray, A: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Whether box (c, a, h) overlaps each of boxes (C [n,3], A [n,3,3] rows, H [n,3]): the separating axis test over
    the 15 axes (each box's 3, and their 9 cross products)."""
    n = len(C)
    if n == 0:
        return np.zeros(0, bool)
    t = C - c
    axes = [np.broadcast_to(a[i], (n, 3)) for i in range(3)] + [A[:, j] for j in range(3)]
    axes += [np.cross(np.broadcast_to(a[i], (n, 3)), A[:, j]) for i in range(3) for j in range(3)]
    separated = np.zeros(n, bool)
    for L in axes:
        norm = np.linalg.norm(L, axis=1)
        ok = norm > 1e-9
        Ln = np.where(ok[:, None], L / np.maximum(norm, 1e-12)[:, None], 0.0)
        ra = np.abs(Ln @ a.T) @ h
        rb = np.einsum("nj,nj->n", np.abs(np.einsum("nk,njk->nj", Ln, A)), H)
        separated |= ok & (np.abs(np.einsum("nk,nk->n", t, Ln)) > ra + rb)
    return ~separated


def collider_box(prim, xc):
    """A collider's world box: a Cube's (its size, times its transform), or a mesh's points' tightest box."""
    from pxr import UsdGeom

    M = np.asarray(xc.GetLocalToWorldTransform(prim), float)
    if prim.IsA(UsdGeom.Cube):
        s = (UsdGeom.Cube(prim).GetSizeAttr().Get() or 2.0) / 2
        rows = M[:3, :3] * s
        lengths = np.linalg.norm(rows, axis=1)
        return M[3, :3].copy(), rows / np.maximum(lengths, 1e-12)[:, None], lengths
    pts = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get() or [], float)
    if not len(pts):
        return None
    return box_of_points(pts @ M[:3, :3] + M[3, :3])


def class_of(prim) -> str | None:
    label = prim.GetAttribute("semantics:labels:class")
    if label and label.Get():
        return str(label.Get()[0])
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene", type=Path)
    ap.add_argument("--class", dest="cls", default="car")
    ap.add_argument("--out", type=Path, default=Path("fit.usda"))
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("--pictures", type=Path, default=None)
    ap.add_argument("--max-shift", type=float, default=8.0, help="m an object may slide along a wall")
    ap.add_argument("--step", type=float, default=0.05, help="m between the positions tried")
    ap.add_argument("--max-tilt", type=float, default=10.0, help="degrees an object may tilt to the ground")
    ap.add_argument("--fit", choices=("all", "moved"), default="all", help="set every object of the class on the ground, or only those moved")
    ap.add_argument("--tolerance", type=float, default=0.02, help="m of overlap that is not a clip")
    ap.add_argument("--settle", type=float, default=0.03, help="m an object must float or sink before it is moved to the ground")
    ap.add_argument("--settle-tilt", type=float, default=1.0, help="degrees the ground must slope before an object is tilted to it")
    args = ap.parse_args()

    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(args.scene))
    root = stage.GetDefaultPrim()
    xc = UsdGeom.XformCache(Usd.TimeCode.Default())
    things = root.GetChild("things")

    # Every thing's hull box (others block a slide too); the class's own are the ones moved.
    boxes, hulls, chosen = {}, {}, []
    for thing in things.GetChildren():
        pts = []
        for q in Usd.PrimRange(thing, Usd.TraverseInstanceProxies()):
            if q.IsA(UsdGeom.Mesh) and "/collision/" in str(q.GetPath()):
                p = np.asarray(UsdGeom.Mesh(q).GetPointsAttr().Get() or [], float)
                if len(p):
                    M = np.asarray(xc.GetLocalToWorldTransform(q), float)
                    pts.append(p @ M[:3, :3] + M[3, :3])
        if not pts:
            continue
        pts = np.vstack(pts)
        hulls[thing.GetName()] = pts
        boxes[thing.GetName()] = box_of_points(pts)
        name_class = thing.GetName().split("_obj")[0]
        if (class_of(thing) or name_class) == args.cls:
            chosen.append(thing.GetName())
    print(f"{len(chosen)} {args.cls} objects of {len(boxes)} things")

    # The walls' collider boxes (taller than 30 cm: ground slabs are not walls).
    walls = []
    for rel in WALL_ROOTS:
        top = stage.GetPrimAtPath(root.GetPath().AppendPath(rel))
        if not top:
            continue
        for q in Usd.PrimRange(top, Usd.TraverseInstanceProxies()):
            if q.IsA(UsdGeom.Cube) or (q.IsA(UsdGeom.Mesh) and "collision" in str(q.GetPath())):
                b = collider_box(q, xc)
                if b is not None and np.abs(b[1][:, 2]) @ b[2] > 0.3:
                    walls.append(b)
    WC = np.array([b[0] for b in walls])
    WA = np.array([b[1] for b in walls])
    WH = np.array([b[2] for b in walls])
    print(f"{len(walls)} wall boxes")

    # The drawn ground's triangles (the most detailed level, overlays left out), for the fit.
    ground, road = [], []
    for rel in GROUND_ROOTS:
        top = stage.GetPrimAtPath(root.GetPath().AppendPath(rel))
        if not top:
            continue
        for q in Usd.PrimRange(top, Usd.TraverseInstanceProxies()):
            path = str(q.GetPath())
            if q.IsA(UsdGeom.Mesh) and "/collision" not in path and not any(o in path for o in OVERLAYS) and "/low/" not in path and "/medium/" not in path:
                if UsdGeom.Imageable(q).ComputePurpose() in ("default", "render"):
                    t = triangles(q, xc)
                    if len(t):
                        ground.append(t)
                        road.append(np.full(len(t), any(k in path.lower() for k in ROAD_NAMES)))
    G = np.concatenate(ground) if ground else np.zeros((0, 3, 3))
    on_road = np.concatenate(road) if road else np.zeros(0, bool)
    Gmin, Gmax = G[:, :, :2].min(axis=1), G[:, :, :2].max(axis=1)
    print(f"{len(G)} ground triangles")

    def shrunk(box):
        c, a, h = box
        return c, a, np.maximum(h - args.tolerance, 0.0)

    def clipping(name, box) -> np.ndarray:
        c, a, h = shrunk(box)
        near = np.linalg.norm(WC[:, :2] - c[:2], axis=1) < np.linalg.norm(h) + np.linalg.norm(WH, axis=1) + 0.5
        hit = np.zeros(len(WC), bool)
        hit[near] = boxes_overlap(c, a, h, WC[near], WA[near], WH[near])
        return np.flatnonzero(hit)

    def blocked_by_others(name, box) -> bool:
        others = [k for k in boxes if k != name]
        c, a, h = shrunk(box)
        C = np.array([boxes[k][0] for k in others])
        near = np.linalg.norm(C[:, :2] - c[:2], axis=1) < 10.0
        if not near.any():
            return False
        sel = [others[i] for i in np.flatnonzero(near)]
        return bool(boxes_overlap(c, a, h, np.array([boxes[k][0] for k in sel]), np.array([boxes[k][1] for k in sel]), np.array([shrunk(boxes[k])[2] for k in sel])).any())

    def road_at(p: np.ndarray) -> bool:
        """Whether the drawn ground at p is the road (a mesh named as asphalt, road or lane)."""
        sel = np.flatnonzero((Gmin[:, 0] <= p[0]) & (Gmax[:, 0] >= p[0]) & (Gmin[:, 1] <= p[1]) & (Gmax[:, 1] >= p[1]))
        return bool(on_road[sel].any()) if len(sel) else False

    def ground_at(xy: np.ndarray, near_z: float) -> np.ndarray:
        """The drawn ground under each point nearest `near_z` in height (an object's bottom: not a roof or a ledge
        over it), within 1.5 m of it (NaN where none)."""
        out = np.full(len(xy), np.nan)
        for i, p in enumerate(xy):
            sel = np.flatnonzero((Gmin[:, 0] <= p[0]) & (Gmax[:, 0] >= p[0]) & (Gmin[:, 1] <= p[1]) & (Gmax[:, 1] >= p[1]))
            if not len(sel):
                continue
            T = G[sel]
            a, b, c = T[:, 0], T[:, 1], T[:, 2]
            v0, v1, v2 = b[:, :2] - a[:, :2], c[:, :2] - a[:, :2], p - a[:, :2]
            d = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
            ok = np.abs(d) > 1e-12
            s = np.where(ok, (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / np.where(ok, d, 1), -1)
            t = np.where(ok, (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / np.where(ok, d, 1), -1)
            inside = ok & (s >= -1e-6) & (t >= -1e-6) & (s + t <= 1 + 1e-6)
            if inside.any():
                z = (a[:, 2] + s * (b[:, 2] - a[:, 2]) + t * (c[:, 2] - a[:, 2]))[inside]
                k = np.argmin(np.abs(z - near_z))
                if abs(z[k] - near_z) <= 1.5:
                    out[i] = z[k]
        return out

    report, layer_entries, stuck = [], [], []
    for name in chosen:
        box0 = boxes[name]
        c0, a0, h0 = box0
        shift = np.zeros(3)
        hits = clipping(name, box0)
        entry = {"object": name, "clipped_walls": int(len(hits))}
        if len(hits):
            # Straight out of the wall it clips most (across its thinner horizontal side), toward the street.
            depths = []
            for i in hits:
                d = np.abs((c0 - WC[i]) @ WA[i].T) - WH[i]
                depths.append(-d.max())
            w = hits[int(np.argmax(depths))]
            horizontal = [j for j in range(3) if abs(WA[w][j][2]) < 0.5]
            j = min(horizontal, key=lambda k: WH[w][k]) if horizontal else 0
            away = np.array([WA[w][j][0], WA[w][j][1], 0.0])
            away /= max(np.linalg.norm(away), 1e-9)
            reach = float(np.linalg.norm(h0[:2])) + 2.0

            # The street's side: where the nearest road is (the road's triangles within 40 m), else where ground is.
            near_road = np.flatnonzero(on_road & (np.linalg.norm(G[:, :, :2].mean(axis=1) - c0[:2], axis=1) < 40.0))
            if len(near_road):
                centers = G[near_road][:, :, :2].mean(axis=1)
                nearest = centers[np.argmin(np.linalg.norm(centers - c0[:2], axis=1))]
                street = 1.0 if (nearest - c0[:2]) @ away[:2] >= 0 else -1.0
                entry["toward_road"] = True
            else:
                probe = lambda sign: c0[:2] + away[:2] * sign * reach
                street = max((1.0, -1.0), key=lambda sign: not np.isnan(ground_at(probe(sign)[None], c0[2] - h0[2])[0]))
                entry["toward_road"] = False
            signs = (street, -street)
            found = None
            for sign in signs:
                for k in range(1, int(args.max_shift / args.step) + 1):
                    d = away * sign * k * args.step
                    moved = (c0 + d, a0, h0)
                    if not len(clipping(name, moved)) and not blocked_by_others(name, moved):
                        found = d
                        break
                if found is not None:
                    break
            if found is None:
                stuck.append(name)
                entry["stuck"] = True
                entry["slid"] = [0.0, 0.0]
                report.append(entry)
                print(f"{name}: clips {len(hits)} wall boxes, no free spot within {args.max_shift} m along the wall")
                continue
            shift = found
            boxes[name] = (c0 + shift, a0, h0)
            entry["slid_m"] = round(float(np.linalg.norm(shift)), 3)
            entry["slid"] = [round(float(v), 3) for v in shift[:2]]
        if args.fit == "moved" and not len(hits):
            continue
        # Set on the ground by what it stands on: its hull's lowest points (a car's tyres), each over the ground under
        # it. Tilted only where that ground is one plane (within 3 cm: not across a curb) and by at most --max-tilt;
        # moved only when it floats or sinks more than --settle (a car already standing right stays as it is).
        c, a, h = boxes[name]
        pts0 = hulls[name] + shift
        low = pts0[pts0[:, 2] <= pts0[:, 2].min() + 0.1]
        pivot = np.array([c0[0], c0[1], c0[2] - h0[2]]) + shift
        R = np.eye(3)
        dz = 0.0
        if len(low) > 400:
            low = low[np.random.default_rng(0).choice(len(low), 400, replace=False)]
        z = ground_at(low[:, :2], float(low[:, 2].min()))
        okz = ~np.isnan(z)
        # The ground's slope under its four wheels (its footprint's corners, 40% in) and middle.
        feet = np.array([c[:2] + a[0][:2] * h[0] * u + a[1][:2] * h[1] * v for u, v in ((-0.6, -0.6), (0.6, -0.6), (0.6, 0.6), (-0.6, 0.6), (0.0, 0.0))])
        fz = ground_at(feet, float(low[:, 2].min()))
        okf = ~np.isnan(fz)
        if okz.sum() >= 1 and okf.sum() >= 4:
            Afit = np.c_[feet[okf], np.ones(okf.sum())]
            (ga, gb, gc), *_ = np.linalg.lstsq(Afit, fz[okf], rcond=None)
            residual = np.abs(Afit @ np.array([ga, gb, gc]) - fz[okf]).max()
            if residual <= 0.03:
                normal = np.array([-ga, -gb, 1.0])
                normal /= np.linalg.norm(normal)
                tilt = np.degrees(np.arccos(np.clip(normal[2], -1, 1)))
                if tilt > args.max_tilt:
                    k = np.sin(np.radians(args.max_tilt)) / np.sin(np.radians(tilt))
                    normal = np.array([normal[0] * k, normal[1] * k, 0.0])
                    normal[2] = np.sqrt(max(1 - normal[0] ** 2 - normal[1] ** 2, 0.0))
                axis = np.cross([0.0, 0.0, 1.0], normal)
                sn = np.linalg.norm(axis)
                # The object's own tilt now: as it was placed (its hull's box is upright), so the turn is the ground's.
                if sn > np.sin(np.radians(args.settle_tilt)):
                    axis /= sn
                    ang = np.arcsin(min(sn, 1.0))
                    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
                    R = np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K
            moved_low = (low[okz] - pivot) @ R.T + pivot
            gap = moved_low[:, 2] - z[okz]
            dz = -float(gap.min())
            if abs(dz) < args.settle and np.allclose(R, np.eye(3)):
                dz = 0.0
            entry["raised_m"] = round(dz, 3)
            entry["tilt_deg"] = round(float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1)))), 2)
            entry["ground_residual_m"] = round(float(residual), 3)
        else:
            entry["no_ground"] = True
        pivot = pivot - shift
        move = shift + np.array([0.0, 0.0, dz])
        if np.linalg.norm(move) < 1e-3 and np.allclose(R, np.eye(3)):
            continue
        # p' = R (p - pivot) + pivot + move, as USD's row-vector matrix.
        Mc = np.eye(4)
        Mc[:3, :3] = R
        Mc[:3, 3] = pivot + move - R @ pivot
        # In the parent's frame (the fit is in the world's), ahead of the object's own ops.
        P = np.asarray(xc.GetLocalToWorldTransform(things), float)
        fit = P @ Mc.T @ np.linalg.inv(P)
        own = list(UsdGeom.Xformable(things.GetChild(name)).GetXformOpOrderAttr().Get() or [])
        layer_entries.append((name, fit, own))
        report.append(entry)

    # The overrides, a layer to sublayer over the stage.
    def rows(M):
        return ", ".join("(" + ", ".join(f"{v:.9g}" for v in r) + ")" for r in M)

    body = "".join(
        f'        over "{n}"\n        {{\n            matrix4d xformOp:transform:fit = ( {rows(M)} )\n'
        f'            uniform token[] xformOpOrder = [{", ".join(json.dumps(o) for o in ["xformOp:transform:fit", *own])}]\n        }}\n\n'
        for n, M, own in layer_entries
    )
    args.out.write_text(
        f'#usda 1.0\n(\n    doc = "{args.cls} objects freed from walls and set on the ground (unclip_objects.py)"\n)\n\n'
        f'over "{root.GetName()}"\n{{\n    over "things"\n    {{\n{body}    }}\n}}\n'
    )
    moved = [e for e in report if e.get("slid_m") or e.get("stuck")]
    print(f"wrote {args.out}: {len(layer_entries)} objects changed, {len(moved) - len(stuck)} slid out of walls, {len(stuck)} stuck")
    if args.report:
        args.report.write_text(json.dumps(report, indent=1))
    if args.pictures and moved:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        args.pictures.mkdir(parents=True, exist_ok=True)

        def outline(c, a, h):
            corners = [c[:2] + a[0][:2] * h[0] * u + a[1][:2] * h[1] * v for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))]
            return np.array(corners)

        for e in moved:
            n = e["object"]
            c1, a1, h1 = boxes[n]
            c0 = c1 - np.array([*e["slid"], 0.0])
            fig, ax = plt.subplots(figsize=(5, 5))
            near = np.flatnonzero(np.linalg.norm(WC[:, :2] - c0[:2], axis=1) < 10)
            for i in near:
                o = outline(WC[i], WA[i], WH[i])
                ax.fill(o[:, 0], o[:, 1], color="0.6", alpha=0.6)
            for cc, col in ((c0, "red"), (c1, "green")):
                o = outline(cc, a1, h1)
                ax.plot(o[:, 0], o[:, 1], color=col, lw=2)
            ax.set_aspect("equal")
            ax.set_xlim(c0[0] - 8, c0[0] + 8)
            ax.set_ylim(c0[1] - 8, c0[1] + 8)
            ax.set_title(f"{n}: stuck" if e.get("stuck") else f"{n}: slid {e['slid_m']} m")
            fig.savefig(args.pictures / f"{n}.png", dpi=80, bbox_inches="tight")
            plt.close(fig)
    sys.exit(1 if stuck else 0)


if __name__ == "__main__":
    main()
