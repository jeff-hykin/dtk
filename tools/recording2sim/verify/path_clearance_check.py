"""Things standing in the paths traffic takes: each object of --class (or every thing) whose footprint reaches into a
lane of --agents (vehicle lanes by default; pedestrian for walkways) in the traffic layer.

A lane's path is its centerline widened by half its width plus its wander on each side (the room its agents use); an
object's footprint is its collision hull's tightest upright box seen from above (unclip_objects.py's). --only names the
objects to check (a layer of overs, such as unclip_objects.py --out, or a comma list). --moved takes an
unclip_objects.py --report and checks only the objects it slid, listing those the slide put into a path (not in it
before, at their footprint less the slide).

usage: path_clearance_check.py SCENE.usda [--class car] [--agents vehicle] [--only fit.usda|obj0218,obj0220]
       [--moved fit.json] [--margin 0.0] [--json out.json] [--pictures DIR]
exit 1 when any object stands in a path.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
from unclip_objects import box_of_points, class_of  # noqa: E402


def only_names(spec: str | None) -> set[str] | None:
    """The object names --only gives: the overs under <root>/things in a layer, or a comma list."""
    if not spec:
        return None
    if Path(spec).exists():
        from pxr import Sdf

        layer = Sdf.Layer.FindOrOpen(spec)
        names = set()
        for root in layer.rootPrims:
            things = root.nameChildren.get("things")
            if things is not None:
                names |= {c.name for c in things.nameChildren}
        return names
    return {s.strip() for s in spec.split(",") if s.strip()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene", type=Path)
    ap.add_argument("--class", dest="cls", default=None, help="only objects of this class (semantic label or <class>_obj name); every thing when not given")
    ap.add_argument("--agents", default="vehicle", help="the lanes whose dimos:traffic:agents is this (vehicle, pedestrian)")
    ap.add_argument("--only", default=None, help="check only these objects: a layer of overs (unclip_objects.py --out) or names, comma separated")
    ap.add_argument("--moved", type=Path, default=None, help="an unclip_objects.py --report: only the objects it slid, and only when the slide put them in a path")
    ap.add_argument("--margin", type=float, default=0.0, help="m of room kept clear beyond each lane's path")
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--pictures", type=Path, default=None)
    args = ap.parse_args()

    from pxr import Usd, UsdGeom
    from shapely.geometry import LineString, Polygon

    stage = Usd.Stage.Open(str(args.scene))
    root = stage.GetDefaultPrim()
    xc = UsdGeom.XformCache(Usd.TimeCode.Default())
    wanted = only_names(args.only)
    slid = {}
    if args.moved:
        slid = {r["object"]: np.asarray(r["slid"], float) for r in json.loads(args.moved.read_text()) if r.get("slid_m")}
        wanted = set(slid) if wanted is None else wanted & set(slid)

    lanes = []
    top = stage.GetPrimAtPath(root.GetPath().AppendPath("traffic/lanes"))
    for lane in top.GetChildren() if top else []:
        agents = lane.GetAttribute("dimos:traffic:agents").Get()
        if agents is not None and args.agents not in str(agents):
            continue
        line = np.asarray(lane.GetAttribute("dimos:traffic:centerline").Get() or [], float)
        if len(line) < 2:
            continue
        widths = np.asarray(lane.GetAttribute("dimos:traffic:width").Get() or [3.0], float)
        wander = float(lane.GetAttribute("dimos:traffic:wander").Get() or 0.0)
        half = float(np.median(widths)) / 2 + wander + args.margin
        lanes.append((lane.GetName(), LineString(line[:, :2]).buffer(half, cap_style="flat"), line))
    print(f"{len(lanes)} {args.agents} lanes")

    hits = []
    things = root.GetChild("things")
    checked = 0
    for thing in things.GetChildren():
        name = thing.GetName()
        if wanted is not None and name not in wanted and ("obj" + name.split("_obj")[-1]) not in wanted:
            continue
        if args.cls and (class_of(thing) or name.split("_obj")[0]) != args.cls:
            continue
        pts = []
        for q in Usd.PrimRange(thing, Usd.TraverseInstanceProxies()):
            if q.IsA(UsdGeom.Mesh) and "/collision/" in str(q.GetPath()):
                p = np.asarray(UsdGeom.Mesh(q).GetPointsAttr().Get() or [], float)
                if len(p):
                    M = np.asarray(xc.GetLocalToWorldTransform(q), float)
                    pts.append(p @ M[:3, :3] + M[3, :3])
        if not pts:
            continue
        checked += 1
        c, a, h = box_of_points(np.vstack(pts))
        corners = [c[:2] + a[0][:2] * h[0] * u + a[1][:2] * h[1] * v for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        foot = Polygon(corners)
        was = Polygon([q - slid[name] for q in corners]) if name in slid else None
        for lane_name, path, _ in lanes:
            inside = foot.intersection(path)
            if inside.area > 1e-4 and (was is None or was.intersection(path).area <= 1e-4):
                hits.append({"object": name, "lane": lane_name, "area_m2": round(inside.area, 3), "share_of_footprint": round(inside.area / foot.area, 3), "footprint": [list(map(float, p)) for p in corners]})
    print(f"{checked} objects checked, {len({h['object'] for h in hits})} in a {args.agents} path")
    for h in hits:
        print(f"  {h['object']} in {h['lane']}: {h['area_m2']} m2 ({h['share_of_footprint']:.0%} of its footprint)")
    if args.json:
        args.json.write_text(json.dumps(hits, indent=1))
    if args.pictures and hits:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        args.pictures.mkdir(parents=True, exist_ok=True)
        for h in hits:
            f = np.array(h["footprint"] + h["footprint"][:1])
            cx, cy = f[:-1].mean(axis=0)
            fig, ax = plt.subplots(figsize=(5, 5))
            for lane_name, path, line in lanes:
                if path.distance(Polygon(h["footprint"])) < 15:
                    xs, ys = path.exterior.xy
                    ax.fill(xs, ys, color="tab:blue", alpha=0.2 if lane_name != h["lane"] else 0.45)
                    ax.plot(line[:, 0], line[:, 1], color="tab:blue", lw=0.8, ls="--")
            ax.plot(f[:, 0], f[:, 1], color="red", lw=2)
            ax.set_aspect("equal")
            ax.set_xlim(cx - 12, cx + 12)
            ax.set_ylim(cy - 12, cy + 12)
            ax.set_title(f"{h['object']} in {h['lane']}: {h['share_of_footprint']:.0%}")
            fig.savefig(args.pictures / f"{h['object']}_{h['lane']}.png", dpi=80, bbox_inches="tight")
            plt.close(fig)
    sys.exit(1 if hits else 0)


if __name__ == "__main__":
    main()
