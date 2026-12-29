"""Rough constraints stated by looking at the photos (model/relations.jsonl), measured against the built scene and used
to nudge placements so the scene makes sense: the dock's top is level (or parallel to the ceiling over it when the map
is tilted there), the roll-up's sill is on the dock, the stairs' top meets the dock and its side is against the dock's
face, a parked car is parallel to its curb.

One relation per line: {"a": id, "rel": ..., "b": id, "why": "...", "frames": ["vf20", ...]} plus optional numbers.
  level              a's top is level (slope under tol_deg, default 1.15 = 2%); with "b": level relative to b
                     (a's top parallel to b's, tol 2.5: a map tilted there tilts both, as a ceiling over it shows)
  slopes             a's top slopes "deg" relative to b's top (b default ground); tol_deg default 2
  parallel_to        a's heading parallel to b's (curb, facade, dock side, another object); two surfaces: their
  perpendicular_to   tops; tol_deg default 5
  on / sill_on       a's bottom (a door's sill) is on b's top; tol_m default 0.05
  top_meets          a's top (a flight's top step) is at b's top; tol_m default 0.05
  against / side_against   a's side touches b's side or face (gap and overlap under tol_m, default 0.05)
  with_traffic       a vehicle's front points the way its lane travels (b: a lane name, else the nearest vehicle
                     lane within 8 m, the traffic layer's): parked cars face with the traffic of the lane beside them,
                     one-way streets included; tol_deg default 30; apply turns a reversed car 180 deg about its center
  faces              a street light's arm, a signal's or a sign's face turned to its street (b "road": the nearest
                     curb, else the road cells; or a curb id): the arm over the road perpendicular to the curb, a face
                     toward the nearest vehicle lane's oncoming traffic (facing.py: context and the lidar set it, an
                     arm square to the street it lights, at a corner the street its neighbours line up along); the
                     photo only confirms (agree, or DISAGREES: REVIEW); "deg": a heading a person stated; tol_deg 20
Ids: objects (obj0142), docks.json's platforms/ceilings/pillars (dock0, ceiling0), a flight's landing
(landing_obj0142), facades (f010), curbs.json's runs (curb_3), ground.

  python relations.py propose SIM_BUILD [--views vf20 vf08] [--radius 25]
      per view, the keyframe photo with the scene's ids drawn where they are (dtk markup_image), as
      model/relations/propose_<view>.jpg, and the ids listed: look at them, write relations.jsonl
  python relations.py check SIM_BUILD            every relation measured; violations with the numbers
  python relations.py apply SIM_BUILD [--dry-run]
      nudges what a relation can move within its snap (snap_deg / snap_m, defaults below), through the existing
      overrides: placement.jsonl (an object's yaw_deg, xy, sill_z; a platform's plane, read by dock.py). Refuses
      (and says why) where the points disagree: a flight measured from its treads, a car whose points run another
      way, a level top that would leave the stairs or the sills on it off it. Rebuild after (build_objects.py,
      dock.py), then check again.
"""

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SURFACES = ("platform", "ceiling", "landing", "ground")
ALIAS = {"sill_on": "on", "side_against": "against"}
SNAP = {"parallel_to": 15.0, "perpendicular_to": 15.0, "level": 8.0, "slopes": 5.0, "on": 1.5, "top_meets": 0.3, "against": 0.6, "faces": 180.0, "with_traffic": 180.0}


def read_jsonl(path: Path) -> list:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def angle_mod(a: float, period: float) -> float:
    """a folded to (-period/2, period/2]."""
    return (a + period / 2) % period - period / 2


class Scene:
    def __init__(self, sb: Path):
        self.sb, self.model = sb, sb / "model"
        self.objects = {}
        for f in sorted((self.model / "objects").glob("obj*.json")):
            o = json.loads(f.read_text())
            self.objects[f.stem] = o
        self.detect = {o["id"]: o for o in json.loads((sb / "detect" / "objects.json").read_text())["objects"]}
        dp = self.model / "dock" / "docks.json"
        self.docks = json.loads(dp.read_text()) if dp.exists() else {}
        self.platforms = {d["id"]: d for d in self.docks.get("platforms", [])}
        self.ceilings = {d["id"]: d for d in self.docks.get("ceilings", [])}
        self.pillars = {d["id"]: d for d in self.docks.get("pillars", [])}
        self.landings = {f"landing_{d['stairs']}": d for d in self.docks.get("landings", []) if d.get("corners")}
        self.facades = {f["id"]: f for f in json.loads((self.model / "facades" / "index.json").read_text())}
        cp = self.model / "ground" / "curbs.json"
        self.curbs = {f"curb_{i}": np.array(run, float) for i, run in enumerate(json.loads(cp.read_text())["curbs"])} if cp.exists() else {}
        g = np.load(sb / "ground.npz")
        self.height, self.cell, self.origin = g["height"], float(g["cell"]), g["origin_xy"].astype(float)
        self._points = None
        self._mesh = {}
        self._planes = {}

    # ---- raw data
    def points(self):
        if self._points is None:
            from scipy.spatial import cKDTree
            self._points = np.load(self.sb / "map_points.npz")["xyz"].astype(np.float64)
            self._ptree = cKDTree(self._points[:, :2])
        return self._points

    def ground_at(self, xy) -> float:
        i, j = np.floor((np.asarray(xy, float) - self.origin) / self.cell).astype(int)
        h = self.height
        for r in range(0, 8):
            win = h[max(i - r, 0) : i + r + 1, max(j - r, 0) : j + r + 1]
            if win.size and np.isfinite(win).any():
                return float(np.nanmedian(win))
        return float("nan")

    def mesh_xyz(self, oid) -> np.ndarray:
        """the placed model's vertices (world, z up): what the sim draws and collides with."""
        if oid not in self._mesh:
            sys.path.insert(0, str(HERE))
            import library as lib
            folder = self.model / "objects"
            meshes = lib.placed_meshes(json.loads((folder / f"{oid}.json").read_text()), folder)
            self._mesh[oid] = np.vstack([g.vertices for g in meshes]) if meshes else np.zeros((0, 3))
        return self._mesh[oid]

    def kind(self, eid) -> str:
        if eid == "ground":
            return "ground"
        for k, table in (("platform", self.platforms), ("ceiling", self.ceilings), ("pillar", self.pillars), ("landing", self.landings),
                         ("facade", self.facades), ("curb", self.curbs), ("object", self.objects)):
            if eid in table:
                return k
        raise KeyError(f"{eid}: not in the built scene (objects, docks.json, facades, curbs)")

    # ---- geometry per entity
    def footprint(self, eid):
        """2D outline (shapely) of an entity: a rectangle's corners, a model's hull, a facade's face line, a curb."""
        from shapely.geometry import LineString, MultiPoint, Polygon
        k = self.kind(eid)
        if k in ("platform", "ceiling", "pillar"):
            return Polygon((self.platforms | self.ceilings | self.pillars)[eid]["corners"])
        if k == "landing":
            return Polygon(self.landings[eid]["corners"])
        if k == "facade":
            b = self.facades[eid]["box"]
            return LineString([b["front0"], b["front1"]])
        if k == "curb":
            return LineString(self.curbs[eid][:, :2])
        if k == "object":
            v = self.mesh_xyz(eid)
            return MultiPoint(v[:, :2]).convex_hull if len(v) else MultiPoint([self.objects[eid]["pose"][:2]])
        raise ValueError(f"{eid}: a {k} has no footprint")

    def center(self, eid) -> np.ndarray:
        k = self.kind(eid)
        if k == "object":
            return np.array(self.objects[eid]["pose"][:2], float)
        if k == "ground":
            raise ValueError("ground has no center")
        return np.array(self.footprint(eid).centroid.coords[0])

    def heading(self, eid, near=None) -> float:
        """xy direction (rad, a line's: mod pi) of an entity, near a point for a curb or a rectangle (its nearest side)."""
        k = self.kind(eid)
        if k == "object":
            # as the scene draws it (its placed reference and, in a live scene, its placement over)
            import facing as fc

            v = fc.world_dir(self.sb, eid, self.objects[eid], (1.0, 0.0))
            return math.atan2(v[1], v[0])
        if k == "facade":
            b = self.facades[eid]["box"]
            d = np.subtract(b["front1"], b["front0"])
            return math.atan2(d[1], d[0])
        if k == "curb":
            p = self.curbs[eid][:, :2]
            i = int(np.argmin(np.linalg.norm(p - near, axis=1))) if near is not None else len(p) // 2
            # over 3 m each way: the run's points wiggle at 0.5 m
            along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
            near_run = p[np.abs(along - along[i]) <= 3.0]
            d = near_run[-1] - near_run[0]
            return math.atan2(d[1], d[0])
        if k in ("platform", "ceiling", "pillar"):
            r = (self.platforms | self.ceilings | self.pillars)[eid]
            u = np.array(r["u"])
            if near is not None:
                # the side nearest the point: the rectangle's u or its v
                c = np.array(r["corners"])
                sides = [(c[i], c[(i + 1) % 4]) for i in range(4)]
                dist = [np.linalg.norm(np.cross(np.r_[q1 - q0, 0], np.r_[near - q0, 0])) / max(np.linalg.norm(q1 - q0), 1e-6) for q0, q1 in sides]
                q0, q1 = sides[int(np.argmin(dist))]
                u = q1 - q0
            return math.atan2(u[1], u[0])
        raise ValueError(f"{eid}: a {k} has no heading")

    def plane(self, eid, near=None) -> np.ndarray:
        """a surface's top (a ceiling's underside) as z = p0 x + p1 y + p2."""
        key = (eid, None if near is None else tuple(np.round(near, 1)))
        if key in self._planes:
            return self._planes[key]
        k = self.kind(eid)
        if k == "platform":
            p = np.array(self.platforms[eid]["plane"], float)
        elif k == "landing":
            p = np.array([0.0, 0.0, self.landings[eid]["top_z"]])
        elif k == "ceiling":
            p = self._fit_ceiling(eid)
        elif k == "ground":
            p = self._fit_ground(near)
        else:
            raise ValueError(f"{eid}: a {k} is not a surface")
        self._planes[key] = p
        return p

    def _fit_ceiling(self, eid) -> np.ndarray:
        # docks.json keeps a ceiling as one height; its slope comes from the points: the lowest point over 4.5 m per
        # 0.5 m cell under the rectangle, a robust plane through them
        from matplotlib.path import Path as MPath
        c = self.ceilings[eid]
        pts = self.points()
        sel = pts[MPath(np.array(c["corners"])).contains_points(pts[:, :2])]
        sel = sel[(sel[:, 2] > c["floor_z"] + 4.5) & (sel[:, 2] < c["z"] + 1.0)]
        key = np.floor(sel[:, :2] / 0.5).astype(np.int64)
        order = np.lexsort((sel[:, 2], key[:, 1], key[:, 0]))
        key, sel = key[order], sel[order]
        first = np.r_[True, np.any(key[1:] != key[:-1], axis=1)]
        return robust_plane(sel[first])

    def _fit_ground(self, near) -> np.ndarray:
        if near is None:
            return np.array([0.0, 0.0, 0.0])
        i, j = np.floor((np.asarray(near) - self.origin) / self.cell).astype(int)
        r = int(round(3.0 / self.cell))
        win = self.height[max(i - r, 0) : i + r + 1, max(j - r, 0) : j + r + 1]
        ii, jj = np.nonzero(np.isfinite(win))
        xy = self.origin + (np.c_[ii + max(i - r, 0), jj + max(j - r, 0)] + 0.5) * self.cell
        return robust_plane(np.c_[xy, win[ii, jj]])

    def top_at(self, eid, xy) -> float:
        k = self.kind(eid)
        if k == "ground":
            return self.ground_at(xy)
        if k == "object":
            return float(self.mesh_xyz(eid)[:, 2].max())
        p = self.plane(eid, xy)
        return float(np.asarray(xy) @ p[:2] + p[2])

    def a_top(self, eid):
        """(xy, z) of a thing's top that must meet something: a flight's top step edge, else its model's top."""
        o = self.objects.get(eid)
        st = (o or {}).get("info", {}).get("stairs") or {}
        if st.get("top_edge"):
            return np.array(st["top_edge"], float).mean(0), float(st["top_z"]), "top step (from the treads)"
        if k_is_surface(self, eid):
            c = self.center(eid)
            return c, self.top_at(eid, c), "top"
        return self.center(eid), float(self.mesh_xyz(eid)[:, 2].max()), "model top"

    def a_bottom(self, eid):
        o = self.objects[eid]
        if o["build"] in ("door", "garage_door"):
            return np.array(o["pose"][:2], float), float(o["pose"][2]), "sill"
        return np.array(o["pose"][:2], float), float(self.mesh_xyz(eid)[:, 2].min()), "model bottom"


def points_axis(scene, oid):
    """the long axis (rad) of an object's own map points, when they clearly run one way (300+ points, 4:1)."""
    det = scene.detect.get(oid, {})
    if det.get("n_points", 0) < 300 or not det.get("points_file"):
        return None
    z = np.load(scene.sb / "detect" / det["points_file"])
    p = z[z.files[0]][:, :2]
    p = p - p.mean(0)
    w, v = np.linalg.eigh(p.T @ p)
    if w[1] < 4 * max(w[0], 1e-9):
        return None
    return math.atan2(v[1, 1], v[0, 1])


DIRECTION_SEEN = ("facing", "nose", "headlight", "taillight", "hood", "tailgate", "rear to", "front toward", "bed toward")


def decided_heading(placement: dict, oid: str, direction: bool = False):
    """The note of a heading someone decided by looking (placement.jsonl yaw_deg with a note, not written by
    relations.py), or None; with direction, only a note that says which way it faces (headlights seen, nose in,
    facing ESE; not "front not visible")."""
    d = placement.get(oid, {})
    note = d.get("note", "")
    if "yaw_deg" not in d or not note or "relations" in d:
        return None
    if direction and (not any(w in note.lower() for w in DIRECTION_SEEN) or "not visible" in note.lower()):
        return None
    return note


def k_is_surface(scene, eid) -> bool:
    return scene.kind(eid) in SURFACES


def robust_plane(p: np.ndarray) -> np.ndarray:
    A = np.c_[p[:, :2] - p[:, :2].mean(0), np.ones(len(p))]
    z = p[:, 2]
    keep = np.ones(len(p), bool)
    for _ in range(6):
        sol = np.linalg.lstsq(A[keep], z[keep], rcond=None)[0]
        r = np.abs(A @ sol - z)
        keep = r < max(np.percentile(r[keep], 70) * 2, 0.03)
    m = p[:, :2].mean(0)
    return np.array([sol[0], sol[1], sol[2] - sol[:2] @ m])


def tilt_deg(p) -> float:
    return math.degrees(math.atan(math.hypot(p[0], p[1])))


def between_deg(p, q) -> float:
    n1, n2 = np.array([-p[0], -p[1], 1.0]), np.array([-q[0], -q[1], 1.0])
    return math.degrees(math.acos(np.clip(n1 @ n2 / np.linalg.norm(n1) / np.linalg.norm(n2), -1, 1)))


# ---------------------------------------------------------------- check
def measure(scene: Scene, r: dict) -> dict:
    """{ok, value, target, error, unit, text} for one relation in the built scene."""
    rel = ALIAS.get(r["rel"], r["rel"])
    a, b = r["a"], r.get("b")
    if rel == "level":
        p = scene.plane(a, scene.center(a))
        # against another fitted plane each carries its own ~1 deg of noise
        tol = r.get("tol_deg", 2.5 if b else 1.15)
        if b:
            if scene.kind(b) == "ceiling" and not scene.footprint(b).intersects(scene.footprint(a)):
                # dock.py numbers its ceilings afresh each run
                over = [c for c in scene.ceilings if scene.footprint(c).intersects(scene.footprint(a))]
                raise ValueError(f"{b} is not over {a} (docks.json renumbers each dock.py run); over it now: {', '.join(over) or 'none'}")
            q = scene.plane(b, scene.center(a))
            err = between_deg(p, q)
            return dict(ok=err <= tol, error=err, unit="deg", text=f"{a}'s top is {err:.1f} deg off {b}'s ({tilt_deg(p):.1f} vs {tilt_deg(q):.1f} deg from level)")
        err = tilt_deg(p)
        return dict(ok=err <= tol, error=err, unit="deg", text=f"{a}'s top slopes {err:.1f} deg ({math.tan(math.radians(err)) * 100:.1f}%)")
    if rel == "slopes":
        b = b or "ground"
        p, q = scene.plane(a, scene.center(a)), scene.plane(b, scene.center(a))
        got = between_deg(p, q)
        err = abs(got - r["deg"])
        return dict(ok=err <= r.get("tol_deg", 2.0), error=err, unit="deg", text=f"{a}'s top is {got:.1f} deg off {b}'s, stated {r['deg']}")
    if rel in ("parallel_to", "perpendicular_to"):
        tol = r.get("tol_deg", 5.0)
        if k_is_surface(scene, a) and k_is_surface(scene, b):
            p, q = scene.plane(a, scene.center(a)), scene.plane(b, scene.center(a))
            got = between_deg(p, q)
            err = got if rel == "parallel_to" else abs(90 - got)
            return dict(ok=err <= tol, error=err, unit="deg", text=f"{a}'s top is {got:.1f} deg off {b}'s")
        ha, hb = scene.heading(a), scene.heading(b, scene.center(a))
        diff = angle_mod(ha - hb, math.pi)
        err = abs(math.degrees(diff)) if rel == "parallel_to" else abs(90 - abs(math.degrees(diff)))
        return dict(ok=err <= tol, error=err, unit="deg", diff_rad=diff, text=f"{a} runs {math.degrees(diff):+.1f} deg off {b} (stated {'parallel' if rel == 'parallel_to' else 'perpendicular'})")
    if rel == "on":
        xy, z, what = scene.a_bottom(a)
        top = scene.top_at(b, xy)
        err = z - top
        out = ""
        if scene.kind(b) != "ground":
            from shapely.geometry import Point
            d = scene.footprint(b).distance(Point(xy))
            out = f" ({d:.1f} m outside {b}'s footprint: its top extended)" if d > 0.05 else ""
        return dict(ok=abs(err) <= r.get("tol_m", 0.05), error=abs(err), signed=err, unit="m", xy=xy, target=top,
                    text=f"{a}'s {what} at {z:.2f} m, {b}'s top there {top:.2f} m ({err:+.2f} m){out}")
    if rel == "top_meets":
        xy, z, what = scene.a_top(a)
        top = scene.top_at(b, xy)
        err = z - top
        return dict(ok=abs(err) <= r.get("tol_m", 0.05), error=abs(err), signed=err, unit="m", target=top, text=f"{a}'s {what} at {z:.2f} m, {b}'s top there {top:.2f} m ({err:+.2f} m)")
    if rel == "with_traffic":
        import facing as fc

        o = scene.objects[a]
        fwd = fc.vehicle_heading(scene.sb, a, o)
        lp, ld, ln = fc.Facing(scene.sb).lanes()
        sel = np.nonzero(ln == b)[0] if b else np.arange(len(lp))
        if not len(sel):
            raise ValueError(f"no vehicle lane {b or ''} in the traffic layer")
        d = np.linalg.norm(lp[sel] - np.asarray(o["pose"][:2]), axis=1)
        k = sel[int(np.argmin(d))]
        if d.min() > 8.0:
            raise ValueError(f"no vehicle lane within 8 m ({ln[k]} is {d.min():.1f} m)")
        same = np.nonzero(ln == ln[k])[0]
        t = ld[same[np.linalg.norm(lp[same] - lp[k], axis=1) <= 2.0]].mean(0)
        t /= np.linalg.norm(t)
        off = math.degrees(math.acos(float(np.clip(fwd @ t, -1, 1))))
        return dict(ok=off <= r.get("tol_deg", 30.0), error=off, unit="deg", reversed=off >= 120,
                    text=f"{a}'s front is {off:.0f} deg off {ln[k]}'s travel ({d.min():.1f} m away)" + (": facing against it" if off >= 120 else ""))
    if rel == "faces":
        import facing as fc

        cur = fc.current_facing(scene.sb, a, scene.objects[a])
        if cur is None:
            raise ValueError(f"{a} has no facing (its model has no arm_dir or front)")
        v, role, kind = cur
        f_ = fc.Facing(scene.sb)
        if "deg" in r:
            # stated (a person's decision from the top view or the photo)
            tgt, why = np.array([math.cos(math.radians(r["deg"])), math.sin(math.radians(r["deg"]))]), f"{r['deg']} deg as stated"
        elif b and b.startswith("curb_"):
            tgt, why = f_.target(role, scene.objects[a]["pose"][:2], b)
        else:
            lamps = []
            for k_, o in scene.objects.items():
                mf_ = fc.model_facing(*fc.object_kind(o))
                if k_ != a and mf_ and mf_[1] == "arm":
                    lamps.append((o["pose"][:2], fc.current_facing(scene.sb, k_, o)[0]))
            tgt, why, _ = f_.choose(role, scene.objects[a]["pose"][:2], others=lamps)
        if tgt is None:
            raise ValueError(why)
        if "deg" in r:
            ctx, cwhy, _ = f_.choose(role, scene.objects[a]["pose"][:2])
            if ctx is not None:
                why += f" (context: {math.degrees(math.atan2(ctx[1], ctx[0])):.0f} deg, {cwhy})"
        # the photo confirms the placement as it stands; it never sets the angle
        c = fc.confirm_placed(fc.Photos(scene.sb), scene.sb, a, scene.objects[a]) if role == "arm" else None
        if c:
            why += f"; photo {'agrees' if c['agree'] else 'DISAGREES: REVIEW'} ({c['median_off']:.2f} arm lengths off the lit head, {c['frames']} keyframes)"
        t = fc.turn_deg(v, tgt, kind)
        return dict(ok=abs(t) <= r.get("tol_deg", 20.0), error=abs(t), turn=t, unit="deg",
                    text=f"{a}'s {'arm' if role == 'arm' else 'face'} is {t:+.0f} deg off {why}")
    if rel == "against":
        fa, fb = scene.footprint(a), scene.footprint(b)
        gap = fa.distance(fb.boundary if fb.geom_type == "Polygon" else fb)
        overlap = 0.0
        if fb.geom_type == "Polygon" and fa.intersects(fb):
            inter = fa.intersection(fb)
            overlap = inter.area / max(fa.length / 2, 1e-6) if inter.area > 0 else 0.0
            gap = 0.0
        tol = r.get("tol_m", 0.05)
        return dict(ok=gap <= tol and overlap <= tol, error=max(gap, overlap), gap=gap, overlap=overlap, unit="m",
                    text=f"{a} is {gap:.2f} m from {b}'s side" + (f", {overlap:.2f} m into it" if overlap > 0 else ""))
    raise ValueError(f"unknown rel {r['rel']}: use level, slopes, parallel_to, perpendicular_to, on, top_meets, against")


def check(scene: Scene, rels: list, quiet=False) -> list:
    out = []
    for r in rels:
        try:
            m = measure(scene, r)
        except (KeyError, ValueError) as e:
            m = dict(ok=False, error=float("nan"), unit="", text=f"can't measure: {e}")
        out.append((r, m))
        if not quiet:
            mark = "ok  " if m["ok"] else "FAIL"
            print(f"{mark} {r['a']} {r['rel']}{' ' + r['b'] if r.get('b') else ''}: {m['text']}")
    bad = sum(1 for _, m in out if not m["ok"])
    if not quiet:
        print(f"{len(out) - bad} of {len(out)} relations hold, {bad} violated")
    return out


# ---------------------------------------------------------------- apply
def anchors_on(scene: Scene, rels: list, surface: str) -> list:
    """things stated to sit on or meet a surface, with their measured heights: what a level top must not leave."""
    out = []
    for r in rels:
        rel = ALIAS.get(r["rel"], r["rel"])
        if r.get("b") != surface or rel not in ("on", "top_meets") or scene.kind(r["a"]) != "object":
            continue
        xy, z, what = scene.a_top(r["a"]) if rel == "top_meets" else scene.a_bottom(r["a"])
        o = scene.objects[r["a"]]
        measured = bool((o.get("info", {}).get("stairs") or {}).get("top_edge")) or o["build"] in ("door", "garage_door")
        # only what meets the surface now holds it: a sill that is off it (on the street) is the thing to fix
        if measured and measure(scene, r)["ok"]:
            out.append((r["a"], what, xy, z))
    return out


def apply(scene: Scene, rels: list, dry_run: bool) -> dict:
    placement_path = scene.model / "placement.jsonl"
    placement = {d["id"]: d for d in read_jsonl(placement_path)}
    changes, refused, unchanged, live_turns = {}, [], [], []

    def set_(eid, why, **kv):
        changes.setdefault(eid, {"why": []})
        changes[eid].update(kv)
        changes[eid]["why"].append(why)

    for r, m in check(scene, rels, quiet=True):
        rel = ALIAS.get(r["rel"], r["rel"])
        a, b = r["a"], r.get("b")
        tag = f"{a} {r['rel']}{' ' + b if b else ''}"
        if m["ok"]:
            unchanged.append(tag)
            continue
        if not np.isfinite(m["error"]):
            refused.append((tag, m["text"]))
            continue
        snap = r.get("snap_deg", r.get("snap_m", SNAP[rel]))
        # context first: a heading someone decided by looking (a lot, a recess, headlights seen) is not overridden
        note = decided_heading(placement, a, direction=rel == "with_traffic") if rel in ("parallel_to", "perpendicular_to", "with_traffic") and scene.kind(a) == "object" else None
        if note:
            refused.append((tag, f"{m['text']}: decided in placement.jsonl: {note[:140]}"))
            continue
        if m["error"] > snap:
            refused.append((tag, f"{m['text']}: beyond the snap ({snap} {m['unit']}), not a rough fix; look again"))
            continue
        ka = scene.kind(a)
        if rel in ("level", "slopes", "parallel_to", "perpendicular_to") and ka == "platform" and (rel in ("level", "slopes") or k_is_surface(scene, b)):
            d = scene.platforms[a]
            c = scene.center(a)
            if rel == "level" and not b:
                target = np.array([0.0, 0.0, 0.0])
            elif rel == "slopes":
                # keep b's tilt and add the stated slope along a's own fall line
                q = scene.plane(b or "ground", c)
                p = scene.plane(a, c)
                fall = np.array(p[:2]) - np.array(q[:2])
                fall = fall / max(np.linalg.norm(fall), 1e-9)
                target = np.r_[np.array(q[:2]) + fall * math.tan(math.radians(r["deg"])), 0.0]
            else:
                target = np.r_[scene.plane(b, c)[:2], 0.0]
            anchors = anchors_on(scene, rels, a)
            # through the things that stand on it (their median, on the new tilt), else through its center
            if anchors:
                target[2] = float(np.median([z - xy @ target[:2] for _, _, xy, z in anchors]))
            else:
                target[2] = scene.top_at(a, c) - c @ target[:2]
            off = [(n, w, z - (xy @ target[:2] + target[2])) for n, w, xy, z in anchors]
            worst = max(off, key=lambda t: abs(t[2])) if off else None
            if worst and abs(worst[2]) > 0.1:
                # a ceiling over it tilting the same way says the map tilts here: say so, so it is stated relative to that
                over = ""
                from shapely.geometry import Polygon
                for cid, cl in scene.ceilings.items():
                    if Polygon(cl["corners"]).intersects(scene.footprint(a)):
                        q = scene.plane(cid, c)
                        over += f"; {cid} over it slopes {tilt_deg(q):.1f} deg, {between_deg(scene.plane(a, c), q):.1f} deg off {a}: the map tilts here, state it level relative to {cid}"
                refused.append((tag, f"{m['text']}; that top would leave " + ", ".join(f"{n}'s {w} {e:+.2f} m off it" for n, w, e in off) + over))
                continue
            set_(a, f"{tag}: {m['text']}", plane=[round(float(x), 5) for x in target])
        elif rel in ("parallel_to", "perpendicular_to") and ka == "object":
            o = scene.objects[a]
            if (o.get("info", {}).get("stairs") or {}).get("top_edge"):
                refused.append((tag, f"{m['text']}: a flight is placed from its treads"))
                continue
            diff = m["diff_rad"]
            turn = -diff if rel == "parallel_to" else -(diff - math.copysign(math.pi / 2, diff))
            yaw = scene.heading(a) + turn
            # the points' own long axis (a car's seen side) is strong evidence: where it clearly runs straight
            # (many points, long and thin) and sides with where the model is now, the turn is refused
            det = scene.detect.get(a, {})
            axis = points_axis(scene, a)
            if axis is not None:
                off_new = abs(math.degrees(angle_mod(yaw - axis, math.pi)))
                off_now = abs(math.degrees(angle_mod(scene.heading(a) - axis, math.pi)))
                if off_new > r.get("tol_deg", 5.0) and off_new > off_now:
                    refused.append((tag, f"{m['text']}: its points run {off_new:.0f} deg off that and {off_now:.0f} deg off where it is ({det['n_points']} points)"))
                    continue
            if (scene.sb / "live" / "ws").exists():
                live_turns.append((a, round(math.degrees(turn), 1), f"{tag}: {m['text']}"))
            else:
                set_(a, f"{tag}: {m['text']}", yaw_deg=round(math.degrees(yaw), 1), xy=[round(v, 2) for v in o["pose"][:2]])
        elif rel == "on" and ka == "object" and scene.objects[a]["build"] in ("door", "garage_door"):
            # a sill onto its floor; the door's own points must reach down to it (it may not float over them)
            det = scene.detect.get(a, {}).get("box")
            if det and not det["center"][2] - det["size"][2] / 2 - 0.15 <= m["target"] <= det["center"][2] + det["size"][2] / 2:
                refused.append((tag, f"{m['text']}: its points span {det['center'][2] - det['size'][2] / 2:.2f}-{det['center'][2] + det['size'][2] / 2:.2f} m"))
                continue
            set_(a, f"{tag}: {m['text']}", sill_z=round(m["target"], 3))
        elif rel == "with_traffic" and ka == "object":
            if not m["reversed"]:
                refused.append((tag, f"{m['text']}: not reversed, across its lane (a lot, a driveway): look again"))
                continue
            o = scene.objects[a]
            if (scene.sb / "live" / "ws").exists():
                live_turns.append((a, 180.0, f"{tag}: {m['text']}"))
            else:
                set_(a, f"{tag}: {m['text']}", yaw_deg=round(math.degrees(o["pose"][3]) + 180.0, 1), xy=[round(v, 2) for v in o["pose"][:2]])
        elif rel == "faces" and ka == "object":
            o = scene.objects[a]
            if (scene.sb / "live" / "ws").exists():
                # a live scene: through scene_ws.py (about its pose: the pole stays put), now, not via placement.jsonl
                live_turns.append((a, round(m["turn"], 1), f"{tag}: {m['text']}"))
            else:
                set_(a, f"{tag}: {m['text']}", yaw_deg=round(math.degrees(o["pose"][3]) + m["turn"], 1), xy=[round(v, 2) for v in o["pose"][:2]])
        elif rel == "against" and ka == "object" and not (scene.objects[a].get("info", {}).get("stairs") or {}).get("top_edge"):
            from shapely.ops import nearest_points
            fa, fb = scene.footprint(a), scene.footprint(b)
            if m["overlap"] > 0:
                refused.append((tag, f"{m['text']}: overlaps are build_objects.py's penetration pass"))
                continue
            pa, pb = nearest_points(fa, fb.boundary if fb.geom_type == "Polygon" else fb)
            move = np.array(pb.coords[0]) - np.array(pa.coords[0])
            xy = np.array(scene.objects[a]["pose"][:2]) + move
            set_(a, f"{tag}: {m['text']}", xy=[round(v, 2) for v in xy], yaw_deg=round(math.degrees(scene.objects[a]["pose"][3]), 1))
        else:
            refused.append((tag, f"{m['text']}: nothing here can move {a} for it ({ka}"
                            + (", placed from its treads; dock.py moves the platform's side to it)" if ka == "object" and scene.objects[a].get("info", {}).get("stairs") else ")")))
    for eid, kv in changes.items():
        print(f"apply {eid}: " + ", ".join(f"{k}={v}" for k, v in kv.items() if k != "why") + "  <- " + "; ".join(kv["why"]))
    for oid, turn, why in live_turns:
        print(f"apply {oid}: rotate {turn:+.1f} deg (scene_ws.py)  <- {why}")
        if not dry_run:
            subprocess.run(["timeout", "-k", "30", "300", sys.executable, str(HERE / "scene_ws.py"), str(scene.sb), "rotate", oid, "--by", str(turn)], check=True)
    for tag, why in refused:
        print(f"refused {tag}: {why}")
    print(f"{len(changes) + len(live_turns)} changed, {len(refused)} refused, {len(unchanged)} already hold")
    if not dry_run and changes:
        for eid, kv in changes.items():
            line = placement.get(eid, {"id": eid})
            line.update({k: v for k, v in kv.items() if k != "why"})
            line["relations"] = "; ".join(kv["why"])
            placement[eid] = line
        placement_path.write_text("".join(json.dumps(d) + "\n" for d in placement.values()))
        print(f"wrote {placement_path}: rebuild with build_objects.py (objects) and dock.py (platforms), then check again")
    return {"changes": changes, "refused": refused}


# ---------------------------------------------------------------- propose
def propose(scene: Scene, views: list, radius: float, out: Path):
    sys.path.insert(0, str(HERE.parent / "verify"))
    from render_viewframes import load_camera, load_pose_correction, project_in_view
    k, d, w, h = load_camera(scene.sb, None)
    corr = load_pose_correction(scene.sb, None)
    vfs = {v["name"].split("_")[0]: v for v in json.loads((scene.sb / "verify" / "viewframes.json").read_text())["viewframes"]}
    by_file = {kf["file"]: kf for kf in json.loads((scene.sb / "keyframes.json").read_text())["keyframes"]}
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for name in views:
        if name in vfs:
            v = vfs[name]
        else:
            # an object id: its sharpest, most confident detection frame that is a keyframe
            frames = [f for f in scene.detect[name]["frames"] if f["file"] in by_file]
            best = max(frames, key=lambda f: f["blur"] * f["conf"] * (0.5 if f.get("touches_border") else 1.0))
            v = by_file[best["file"]]
        T = np.array(v["T_map_cam"], float) @ corr
        cam = T[:3, 3]
        marks = []  # (id, label, world xyz, color)
        for oid, o in scene.objects.items():
            x, y, z, _ = o["pose"]
            if math.hypot(x - cam[0], y - cam[1]) < radius:
                top = scene.detect.get(oid, {}).get("box", {}).get("size", [0, 0, 1.0])[2]
                marks.append((oid, f"{oid} {o['build']}", (x, y, z + min(top, 3.0) / 2), "#ffd60a"))
        for pid, p in {**scene.platforms, **scene.ceilings, **scene.landings}.items():
            c = np.array(p["corners"]).mean(0)
            z = p.get("top_z", p.get("z"))
            if math.hypot(c[0] - cam[0], c[1] - cam[1]) < radius + 10:
                marks.append((pid, pid, (c[0], c[1], z), "#30d158"))
        for fid, f in scene.facades.items():
            b = f["box"]
            p0, p1 = np.array(b["front0"]), np.array(b["front1"])
            t = np.clip((cam[:2] - p0) @ (p1 - p0) / max((p1 - p0) @ (p1 - p0), 1e-9), 0, 1)
            q = p0 + t * (p1 - p0)
            if np.linalg.norm(q - cam[:2]) < radius:
                marks.append((fid, fid, (q[0], q[1], f["bottom"] + 2.5), "#64d2ff"))
        for cid, run in scene.curbs.items():
            i = int(np.argmin(np.linalg.norm(run[:, :2] - cam[:2], axis=1)))
            for j in sorted({i, max(i - 8, 0), min(i + 8, len(run) - 1)}):
                if np.linalg.norm(run[j, :2] - cam[:2]) < radius:
                    marks.append((cid, cid, tuple(run[j, :3]), "#ff9f0a"))
        world = np.array([m[2] for m in marks], float).reshape(-1, 3)
        local = (world - T[:3, 3]) @ T[:3, :3]
        idx, px = project_in_view(local, k, d, w, h)
        items, listed, seen = [], [], set()
        for i, (x_, y_) in zip(idx, px):
            eid, label, _, color = marks[i]
            if (eid, label) in seen and not eid.startswith("curb"):
                continue
            seen.add((eid, label))
            items.append({"type": "point", "x": float(x_), "y": float(y_), "text": label if (eid not in {s for s, _ in listed}) else "", "color": color})
            listed.append((eid, label))
        img = scene.sb / v["file"]
        dst = out / f"propose_{name}.jpg"
        jobs.append(json.dumps({"tiles": [{"image": str(img), "caption": f"{name} real", "items": []},
                                           {"image": str(img), "caption": f"{name}: ids where the scene has them (yellow objects, green docks, blue facades, orange curbs)", "items": items}],
                                "cols": 2, "output": str(dst), "fontSize": 13}))
        names = sorted({lab for _, lab in listed})
        print(f"{name} ({v['file']}): {len(names)} ids in view -> {dst}\n  " + ", ".join(names))
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
        f.write("\n".join(jobs) + "\n")
    subprocess.run(["timeout", "-k", "10", "300", "dtk", "markup_image", "batch", f.name], check=True, stdout=subprocess.DEVNULL)
    Path(f.name).unlink()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("propose", "check", "apply"))
    ap.add_argument("sim_build", type=Path)
    ap.add_argument("--relations", type=Path, help="default SIM_BUILD/model/relations.jsonl")
    ap.add_argument("--views", nargs="+", default=[], help="propose: viewframe names (vf20 ...)")
    ap.add_argument("--radius", type=float, default=25.0)
    ap.add_argument("--json", type=Path, help="check: write the measurements here")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    scene = Scene(args.sim_build)
    rels = read_jsonl(args.relations or args.sim_build / "model" / "relations.jsonl")
    if args.cmd == "propose":
        propose(scene, args.views, args.radius, args.sim_build / "model" / "relations")
    elif args.cmd == "check":
        res = check(scene, rels)
        if args.json:
            args.json.write_text(json.dumps([{**r, "ok": bool(m["ok"]), "text": m["text"], "error": None if not np.isfinite(m["error"]) else round(float(m["error"]), 3)} for r, m in res], indent=1))
    else:
        apply(scene, rels, args.dry_run)


if __name__ == "__main__":
    main()
