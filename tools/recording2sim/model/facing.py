"""Which way a thing with a facing turns. The photo tells us it exists; context and the lidar set its heading; the
photo then confirms the placement reproduces what is seen, and never sets the angle (a lamp head is easily confused
in a photo, and one seen from one side barely moves in the image as it turns toward or away from the camera).

Context (Facing.choose): a street light's or a mast's arm is square to the street it lights (perpendicular to the
traffic layer's nearest vehicle lane, its tangent at the closest point; the curbs only where there are no lanes),
on the side its lanes are; at a corner (two streets) it is
square to one of them, never diagonal into the intersection: the street its neighbouring lamps line up along, else
the nearer street, flagged REVIEW. A signal head or a sign faces the nearest lane's oncoming traffic.

A model's facing is in its asset's meta.json: "arm_dir" (the arm's reach, model frame, +Z up) or "front" (the way a
signal's lenses or a sign's face look), and "head" (where the lit lamp head is). Code-built models: om.pole's arm
along +X, om.traffic_signal's lenses +Y, om.sign_pole's plate faces +X (and -X).

photo_confirm: in night keyframes that see the placed head, is the lit head (the biggest bright blob off the pole's
top) within one arm length of it? agree, or DISAGREES: REVIEW for a person, never an override.

    python facing.py SIM_DIR [--apply --agent NAME]     every faced object: context heading, turn, photo check
"""

import json
from pathlib import Path

import numpy as np

ASSETS = Path.home() / ".cache" / "recording2sim" / "assets"
# kinds that face something, and how: "arm" reaches over the road, "traffic" faces the oncoming near lane
ROLE = {"street_lamp": "arm", "traffic_light": "traffic", "traffic_signal_head": "traffic", "sign_pole": "traffic",
        "pole_arm": "arm", "traffic_signal": "traffic"}
CODE_BUILT = {"pole_arm": (1.0, 0.0), "traffic_signal": (0.0, 1.0), "sign_pole": (1.0, 0.0)}
TWO_SIDED = {"sign_pole"}  # om.sign_pole's plate shows the same face both ways


def model_facing(kind: str, asset: str | None = None):
    """(unit xy of the facing in the model frame, role) or None for a thing with no facing (a bare pole)."""
    role = ROLE.get(kind)
    if role is None:
        return None
    if asset and (ASSETS / asset / "meta.json").exists():
        meta = json.loads((ASSETS / asset / "meta.json").read_text())
        v = meta.get("arm_dir") or meta.get("front")
        if v:
            v = np.array(v[:2], float)
            return v / np.linalg.norm(v), role
        if meta.get("facing") == "none":
            return None
    if kind in CODE_BUILT:
        return np.array(CODE_BUILT[kind]), role
    return None


def street_of(lane: str) -> str:
    """The street a lane belongs to, from its name: osm_<street>_<way>_<i>_<j> -> osm_<street> (both carriageways of
    a divided street are one street), street3_cw / street1_0_ccw -> street3 / street1."""
    t = lane.split("_")
    return "_".join(t[:2]) if t[0] == "osm" and len(t) > 1 else t[0]


class Facing:
    def __init__(self, sim_build: Path, reach: float = 15.0):
        self.reach = reach
        self.sb = Path(sim_build)
        self._lanes = None
        path = Path(sim_build) / "model" / "ground" / "curbs.json"
        self.pts, self.inward, self.run = np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0, int)
        if path.exists():
            runs = json.loads(path.read_text())["curbs"]
            rows = [(np.array(r, float), i) for i, r in enumerate(runs) if len(r) >= 2]
            if rows:
                self.pts = np.vstack([r[:, :2] for r, _ in rows])
                self.inward = np.vstack([r[:, 4:6] for r, _ in rows])
                self.run = np.concatenate([np.full(len(r), i) for r, i in rows])

    def curb_at(self, xy, curb: str | None = None):
        """(curb id, distance, unit direction toward the road there) of the nearest curb point (of that curb run when
        given), or None."""
        if not len(self.pts):
            return None
        d = np.linalg.norm(self.pts - np.asarray(xy, float)[:2], axis=1)
        if curb is not None:
            d = np.where(self.run == int(curb.split("_")[1]), d, np.inf)
        k = int(np.argmin(d))
        if d[k] > self.reach:
            return None
        # the curb's sidewalk side, averaged over 2 m of it each way (one point's normal wiggles)
        near = (self.run == self.run[k]) & (np.linalg.norm(self.pts - self.pts[k], axis=1) < 2.0)
        inward = self.inward[near].mean(0)
        inward = inward / max(np.linalg.norm(inward), 1e-9)
        return f"curb_{self.run[k]}", float(d[k]), -inward

    def lanes(self):
        """The vehicle lanes' centerlines (traffic layer: live/layers/traffic.usda in a live scene, else
        model/traffic/traffic.usda), streets only (not the inferred connectors through intersections): (points N x 2,
        unit direction of travel N x 2, lane name per point)."""
        if getattr(self, "_lanes", None) is None:
            pts, dirs, names = [np.zeros((0, 2))], [np.zeros((0, 2))], []
            for f in (self.sb / "live" / "layers" / "traffic.usda", self.sb / "model" / "traffic" / "traffic.usda"):
                if not f.exists():
                    continue
                from pxr import Usd

                stage = Usd.Stage.Open(str(f))  # held: a temporary stage expires its prims mid-traversal
                for prim in stage.TraverseAll():  # the live layer is an over
                    cl = prim.GetAttribute("dimos:traffic:centerline")
                    if not cl or not cl.Get() or prim.GetAttribute("dimos:traffic:agents").Get() != "vehicle":
                        continue
                    # the turning paths through an intersection (inferred connectors) are no street a lamp lights
                    if prim.GetAttribute("dimos:traffic:source").Get() == "inferred":
                        continue
                    c = np.array(cl.Get(), float)[:, :2]
                    if len(c) < 2:
                        continue
                    # densify to 0.5 m: a centerline's vertices can be far apart on a straight
                    seg = []
                    for a, b in zip(c[:-1], c[1:]):
                        n = max(int(np.linalg.norm(b - a) / 0.5), 1)
                        seg.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None])
                    c2 = np.vstack(seg + [c[-1:]])
                    t = np.gradient(c2, axis=0)
                    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
                    pts.append(c2), dirs.append(t), names.extend([prim.GetName()] * len(c2))
                break
            self._lanes = (np.vstack(pts), np.vstack(dirs), np.array(names))
        return self._lanes

    def streets_at(self, xy, reach: float = 6.0):
        """The streets meeting at xy: [(unit direction (mod 180), source, distance)], one per direction (25 deg
        apart or more), nearest first. From the traffic layer's vehicle lanes within 3x reach, grouped by street:
        each lane's tangent at its point closest to xy (over 2 m each way: a curve's own direction there, not a
        chord); the curbs within reach only where there are no lanes."""
        xy = np.asarray(xy, float)[:2]
        found = []
        lp, ld, ln = self.lanes()
        if len(lp):
            d = np.linalg.norm(lp - xy, axis=1)
            streets = np.array([street_of(n) for n in ln])
            for street in sorted(set(streets[d < 3 * reach])):
                sel = np.nonzero(streets == street)[0]
                k = sel[np.argmin(d[sel])]
                same = sel[ln[sel] == ln[k]]
                near = same[np.linalg.norm(lp[same] - lp[k], axis=1) <= 2.0]
                t = ld[near].mean(0)
                found.append((t / np.linalg.norm(t), f"{ln[k]} (tangent at its closest point)", float(d[k])))
        if not found and len(self.pts):
            d = np.linalg.norm(self.pts - xy, axis=1)
            for run in sorted(set(self.run[d < reach])):
                sel = np.nonzero(self.run == run)[0]
                k = sel[np.argmin(d[sel])]
                near = sel[np.linalg.norm(self.pts[sel] - self.pts[k], axis=1) <= 2.0]
                t = self.pts[near[-1]] - self.pts[near[0]]
                if np.linalg.norm(t) > 0.5:
                    found.append((t / np.linalg.norm(t), f"curb_{run}", float(d[k])))
        found.sort(key=lambda f_: f_[2])
        out = []
        for t, src, dist in found:
            if all(abs(t @ o[0]) < np.cos(np.radians(25)) for o in out):
                out.append((t, src, dist))
        return out

    def arm_options(self, xy):
        """Context-valid arm headings: square to each street meeting here, on the side its lanes are (the lane
        nearest whose direction runs with that street, else the nearest lane). [(unit xy, why, distance)]."""
        xy = np.asarray(xy, float)[:2]
        lp, ld, ln = self.lanes()
        out = []
        for t, src, dist in self.streets_at(xy):
            perp = np.array([-t[1], t[0]])
            if len(lp):
                along = np.abs(ld @ t) > np.cos(np.radians(30))
                pool = np.nonzero(along)[0] if along.any() else np.arange(len(lp))
                k = pool[np.argmin(np.linalg.norm(lp[pool] - xy, axis=1))]
                if perp @ (lp[k] - xy) < 0:
                    perp = -perp
                out.append((perp, f"perpendicular to {src} ({dist:.1f} m), toward {ln[k]}", dist))
        return out

    def choose(self, role: str, xy, others=()):
        """The heading from context: an arm perpendicular to the nearest lane (its tangent at the closest point); at
        a corner (another street's lane within 1.5 m as near) the option whose axis matches its neighbouring lamps'
        arms (others: [(xy, unit arm)], within 30 m, axis within 15 deg, the nearest that settles it), else the nearer
        street flagged REVIEW (the photo may then pick between the options: see main). A face looks along the
        nearest lane against its traffic. Returns (unit xy, why, options) or (None, why, [])."""
        xy = np.asarray(xy, float)[:2]
        if role != "arm":
            tgt, why = self.target(role, xy)
            return tgt, why, []
        opts = self.arm_options(xy)
        if not opts:
            return None, "no street (curb or lane) near it", []
        # the nearest lane decides; only a corner where another street's lane is about as near (within 1.5 m) is a
        # choice, settled by the neighbouring lamps' arms, else flagged
        opts = [o for o in opts if o[2] <= opts[0][2] + 1.5]
        if len(opts) == 1:
            return opts[0][0], opts[0][1], opts
        near = sorted(((float(np.linalg.norm(np.asarray(o_xy)[:2] - xy)), np.asarray(o_dir, float)) for o_xy, o_dir in others
                       if 1.0 < np.linalg.norm(np.asarray(o_xy)[:2] - xy) < 30.0), key=lambda t: t[0])
        for dist, arm_n in near:
            match = [k for k, o in enumerate(opts) if abs(o[0] @ arm_n) > np.cos(np.radians(15))]
            if len(match) == 1:
                k = match[0]
                return opts[k][0], f"corner: {opts[k][1]}; square to the same street as the lamp {dist:.0f} m away", opts
        return opts[0][0], f"corner: {opts[0][1]}; the nearer street, no neighbour to decide: REVIEW", opts

    def target(self, role: str, xy, curb: str | None = None):
        """The plain lane rule (faces; an arm with a named curb): an arm toward the nearest vehicle lane square to
        it (to the curb when named); a face along the nearest lane against its traffic."""
        xy = np.asarray(xy, float)[:2]
        lp, ld, ln = self.lanes()
        if not len(lp):
            return None, "no vehicle lanes in the traffic layer"
        d = np.linalg.norm(lp - xy, axis=1)
        k = int(np.argmin(d))
        if d[k] > self.reach * 2:
            return None, f"no vehicle lane within {self.reach * 2:.0f} m"
        lane_dir, to_lane = ld[k], lp[k] - xy
        if role != "arm":
            return -lane_dir, f"toward {ln[k]}'s oncoming traffic ({d[k]:.1f} m away)"
        across = np.array([-lane_dir[1], lane_dir[0]])
        if curb is not None:
            c = self.curb_at(xy, curb)
            if c is None:
                return None, f"{curb} is not within {self.reach:.0f} m"
            across = c[2]
        arm = across if across @ to_lane >= 0 else -across
        return arm, f"over the road: toward {ln[k]} ({d[k]:.1f} m away), perpendicular to {curb or 'it'}"


def head_from_points(points_xyz: np.ndarray, pole_xy, top: float, min_points: int = 25, min_offset: float = 0.6):
    """The direction from the pole to the lamp head seen in the points (the top 1.5 m, 0.6 m or more off the pole),
    when they clearly lean one way; else None."""
    p = points_xyz[points_xyz[:, 2] > top - 1.5]
    off = p[:, :2] - np.asarray(pole_xy)[:2]
    r = np.linalg.norm(off, axis=1)
    off = off[r > min_offset]
    if len(off) < min_points:
        return None
    u = off / np.linalg.norm(off, axis=1, keepdims=True)
    m = u.mean(0)
    if np.linalg.norm(m) < 0.8:  # spread around the pole: a tree, or the lidar saw both sides
        return None
    return m / np.linalg.norm(m)


def pole_from_points(points_xyz: np.ndarray, ground_z: float):
    """The pole's xy: the points 0.5-2.5 m over the ground (the shaft, under any head or arm), their median."""
    p = points_xyz[(points_xyz[:, 2] > ground_z + 0.5) & (points_xyz[:, 2] < ground_z + 2.5)]
    return np.median(p[:, :2], axis=0) if len(p) >= 10 else None


def turn_deg(current, target, kind: str | None = None) -> float:
    """Signed degrees to turn the unit xy `current` onto `target` (a two-sided sign plate: the nearer of its faces)."""
    t = float(np.degrees(np.arctan2(current[0] * target[1] - current[1] * target[0], current @ target)))
    return (t + 90) % 180 - 90 if kind in TWO_SIDED else t



# ---------------------------------------------------------------- where the photos put a lamp's head
class Photos:
    """The keyframes and their camera poses (the lens and the mount correction as render_viewframes.py uses them)."""

    def __init__(self, sb: Path):
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "verify"))
        from render_viewframes import load_camera, load_pose_correction, project_in_view

        self.sb = Path(sb)
        self.k, self.d, self.w, self.h = load_camera(self.sb, None)
        corr = load_pose_correction(self.sb, None)
        kf = json.loads((self.sb / "keyframes.json").read_text())["keyframes"]
        self.files = [f["file"] for f in kf]
        self.T = np.array([f["T_map_cam"] for f in kf], float) @ corr
        self._project = project_in_view

    def px(self, i: int, p):
        """Pixel of world points p (N x 3) in keyframe i, NaN where the lens does not see them."""
        T = self.T[i]
        local = (np.atleast_2d(np.asarray(p, float)) - T[:3, 3]) @ T[:3, :3]
        out = np.full((len(local), 2), np.nan)
        idx, q = self._project(local, self.k, self.d, self.w, self.h)
        out[idx] = q
        return out


def photo_confirm(photos: Photos, pole_xyz, head_xyz, max_frames: int = 12):
    """Does the placed head show where the photos see it? Never fits an angle: in night keyframes 6-30 m from the
    pole that see the placed head, the lit head is the biggest bright blob (V > 235, 6+ px) 0.3-1.8 arm lengths (in
    pixels) from the pole's top; the placed head's pixel is compared with it (within one arm length agrees). A lamp seen from one side moves little
    in the image when it turns toward or away from the camera, so this confirms, it does not measure.
    Returns {"agree": bool, "frames": n, "median_off": arm lengths, "per_frame": [(file, off_px, reach_px)]} or None."""
    import cv2

    x, y, z = pole_xyz
    top = float(head_xyz[2])
    cams = photos.T[:, :3, 3]
    dist = np.hypot(cams[:, 0] - x, cams[:, 1] - y)
    usable = []
    for i in np.nonzero((dist > 6) & (dist < 30))[0]:
        q = photos.px(i, [[x, y, top], head_xyz])
        if not np.isnan(q).any():
            usable.append((i, q))
    usable = usable[:: max(len(usable) // max_frames, 1)][:max_frames]
    per = []
    for i, q in usable:
        img = cv2.imread(str(photos.sb / photos.files[i]))
        if img is None:
            continue
        reach_px = float(np.linalg.norm(q[1] - q[0]))
        if reach_px < 8:
            continue
        v = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, :, 2]
        n, lab, stats, cent = cv2.connectedComponentsWithStats((v > 235).astype(np.uint8))
        area = stats[1:, cv2.CC_STAT_AREA]
        r = np.linalg.norm(cent[1:] - q[0], axis=1)
        ok = (area >= 6) & (r > 0.3 * reach_px) & (r < 1.8 * reach_px)
        if ok.any():
            blob = cent[1:][ok][np.argmax(area[ok])]
            per.append((photos.files[i], round(float(np.linalg.norm(blob - q[1])), 1), round(reach_px, 1)))
    if len(per) < 2:
        return None
    off = float(np.median([o / rp for _, o, rp in per]))
    # within one arm length: the right side and the right street (the wrong side or street is 2+ off); it cannot
    # tell headings 30 deg apart (obj0137 at 11 and -19 deg: 0.31 and 0.54 off), so it never fits one
    return {"agree": off <= 1.0, "frames": len(per), "median_off": round(off, 2), "per_frame": per}


# ---------------------------------------------------------------- a built object's facing (sim_build or sim_live)


def head_and_pole(sim_dir: Path, oid: str, meta: dict):
    """(pole base xyz, lit head xyz) of a placed lamp in the world, from its asset's meta.json "head" (model units)
    through its placed reference and, in a live scene, its placement over; None without a head or a reference."""
    from pxr import Gf, Sdf

    kind, asset = object_kind(meta)
    if not asset or not (ASSETS / asset / "meta.json").exists():
        return None
    am = json.loads((ASSETS / asset / "meta.json").read_text())
    if not am.get("head"):
        return None
    sim_dir = Path(sim_dir)
    objdir = sim_dir / "live" / "objects" if (sim_dir / "live" / "objects").exists() else sim_dir / "model" / "objects"
    layer = Sdf.Layer.OpenAsAnonymous(str(objdir / f"{oid}.usda"))
    v0 = layer.GetPrimAtPath(f"/{oid}/visuals/v0")
    a_ = v0.attributes.get("xformOp:transform") if v0 else None
    if a_ is None or a_.default is None:
        return None
    M = Gf.Matrix4d(a_.default)
    if (sim_dir / "live" / "ws").exists():
        import scene_ws

        ws = scene_ws.WS(sim_dir, "facing")
        try:
            base, placed = scene_ws.current_matrix(ws, oid, ws.zone_of(oid))
            if (placed if placed is not None else base) is not None:
                M = M * Gf.Matrix4d(placed if placed is not None else base)
        except SystemExit:
            pass
    head = M.Transform(Gf.Vec3d(*map(float, am["head"])))
    pole = np.array(meta["pose"][:3], float)
    return pole, np.array(head)


def confirm_placed(photos, sim_dir: Path, oid: str, meta: dict):
    """photo_confirm for a placed lamp (its head as placed, from the asset's meta.json "head"), or None."""
    hp = head_and_pole(sim_dir, oid, meta)
    return photo_confirm(photos, hp[0], hp[1]) if hp is not None else None


def object_kind(meta: dict):
    """(kind, library asset) of a built object from its objects/<id>.json or index.json entry."""
    d = meta.get("decision", {})
    lib = (meta.get("info") or {}).get("library")
    asset = lib.get("library") if isinstance(lib, dict) else None
    if asset:
        return asset, asset
    if meta.get("build") == "sign_pole":
        return "sign_pole", None
    if meta.get("build") == "pole":
        return ("traffic_signal" if d.get("signal") else "pole_arm" if d.get("arm") else "pole"), None
    return meta.get("build"), None


def world_dir(sim_dir: Path, oid: str, meta: dict, local) -> np.ndarray:
    """A model-frame xy direction of a placed object in the world, as the scene draws it now: through its placed
    reference (objects/<id>.usda's visuals/v0), else its pose yaw; in a live scene also through its placement over."""
    from pxr import Gf, Sdf

    local = np.asarray(local, float)[:2]
    sim_dir = Path(sim_dir)
    objdir = sim_dir / "live" / "objects" if (sim_dir / "live" / "objects").exists() else sim_dir / "model" / "objects"
    v = None
    if (objdir / f"{oid}.usda").exists():
        layer = Sdf.Layer.OpenAsAnonymous(str(objdir / f"{oid}.usda"))
        v0 = layer.GetPrimAtPath(f"/{oid}/visuals/v0")
        a_ = v0.attributes.get("xformOp:transform") if v0 else None
        if a_ is not None and a_.default is not None:
            M = np.array(a_.default)
            v = local[0] * M[0, :2] + local[1] * M[1, :2]
    if v is None:
        yaw = meta["pose"][3]
        v = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]) @ local
    if (sim_dir / "live" / "ws").exists():
        import scene_ws

        ws = scene_ws.WS(sim_dir, "facing")
        try:
            zone = ws.zone_of(oid)
        except SystemExit:
            zone = None
        if zone:
            base, placed = scene_ws.current_matrix(ws, oid, zone)
            m = placed if placed is not None else base
            if m is not None:
                w = Gf.Matrix4d(m).TransformDir(Gf.Vec3d(float(v[0]), float(v[1]), 0.0))
                v = np.array([w[0], w[1]])
    return v / np.linalg.norm(v)


def current_facing(sim_dir: Path, oid: str, meta: dict):
    """(world unit xy of the object's facing, role, kind) as the scene draws it now, or None (no facing)."""
    kind, asset = object_kind(meta)
    mf = model_facing(kind, asset)
    if mf is None:
        return None
    return world_dir(sim_dir, oid, meta, mf[0]), mf[1], kind


def vehicle_heading(sim_dir: Path, oid: str, meta: dict) -> np.ndarray:
    """A placed vehicle's forward (library and code-built cars: front along +X) in the world, as drawn now."""
    return world_dir(sim_dir, oid, meta, (1.0, 0.0))


def main():
    """facing.py SIM_DIR [--apply --agent NAME] [--min-deg 5]: every object with a facing, its heading from context
    (Facing.choose) and the turn onto it; a decided "facing" (placement/decisions) is kept and reported against the
    context; --apply in a live scene turns each through scene_ws.py rotate (about its pose: the pole)."""
    import argparse
    import subprocess
    import sys

    ap = argparse.ArgumentParser()
    ap.add_argument("sim_dir", type=Path)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--agent", default="facing")
    ap.add_argument("--min-deg", type=float, default=5.0)
    ap.add_argument("--json", type=Path, help="write the table here")
    a = ap.parse_args()
    live = (a.sim_dir / "live" / "objects" / "index.json")
    index = json.loads((live if live.exists() else a.sim_dir / "model" / "objects" / "index.json").read_text())
    decided = {}
    for name in ("placement.jsonl", "decisions.jsonl"):
        path = a.sim_dir / "model" / name
        if path.exists():
            for line in filter(str.strip, path.read_text().splitlines()):
                d = json.loads(line)
                if "facing" in d:
                    decided[d["id"]] = d
    f = Facing(a.sim_dir)
    photos = Photos(a.sim_dir)
    rows = []
    faced = [(m, current_facing(a.sim_dir, m["id"], m)) for m in index]
    faced = [(m, c) for m, c in faced if c is not None]
    lamps = [(m["id"], m["pose"][:2], c[0]) for m, c in faced if c[1] == "arm"]
    for meta, cur in faced:
        v, role, kind = cur
        # the heading from context and the lidar (where the pole stands); the photo only confirms it afterwards
        tgt, why, opts = f.choose(role, meta["pose"][:2], others=[(xy_, d_) for id_, xy_, d_ in lamps if id_ != meta["id"]])
        row = {"id": meta["id"], "kind": kind, "role": role, "now_deg": round(float(np.degrees(np.arctan2(v[1], v[0]))), 1), "why": why,
               "options_deg": [round(float(np.degrees(np.arctan2(o[0][1], o[0][0]))), 1) for o in opts]}
        hp = head_and_pole(a.sim_dir, meta["id"], meta) if role == "arm" else None
        if hp is not None:
            pole, head = hp

            def check(direction):
                # the head where it would be: turned onto that heading (decided ones as they stand)
                t = 0.0 if direction is None else np.radians(turn_deg(v, direction, kind))
                R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
                return photo_confirm(photos, pole, np.r_[pole[:2] + R @ (head[:2] - pole[:2]), head[2]])

            c = check(None if (meta["id"] in decided or tgt is None) else tgt)
            if "REVIEW" in why and meta["id"] not in decided and len(opts) > 1:
                # a corner context could not settle: the photo picks between the context-valid options when one
                # lands clearly nearer the lit head (half the other's offset or less); never an angle of its own
                scored = [(check(o[0]), o) for o in opts]
                scored = [(c_, o) for c_, o in scored if c_]
                scored.sort(key=lambda t: t[0]["median_off"])
                if len(scored) > 1 and scored[0][0]["agree"] and scored[0][0]["median_off"] <= 0.5 * scored[1][0]["median_off"]:
                    c, o = scored[0]
                    tgt = o[0]
                    row["why"] = f"corner: {o[1]}; the photo picks this street's option ({c['median_off']:.2f} vs {scored[1][0]['median_off']:.2f} arm lengths)"
            if c:
                row["photo"] = {k: c[k] for k in ("agree", "frames", "median_off")}
                row["why"] += f"; photo {'agrees' if c['agree'] else 'DISAGREES: REVIEW'} (head {c['median_off']:.2f} arm lengths off the lit head, {c['frames']} keyframes)"
        if meta["id"] in decided:
            d_ = decided[meta["id"]]
            turn = 0.0
            if "yaw_deg" in d_:
                # a decided yaw is its pose's: the facing it gives, as built; an over turning it off (a stale relations rotate) is undone
                y_ = np.radians(d_["yaw_deg"])
                want = np.array([[np.cos(y_), -np.sin(y_)], [np.sin(y_), np.cos(y_)]]) @ model_facing(*object_kind(meta))[0]
                turn = round(turn_deg(v, want, kind), 1)
            row.update(turn_deg=turn, kept=f"decided: {d_.get('facing')}")
        elif tgt is not None:
            row.update(target_deg=round(float(np.degrees(np.arctan2(tgt[1], tgt[0]))), 1), turn_deg=round(turn_deg(v, tgt, kind), 1))
        rows.append(row)
        print(f"{row['id']} {kind:20s} {role:8s} now {row['now_deg']:7.1f}  " + (f"turn {row['turn_deg']:+7.1f}  " if "turn_deg" in row else "no target  ")
              + (row["kept"] + f" (context: {row['why']}, options {row['options_deg']})" if "kept" in row else row["why"]))
    turned = [r for r in rows if abs(r.get("turn_deg", 0)) >= a.min_deg]
    print(f"{len(rows)} with a facing, {len(turned)} to turn (|turn| >= {a.min_deg} deg)")
    if a.json:
        a.json.write_text(json.dumps(rows, indent=1))
    if a.apply:
        for r in turned:
            subprocess.run(["timeout", "-k", "30", "300", sys.executable, str(Path(__file__).parent / "scene_ws.py"), str(a.sim_dir),
                            "--agent", a.agent, "rotate", r["id"], "--by", str(r["turn_deg"])], check=True)


if __name__ == "__main__":
    main()
