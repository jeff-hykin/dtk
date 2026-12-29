"""The street builder's template pieces at low, medium and high detail, and demos of how the builder lays them
(Sims-style: a road stretched from an anchor along its path, end handles, a junction piece put in the gap, ends
snapped and joined so no seam opens), all made by road_kit.py, the functions street_builder.py builds the scene's
streets with. The levels differ in material (street_looks.py), hardly in geometry.

    PY street_templates.py SIM_LIVE [--out DIR] [--page PAGE.html]

Pieces: a road alone with its lines; the same straight with different sides (none, a shoulder, curb only,
parking + curb, bike lane + parking + curb: sidewalks are their own network, sidewalk_templates.py); a constant-radius curve and a spline curve; a
4-way, a T, a Y and a corner; a junction mixing curbed and open arms; an end cap; a curb ramp; a taper
(the parking lane ending). Demos (medium): stretch (a road extruded from an anchor along a spline, its lines with
it), join (two straights placed a little off: the ends blend onto a shared row, the bodies stay put; and one at an
angle), junction (a 4-way put in the gap between roads; their ends snap onto its mouths; crosswalks and stop bars
on connect), fit (a straight stretched out, then its widths adjusted along its length to a measured outline,
welded to its junction throughout).

The measured cross-section (DIR/profile.json says where each number came from): lanes from the traffic layer,
the curb offset (the streets' measured curb offsets), the curb's class and height (curbs_measured.json), the
sidewalk's width (network.json's sidewalk runs), the corner radius (the corners' fitted radii, else the NACTO
fallback, flagged), the crown (the lidar from the measured curb feet out), the heave (layout heave.json).

Out: DIR/<piece>_<level>.usda (/template/<piece>/<look> welded meshes, dimos:street:part = the look, the level's
material bound), DIR/templates.json, DIR/profile.json; --page: a self-contained three.js page with the textures.
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from world_builder import rk  # noqa: E402
import street_looks as sl  # noqa: E402

LEVELS = ("low", "medium", "high")
COMPARE = ("curve", "junction_4way")  # the pieces the page's UV comparison shows
R_STANDARD = 4.57  # NACTO Urban Street Design Guide, Corner Radii: 10-15 ft on urban streets (15 ft used)


# ---------------------------------------------------------------------------------------------------- measurement
def measure(sim: Path, network: Path):
    import street_builder as sb
    from lidar_field import LidarField

    live = sim / "live"
    lay = sb.live_ref(live, "layout")
    ldir = lay.parent if lay else sim / "model" / "layout"
    curbs = json.loads((ldir / "curbs_measured.json").read_text())["stretches"]
    src, by = {}, {}
    for c in curbs:
        by.setdefault(c["class"], []).append(c["height"])
    cls = max(("rolled", "vertical", "high"), key=lambda k: len(by.get(k, [])))
    h = float(np.median(by[cls]))
    src["curb"] = f"{cls}: the class with the most measured curb points ({len(by[cls])} of {len(curbs)}), median height {h:.3f} m"
    net = json.loads(network.read_text()) if network.exists() else {"streets": {}, "segments": [], "corners": []}
    lw = [l["width"] for st in net["streets"].values() for l in st.get("lanes", [])]
    lane = float(np.median(lw)) if lw else 3.3
    src["lane"] = f"median of the traffic layer's {len(lw)} lane widths" if lw else "no lanes: 3.3 m"
    offs = [st["open_side_offset_m"] for st in net["streets"].values() if "mirrored" in st.get("open_side_from", "")]
    half = float(np.median(offs)) if offs else lane + 2.4 + rk.GUTTER_W
    src["curb_offset"] = f"median of the streets' measured curb offsets ({', '.join(f'{o:.2f}' for o in offs)})" if offs else "a lane, a 2.4 m parking lane and the gutter"
    sw = [(r["width_m"], r["s"][1] - r["s"][0]) for s in net["segments"] for d in s.get("sides", {}).values() if not d.get("open") for r in d.get("sidewalk_runs", [])]
    side = float(np.average([a for a, _ in sw], weights=[max(b, 0.1) for _, b in sw])) if sw else 3.0
    src["sidewalk"] = f"length-weighted mean of {len(sw)} sidewalk runs (curb back to wall)" if sw else "no measured runs: 3 m"
    rs = [c["radius_m"] for c in net["corners"] if c.get("radius_fitted")]
    R = float(np.median(rs)) if rs else R_STANDARD
    src["radius"] = (f"median of {len(rs)} corner radii fitted to their curb points or the lidar's step (street_builder)" if rs
                     else "FALLBACK: no corner radius fitted; NACTO Urban Street Design Guide, Corner Radii (15 ft)")
    F = LidarField(sim)
    d = np.arange(0.05, half - 0.2, 0.1)
    prof_ = []
    for c in curbs:
        if not c.get("measured") or c["class"] == "flush":
            continue
        at, t = np.array(c["at"]), np.array(c["toward_sidewalk"])
        prof_.append(F.top(at[None] - d[:, None] * t[None]) - c["foot"])
    P = np.array(prof_)
    with np.errstate(all="ignore"):
        med, n_ok = np.nanmedian(P, 0), np.isfinite(P).sum(0)
    ok = (n_ok >= 20) & (d >= rk.GUTTER_W)  # nearer the curb the lidar's blur reaches its top
    cd, cz = d[ok], med[ok]
    if len(cz) >= 5:
        cz = np.array([np.median(cz[max(0, i - 2): i + 3]) for i in range(len(cz))])
    dip = float(cz[0]) if len(cz) else 0.0
    cd, cz = np.r_[0.0, cd], np.r_[0.0, cz]
    src["crown"] = (f"lidar from {len(P)} measured curb feet into the road (0.5 m running median): {cz[-1] * 100:.1f} cm over the foot at {cd[-1]:.1f} m out"
                    if len(cd) > 1 else "no lidar: 2%")
    heave = json.loads((ldir / "heave.json").read_text()) if (ldir / "heave.json").exists() else {"joints": []}
    steps = [j["data_step"] for j in heave["joints"]]
    amp = float(np.median(steps)) if steps else F.noise[0]
    src["heave"] = f"median step at {len(steps)} sidewalk slab joints (layout heave.json)" if steps else "the lidar's cell noise"
    # the two curb kinds: a gutter curb (vertical and high classes), a lip curb (rolled); flush is either dropped
    gut = by.get("vertical", []) + by.get("high", [])
    lip = by.get("rolled", [])
    src["curb_kinds"] = (f"gutter curb {float(np.median(gut)) if gut else 0.15:.3f} m (median of {len(gut)} vertical/high points), "
                         f"lip curb {float(np.median(lip)) if lip else 0.08:.3f} m (median of {len(lip)} rolled points)")
    return {"lane": lane, "half": half, "curb": [cls, h], "gutter_h": float(np.median(gut)) if gut else 0.15, "lip_h": float(np.median(lip)) if lip else 0.08, "side": side, "R": R, "crown": [cd.round(3).tolist(), cz.round(4).tolist()],
            "gutter_dip": max(dip, 0.0), "heave": amp, "sources": src}


def photo_tints(sim: Path):
    """The ground's colours as the layout measured them on the photos (its pieces' median tints, sRGB 0-255):
    road slabs (asphalt), sidewalk slabs, curbs."""
    import street_builder as sb

    lay = sb.live_ref(sim / "live", "layout")
    pieces = json.loads(((lay.parent if lay else sim / "model" / "layout") / "pieces.json").read_text())["pieces"]
    out = {}
    for name, kinds in (("asphalt", ("road_slab",)), ("sidewalk", ("sidewalk_slab",)), ("curb", ("curb", "curb_rolled"))):
        t = [p["tint"] for p in pieces if p["kind"] in kinds]
        if t:
            out[name] = [round(float(v), 1) for v in np.median(np.array(t, float), 0)]
    return out


def side_of(M, kind):
    curb = ("gutter", M.get("gutter_h", 0.15))
    lip = ("lip", M.get("lip_h", 0.08))
    park = max(M["half"] - M["lane"] - rk.GUTTER_W, 0.0)
    return {"none": rk.Side(),
            "shoulder": rk.Side(shoulder=1.2),
            "curb": rk.Side(curb=curb),
            "lip": rk.Side(curb=lip),
            "lip_parking": rk.Side(parking=max(M["half"] - M["lane"] - rk.GUTTER_W, 0.0), curb=lip),
            "parking": rk.Side(parking=park, curb=curb),
            "bike": rk.Side(bike=1.5, parking=park, curb=curb)}[kind]


def prof(M, right="parking", left_="parking", lanes=1, two_way=True):
    crown = (np.array(M["crown"][0]), np.array(M["crown"][1])) if M["crown"][0] else None
    return rk.Profile(([M["lane"]] * lanes, [M["lane"]] * lanes), (side_of(M, right), side_of(M, left_)), two_way, crown, M["gutter_dip"])


def heave_fn(M, level):
    a = 0.0 if level == "low" else M["heave"]

    def z(xy):
        xy = np.atleast_2d(xy)
        x, y = xy[:, 0], xy[:, 1]
        return a * (0.5 * np.sin(x / 1.7 + 0.3) * np.cos(y / 2.3) + 0.3 * np.sin((x + y) / 0.9) + 0.2 * np.cos(x / 0.6 - y / 1.1))
    return z


def finish(pool, strip, p, lv, stop=(False, False), xwalk=(False, False)):
    """Paint on every level (its material differs by level: street_looks)."""
    rk.paint(pool, strip, p, stop, xwalk)
    return strip


def straight(M, lv, pool, p, length=12.0, name="straight"):
    s = rk.extrude(rk.Path2.line((0, 0), (length, 0)), lambda t: p.section(lv), lv, heave_fn(M, lv), name=name)
    rk.emit(pool, s)
    return finish(pool, s, p, lv)


def arms_of(M, degs, profiles):
    return [rk.Arm((np.cos(np.radians(a)), np.sin(np.radians(a))), profiles[k], M["R"], name=f"arm{k}") for k, a in enumerate(degs)]


def with_stubs(M, lv, pool, degs, profiles=None, stub=8.0, xwalk=True):
    profiles = profiles or [prof(M) for _ in degs]
    arms = arms_of(M, degs, profiles)
    z = heave_fn(M, lv)
    j = rk.junction(pool, (0, 0), arms, lv, z)
    for k, a in enumerate(arms):
        m = j["mouths"][k]
        s = rk.extrude(rk.Path2.line(m["s"] * a.u, (m["s"] + stub) * a.u), lambda t, a=a, m=m: a.profile.section(lv, m["counts"]), lv, z, name=f"arm{k}")
        rk.snap(s, "start", m["xyz"])
        rk.emit(pool, s, first=m["ids"])
        finish(pool, s, a.profile, lv, (xwalk, False), (xwalk, False))
    return j


def swept(M, lv, pool, path, name):
    p = prof(M)
    s = rk.emit(pool, rk.extrude(path, lambda t: p.section(lv), lv, heave_fn(M, lv), name=name))
    return finish(pool, s, p, lv)


PIECES = {
    "road_only": lambda M, lv, pool: straight(M, lv, pool, prof(M, "none", "none")),
    "sides_none_one_way": lambda M, lv, pool: straight(M, lv, pool, prof(M, "none", "none", lanes=2, two_way=False)),
    "gutter_curb": lambda M, lv, pool: straight(M, lv, pool, prof(M, "curb", "curb")),
    "lip_curb": lambda M, lv, pool: straight(M, lv, pool, prof(M, "lip", "lip")),
    "sides_shoulder": lambda M, lv, pool: straight(M, lv, pool, prof(M, "shoulder", "shoulder")),
    "sides_parking": lambda M, lv, pool: straight(M, lv, pool, prof(M, "parking", "parking")),
    "sides_bike": lambda M, lv, pool: straight(M, lv, pool, prof(M, "bike", "parking")),
    "curve": lambda M, lv, pool: swept(M, lv, pool, rk.Path2.arc((0, 30), 30, -np.pi / 2, -np.pi / 2 + np.radians(35)), "curve"),
    "spline_curve": lambda M, lv, pool: swept(M, lv, pool, rk.Path2.spline([(0, 0), (12, 1), (24, 6), (36, 7)]), "spline"),
    "junction_4way": lambda M, lv, pool: with_stubs(M, lv, pool, [0, 90, 180, 270]),
    "junction_T": lambda M, lv, pool: with_stubs(M, lv, pool, [0, 90, 180]),
    "junction_Y": lambda M, lv, pool: with_stubs(M, lv, pool, [0, 145, 215]),
    "corner": lambda M, lv, pool: with_stubs(M, lv, pool, [0, 90]),
    "junction_mixed": lambda M, lv, pool: with_stubs(M, lv, pool, [0, 90, 180, 270], [prof(M), prof(M, "none", "none"), prof(M, "curb", "shoulder"), prof(M, "bike", "parking")]),
}


def p_end_cap(M, lv, pool):
    p = prof(M, "curb", "curb")
    s = rk.emit(pool, rk.extrude(rk.Path2.line((0, 0), (8, 0)), lambda t: p.section(lv), lv, heave_fn(M, lv), name="end_cap_street"))
    finish(pool, s, p, lv)
    rk.end_cap(pool, s, p, lv, heave_fn(M, lv))


def p_ramp(M, lv, pool):
    s0, s1, flare = 4.25, 5.75, 1.5  # a 1.5 m ramp, its sides flared over the curb (1:10 for a 15 cm curb)
    base = prof(M, "parking", "curb")
    cnt = base.counts(lv)

    def p_at(s):
        t = 1.0 if s0 <= s <= s1 else max(0.0, 1 - (s0 - s) / flare) if s < s0 else max(0.0, 1 - (s - s1) / flare)
        q = prof(M, "parking", "curb")
        q.sides[1].ramp = t
        return q
    path = rk.Path2.line((0, 0), (10, 0))
    st = rk.extrude(path, lambda s: p_at(s).section(lv, cnt), lv, heave_fn(M, lv), name="curb_ramp", stations=np.r_[path.stations(lv), s0 - flare, s0, s1, s1 + flare])
    rk.emit(pool, st)
    finish(pool, st, base, lv)
    # (the sidewalk's side of the ramp, its slope and its detectable warning strip, is the sidewalk network's)


def p_taper(M, lv, pool):
    a, b = prof(M), prof(M, "curb", "curb")
    L = 20.0
    cnt = {"road": [max(x, y) for x, y in zip(a.counts(lv)["road"], b.counts(lv)["road"])], "side": a.counts(lv)["side"]}
    sa, sbb = a.section(lv, cnt), b.section(lv, cnt)

    def t_at(s):
        x = float(np.clip((s - 5) / 10, 0, 1))
        return x * x * (3 - 2 * x)
    st = rk.extrude(rk.Path2.line((0, 0), (L, 0)), lambda s: rk.blend(sa, sbb, t_at(s)), lv, heave_fn(M, lv), name="taper")
    rk.emit(pool, st)

    def p_at(s):
        q = prof(M)
        for k in (0, 1):
            q.sides[k].parking = a.sides[k].parking * (1 - t_at(s))
        return q
    finish(pool, st, p_at, lv)


def p_curb_change(M, lv, pool):
    """A street whose curbs turn from gutter curbs to lip curbs over 4 m (the same slots, blended)."""
    a, b = prof(M), prof(M, "lip_parking", "lip_parking")
    cnt = a.counts(lv)
    sa, sbb = a.section(lv, cnt), b.section(lv, cnt)

    def t_at(s):
        x = float(np.clip((s - 8) / 4, 0, 1))
        return x * x * (3 - 2 * x)
    path = rk.Path2.line((0, 0), (20, 0))
    st = rk.extrude(path, lambda s: rk.blend(sa, sbb, t_at(s)), lv, heave_fn(M, lv), name="curb_change", stations=np.r_[path.stations(lv), 8, 9, 10, 11, 12])
    rk.emit(pool, st)
    finish(pool, st, a, lv)


PIECES.update({"curb_change": p_curb_change, "end_cap": p_end_cap, "curb_ramp": p_ramp, "taper": p_taper})


# ---------------------------------------------------------------------------------------------------- demos
def snapf(pool, caption="", shared=(), lines=(), handles=(), uv=True, dec=3, path_uv=False):
    V = np.array(pool.V, float)
    f, uv_ = {}, {}
    for (a, b, c, lk), st in zip(pool.F, pool.ST):
        f.setdefault(lk, []).append([a, b, c])
        uv_.setdefault(lk, []).append([tuple(pool.V[q][:2]) for q in (a, b, c)] if lk in sl.WORLD_UV else st)
    return {"v": np.round(V.ravel(), dec).tolist(), "f": {k: np.array(v).ravel().tolist() for k, v in f.items()},
            "uv": {k: np.round(np.array(v_, float), 2).ravel().tolist() for k, v_ in uv_.items()} if uv else {},
            "var": np.round(sl.variation(V[:, :2]) if len(V) else np.zeros(0), 3).tolist(),
            **({"uvp": {k: np.round(np.array([st for (a_, b_, c_, l_), st in zip(pool.F, pool.ST) if l_ == k], float), 2).ravel().tolist() for k in f}} if path_uv else {}),
            "shared": [int(i) for i in shared], "caption": caption, "tris": len(pool.F),
            "lines": [{"xyz": np.round(np.asarray(l["xyz"], float), 3).ravel().tolist(), "color": l["color"], "dashed": l.get("dashed", False)} for l in lines],
            "handles": np.round(np.asarray(handles, float), 3).ravel().tolist()}


def demo_stretch(M, lv="medium"):
    """A road dragged out from an anchor along a spline: every frame the same sweep of the path so far."""
    p = prof(M)
    full = rk.Path2.spline([(0, 0), (12, 1), (24, 7), (34, 14), (40, 24)])
    frames = []
    for L in list(np.linspace(1.0, full.length, 12)) + [full.length] * 5:
        pool = rk.Pool()
        k = int(np.searchsorted(full.s, L))
        path = rk.Path2(np.r_[full.xy[:k], full.at(L)])
        s = rk.emit(pool, rk.extrude(path, lambda t: p.section(lv), lv, heave_fn(M, lv), name="road"))
        finish(pool, s, p, lv)
        ctrl = [{"xyz": np.c_[path.xy, np.full(len(path.xy), 0.25)], "color": "#22d3ee"}]
        ends = [np.r_[path.xy[0], 0.3], np.r_[path.xy[-1], 0.3]]
        frames.append(snapf(pool, uv=False, dec=2, caption=f"stretch: the road swept from its anchor along the drag path, {path.length:.1f} m", lines=ctrl, handles=ends))
    return frames


def demo_join(M, lv="medium", angle=0.0):
    """Two straights placed from data a little off (a gap on one side, an overlap on the other, a height step); the
    ends blend onto their average row over 20x the move, the bodies stay put; welded at the end."""
    p = prof(M)
    frames = []
    th = np.radians(angle)
    d = np.array([np.cos(th), np.sin(th)])
    zb = heave_fn(M, lv)
    for t in [0.0] * 4 + list(np.linspace(0, 1, 10)) + [1.0] * 6:
        pool = rk.Pool()
        a = rk.extrude(rk.Path2.line((0, 0), (12, 0)), lambda s: p.section(lv), lv, zb, name="A")
        o = np.array([12.12, 0.22])
        b = rk.extrude(rk.Path2.line(o, o + 12 * d), lambda s: p.section(lv), lv, lambda xy: zb(xy) + 0.04, name="B")
        r = rk.join(a, b, t=t)
        welded = t >= 1
        rk.emit(pool, a)
        rk.emit(pool, b, first=a["ids"][-1] if welded else None)
        finish(pool, a, p, lv)
        finish(pool, b, p, lv)
        bf, af = r["before"], r["after"]
        cap = (f"join{' at %.0f deg' % angle if angle else ''}: before: gap {bf['gap_m'] * 100:.0f} cm, overlap {bf['overlap_m'] * 100:.0f} cm, "
               f"across {bf['across_m'] * 100:.0f} cm, step {bf['height_m'] * 100:.0f} cm; now: gap {abs(af['gap_m']) * 100:.0f}, overlap {abs(af['overlap_m']) * 100:.0f}, "
               f"across {af['across_m'] * 100:.0f}, step {af['height_m'] * 100:.0f} cm" + ("; welded (shared row marked)" if welded else ""))
        frames.append(snapf(pool, uv=False, dec=2, caption=cap, shared=a["ids"][-1] if welded else []))
    return frames


def demo_junction(M, lv="medium"):
    """Roads already stretched with a gap; a 4-way put in it; each road's end snaps onto its mouth (blended back
    like a join); crosswalks and stop bars on connect."""
    degs = [0, 90, 180, 270]
    zb = heave_fn(M, lv)
    frames = []
    for phase, t in [("gap", 0.0)] * 4 + [("placed", 0.0)] * 4 + [("snap", x) for x in np.linspace(0, 1, 7)] + [("done", 1.0)] * 6:
        pool = rk.Pool()
        arms = arms_of(M, degs, [prof(M) for _ in degs])
        j = rk.junction(pool, (0, 0), arms, lv, zb) if phase != "gap" else None
        shared = []
        for k, a in enumerate(arms):
            m_s = j["mouths"][k]["s"] if j else 10.3
            jitter = [0.15, -0.2, 0.1, -0.12][k]
            p0 = (m_s + 0.6) * a.u + jitter * rk.left(a.u)
            s = rk.extrude(rk.Path2.line(p0, p0 + 14 * a.u), lambda x, a=a: a.profile.section(lv), lv, zb, name=f"road{k}")
            done = phase == "done"
            if j:
                rk.snap(s, "start", j["mouths"][k]["xyz"], t)
            rk.emit(pool, s, first=j["mouths"][k]["ids"] if done else None)
            finish(pool, s, a.profile, lv, (done, False), (done, False))
            if done:
                shared += j["mouths"][k]["ids"]
        cap = {"gap": "junction: roads end short of the crossing (overlapping roads never make a junction)",
               "placed": "junction: a 4-way piece put in the gap, its mouths from the arms' profiles",
               "snap": f"junction: each road's end snapping onto its mouth ({t * 100:.0f}%), the body staying put",
               "done": "junction: connected, the ends are the mouths' vertices (marked); crosswalks and stop bars on connect"}[phase]
        frames.append(snapf(pool, uv=False, dec=2, caption=cap, shared=shared))
    return frames


def demo_fit(M, lv="medium"):
    """A street stretched from a junction's mouth; then its widths adjust along its length (a width profile: the
    right curb pulled in to a pinch, the left out to a bulb-out and back) to a measured outline (dashed), welded to
    the junction throughout; its lines and sides follow."""
    zb = heave_fn(M, lv)
    frames = []
    L = 24.0
    # the measured outline as each curb's change from the profile, along the street (here a made-up measurement)
    d_right = lambda s: float(np.interp(s, [0, 6, 10, 14, 24], [0, 0, -0.8, 0, 0]))
    d_left = lambda s: float(np.interp(s, [0, 8, 12, 16, 24], [0, 0, 1.2, 0, 0]))
    base = prof(M)
    for phase, t in [("stretch", x) for x in np.linspace(0.1, 1, 7)] + [("fit", x) for x in np.linspace(0, 1, 8)] + [("done", 1.0)] * 6:
        pool = rk.Pool()
        arms = arms_of(M, [0, 90, 180], [prof(M) for _ in range(3)])
        j = rk.junction(pool, (0, 0), arms, lv, zb)
        m = j["mouths"][0]
        length = L * (t if phase == "stretch" else 1.0)
        k_fit = 0.0 if phase == "stretch" else t

        def p_at(s):
            q = prof(M)
            q.sides[0].parking = max(base.sides[0].parking + k_fit * d_right(s), 0.0)
            q.sides[1].parking = max(base.sides[1].parking + k_fit * d_left(s), 0.0)
            q.half = tuple(sum(q.lanes[k]) + q.sides[k].parking + q.sides[k].bike + q.sides[k].shoulder + (rk.GUTTER_W if q.sides[k].gutter else 0) for k in range(2))
            return q
        s = rk.extrude(rk.Path2.line(m["s"] * arms[0].u, (m["s"] + length) * arms[0].u), lambda x: p_at(x).section(lv, m["counts"]), lv, zb, name="street")
        rk.emit(pool, s, first=m["ids"])
        finish(pool, s, p_at, lv, (True, False), (True, False))
        for k in (1, 2):
            mk = j["mouths"][k]
            sk = rk.emit(pool, rk.extrude(rk.Path2.line(mk["s"] * arms[k].u, (mk["s"] + 6) * arms[k].u), lambda x, k=k, mk=mk: arms[k].profile.section(lv, mk["counts"]), lv, zb, name=f"arm{k}"), first=mk["ids"])
            finish(pool, sk, arms[k].profile, lv, (True, False), (True, False))
        ss = np.linspace(0, L, 80)
        outline = []
        for off in (np.array([-(base.half[0] + d_right(x)) for x in ss]), np.array([base.half[1] + d_left(x) for x in ss])):
            xy = (m["s"] + ss)[:, None] * arms[0].u[None] + off[:, None] * rk.left(arms[0].u)[None]
            outline.append({"xyz": np.c_[xy, np.full(len(xy), 0.3)], "color": "#f97316", "dashed": True})
        cap = {"stretch": f"fit: a street stretched from the junction's mouth ({length:.0f} m)",
               "fit": f"fit: its curb lines moving onto the measured outline (dashed), {k_fit * 100:.0f}%",
               "done": "fit: a pinch and a bulb-out from the data; lines and sides follow; welded to the junction (marked)"}[phase]
        frames.append(snapf(pool, uv=False, dec=2, caption=cap, shared=m["ids"], lines=outline))
    return frames


# ---------------------------------------------------------------------------------------------------- out
def write_usd(path: Path, piece: str, level: str, pool, doc: str):
    """The piece's welded mesh, one Mesh per look, the level's material bound (street_looks), st in the look's
    repeats (metres / tile)."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

    if path.exists():
        path.unlink()
    st = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
    st.SetMetadata("metersPerUnit", 1.0)
    root = UsdGeom.Xform.Define(st, "/template")
    st.SetDefaultPrim(root.GetPrim())
    st.GetRootLayer().documentation = doc
    V = np.array(pool.V, np.float32)
    looks = sl.LOOKS[level]
    for look in sorted({f[3] for f in pool.F}):
        idx = [k for k, f in enumerate(pool.F) if f[3] == look]
        F = [pool.F[k] for k in idx]
        used = sorted({i for f in F for i in f[:3]})
        remap = {i: k for k, i in enumerate(used)}
        m = UsdGeom.Mesh.Define(st, f"/template/{piece}/{look}")
        m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(V[used]))
        m.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(F)))
        m.CreateFaceVertexIndicesAttr(Vt.IntArray([remap[i] for f in F for i in f[:3]]))
        m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        spec = looks.get(look) or sl.LOOKS["low"].get(look) or {"tint": (0.5, 0.5, 0.5)}
        tile = 1.0 if look == "decal_stain" else spec.get("tile_m", 1.0)
        if look in sl.WORLD_UV:
            stv = np.array([pool.V[q][:2] for k in idx for q in pool.F[k][:3]], np.float32) / tile
        else:
            stv = np.array([q for k in idx for q in pool.ST[k]], np.float32) / tile
        pv = UsdGeom.PrimvarsAPI(m)
        pv.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying).Set(Vt.Vec2fArray.FromNumpy(stv))
        pv.CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.constant).Set(Vt.Vec3fArray([Gf.Vec3f(*spec["tint"])]))
        # the long, shapeless brightness variation (street_looks.variation) per vertex, multiplied into the texture
        var = sl.variation(V[used][:, :2].astype(float)).astype(np.float32)
        pv.CreatePrimvar("variation", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex).Set(Vt.Vec3fArray.FromNumpy(np.repeat(var[:, None], 3, 1)))
        m.GetPrim().CreateAttribute("dimos:street:part", Sdf.ValueTypeNames.String).Set(look)
        mp = f"/template/Looks/{look}"
        mat = UsdShade.Material.Define(st, mp)
        sh = UsdShade.Shader.Define(st, f"{mp}/surface")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        tex_file = spec.get("color") or spec.get("detail")
        if tex_file:
            uv = UsdShade.Shader.Define(st, f"{mp}/uv")
            uv.CreateIdAttr("UsdPrimvarReader_float2")
            uv.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
            uvo = uv.CreateOutput("result", Sdf.ValueTypeNames.Float2)

            def tex(key, f, raw):
                t = UsdShade.Shader.Define(st, f"{mp}/{key}")
                t.CreateIdAttr("UsdUVTexture")
                t.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(f))
                if raw:
                    t.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
                t.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
                t.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
                t.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uvo)
                return t
            c = tex("color", tex_file, False)
            if spec.get("alpha"):
                c.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*spec["tint"], 1.0))
            else:
                vr = UsdShade.Shader.Define(st, f"{mp}/variation")
                vr.CreateIdAttr("UsdPrimvarReader_float3")
                vr.CreateInput("varname", Sdf.ValueTypeNames.String).Set("variation")
                vr.CreateInput("fallback", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(1, 1, 1))
                c.CreateInput("scale", Sdf.ValueTypeNames.Float4).ConnectToSource(vr.CreateOutput("result", Sdf.ValueTypeNames.Float3))
            sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(c.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
            if spec.get("alpha"):
                sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(c.CreateOutput("a", Sdf.ValueTypeNames.Float))
            if spec.get("normal"):
                nm = tex("normal", spec["normal"], True)
                nm.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
                nm.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
                sh.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(nm.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
            if spec.get("roughness"):
                ro = tex("roughness", spec["roughness"], True)
                sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(ro.CreateOutput("r", Sdf.ValueTypeNames.Float))
            else:
                sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.7)
        else:
            sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*spec["tint"]))
            sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.85)
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
    st.GetRootLayer().Save()


def textures_for_page():
    """Every texture a level uses, downscaled (medium 512 px, high 1024 px; with alpha as PNG, else JPEG) as data
    URIs, and each look's material per level for three.js."""
    import cv2

    uris, mats = {}, {}
    for lv in LEVELS:
        mats[lv] = {}
        for look, spec in sl.LOOKS[lv].items():
            m = {"tint": spec["tint"], "tile": 1.0 if look == "decal_stain" else spec.get("tile_m", 1.0), "alpha": bool(spec.get("alpha") or spec.get("alpha_from_luma")),
                 "detail": bool(spec.get("detail")), "luma_alpha": bool(spec.get("alpha_from_luma"))}
            for key in ("color", "detail", "normal", "roughness"):
                f = spec.get(key)
                if not f:
                    continue
                # the preview's size: medium 512 px, high 1024 (the slab sidewalks 2048: their joints are mm wide)
                size = 2048 if Path(f).name.startswith(("sidewalk_hi", "sidewalk_normal")) else (512 if lv == "medium" else 1024)
                k = f"{Path(f).parent.name}/{Path(f).name}@{size}"
                if k not in uris:
                    img = cv2.imread(f, cv2.IMREAD_UNCHANGED)
                    img = cv2.resize(img, (size, max(1, int(size * img.shape[0] / img.shape[1]))), interpolation=cv2.INTER_AREA)
                    alpha = img.ndim == 3 and img.shape[2] == 4
                    ok, buf = cv2.imencode(".png" if alpha else ".jpg", img, [] if alpha else [cv2.IMWRITE_JPEG_QUALITY, 70])
                    uris[k] = f"data:image/{'png' if alpha else 'jpeg'};base64," + base64.b64encode(buf.tobytes()).decode()
                m["map" if key in ("color", "detail") else key] = k
            mats[lv][look] = m
    return uris, mats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sim_live", type=Path)
    ap.add_argument("--out", type=Path, default=Path.home() / ".cache" / "recording2sim" / "templates" / "street")
    ap.add_argument("--network", type=Path)
    ap.add_argument("--page", type=Path)
    ap.add_argument("--no-demos", action="store_true")
    a = ap.parse_args()
    sim = a.sim_live.resolve()
    M = measure(sim, a.network or sim / "verify" / "street_builder" / "network.json")
    sl.make_textures(photo_rgb=photo_tints(sim))
    a.out.mkdir(parents=True, exist_ok=True)
    for old in a.out.glob("*.usda"):
        old.unlink()
    (a.out / "profile.json").write_text(json.dumps(M, indent=1))
    pieces, summary = {}, {}
    for piece, fn in PIECES.items():
        pieces[piece] = {}
        for lv in LEVELS:
            pool = rk.Pool()
            fn(M, lv, pool)
            bad = pool.open_inside()
            ground = sum(1 for f in pool.F if not rk.is_overlay(f[3]))
            doc = f"street template {piece} at {lv} (street_templates.py, road_kit.py, street_looks.py): {ground} ground triangles, {len(pool.F) - ground} paint/decal, {len(pool.V)} vertices, {len(bad)} open edges inside"
            write_usd(a.out / f"{piece}_{lv}.usda", piece, lv, pool, doc)
            s = snapf(pool, path_uv=(lv == "high" and piece in COMPARE))
            s.update(vertices=len(pool.V), inner_open=len(bad), ground=ground)
            pieces[piece][lv] = s
            summary.setdefault(piece, {})[lv] = {"ground_triangles": ground, "overlay_triangles": len(pool.F) - ground, "vertices": len(pool.V), "open_inside": len(bad)}
            print(f"{piece:20s} {lv:6s} {ground:6d} ground + {len(pool.F) - ground:5d} paint/decal tris, open edges inside: {len(bad)}", flush=True)
    (a.out / "templates.json").write_text(json.dumps({"profile": "profile.json", "pieces": summary}, indent=1))
    demos = {} if a.no_demos else {"stretch": demo_stretch(M), "join": demo_join(M), "join at an angle": demo_join(M, angle=4.0),
                                   "junction": demo_junction(M), "fit": demo_fit(M)}
    src = M["sources"]
    summary_txt = (f"lanes {M['lane']:.1f} m, curb face {M['half']:.2f} m from the axis, {M['curb'][0]} curb {M['curb'][1] * 100:.1f} cm, sidewalk {M['side']:.2f} m, "
                   f"corner radius {M['R']:.2f} m{' (FALLBACK: NACTO 15 ft, no corner fitted)' if 'FALLBACK' in src['radius'] else ' (fitted)'}, "
                   f"crown {M['crown'][1][-1] * 100 if M['crown'][1] else 0:.0f} cm over {M['crown'][0][-1] if M['crown'][0] else 0:.1f} m, heave {M['heave'] * 1000:.0f} mm")
    if a.page:
        uris, mats = textures_for_page()
        packed = {}
        for name, frames in demos.items():
            uniq, seq, seen = [], [], {}
            for fr in frames:
                k = json.dumps(fr, sort_keys=True)
                if k not in seen:
                    seen[k] = len(uniq)
                    uniq.append(fr)
                seq.append(seen[k])
            packed[name] = {"frames": uniq, "seq": seq}
        data = {"order": list(PIECES), "pieces": pieces, "demos": packed, "summary": summary_txt, "uris": uris, "mats": mats, "close": "sides_parking", "compare": list(COMPARE),
                "compare_note": "Asphalt is textured in the plan's own frame on purpose: it has no direction, and it runs on unbroken across junctions. The curbs, gutters and paint follow the path."}
        a.page.write_text((HERE / "street_templates_page.html").read_text().replace("__DATA__", json.dumps(data, separators=(",", ":"))))
        print(a.page, f"{a.page.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
