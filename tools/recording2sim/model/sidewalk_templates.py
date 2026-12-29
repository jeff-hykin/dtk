"""The sidewalk kind's template pieces at low, medium and high detail, and demos of laying them, made by
sidewalk_kit.py on the spline core (spline_kit.py): the same sweep, join, node and weld as the roads, only the
profile and its edge rules differ. Writing this kind was configuration on the core: a profile class, its edges,
its materials (street_looks.py: the slab texture carries the scored joints).

    PY sidewalk_templates.py SIM_LIVE [--out DIR] [--page PAGE.html]

Pieces: a path on its own (both edges meet the ground), a curve and a spline path, a walk with its own curb, a
median walk (curbs both sides), a curb ramp, an end, a width taper, plazas (3-way, 4-way, one mixing curbed and
open arms), and a road corner without and with a sidewalk network joined to its curbs (the sidewalk wraps the
curb return). Demos: stretch (a walk drawn out along a spline), join (two walks placed a little off, the seam
closed), along a road (a sidewalk placed beside a road's curbs snapping onto their backs), width along a road (its
own width changing while joined, the curb unmoved), plaza (walks snapping onto a plaza's mouths).

Numbers: the walk's width is the scene's measured sidewalk width (street_templates.measure: network.json's runs),
the curb its measured class and height; the plaza corners turn at the walk's own width (a corner rounded by the
path it carries); the cross slope ADA's 1:48 (2%) toward the curb.

Out: DIR/<piece>_<level>.usda, DIR/templates.json; --page: a self-contained three.js page.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from world_builder import core, rk, sk  # noqa: E402
import street_looks as sl  # noqa: E402
import street_templates as stt  # noqa: E402

LEVELS = ("low", "medium", "high")


def walk(M, right="open", left_="open", width=None, ramp=0.0):
    w = (width or M["side"]) / 2
    e = lambda kind, r=0.0: sk.Edge(kind, tuple(M["curb"]), True, r) if kind == "curb" else sk.Edge(kind)
    return sk.WalkProfile((w, w), (e(right, ramp), e(left_)))


def heave(M, lv):
    return stt.heave_fn(M, lv)


def path_piece(M, lv, pool, prof, path, name):
    s = core.extrude(path, lambda t: prof.section(lv), lv, heave(M, lv), name=name)
    core.emit(pool, s)
    return s


def plaza(M, lv, pool, degs, profiles, stub=5.0):
    z = heave(M, lv)
    arms = [core.Arm((np.cos(np.radians(a)), np.sin(np.radians(a))), p, min(p.width) * 2, name=f"walk{k}") for k, (a, p) in enumerate(zip(degs, profiles))]
    j = core.junction(pool, (0, 0), arms, lv, z, name="plaza")
    for k, a in enumerate(arms):
        m = j["mouths"][k]
        s = core.extrude(core.Path2.line(m["s"] * a.u, (m["s"] + stub) * a.u), lambda t, a=a, m=m: a.profile.section(lv, m["counts"]), lv, z, name=f"walk{k}")
        core.snap(s, "start", m["xyz"])
        core.emit(pool, s, first=m["ids"])
    return j


def p_ramp(M, lv, pool):
    s0, s1, flare = 3.25, 4.75, 1.5
    cnt = walk(M, "curb").counts(lv)

    def p_at(s):
        t = 1.0 if s0 <= s <= s1 else max(0.0, 1 - (s0 - s) / flare) if s < s0 else max(0.0, 1 - (s - s1) / flare)
        return walk(M, "curb", ramp=t)
    path = core.Path2.line((0, 0), (8, 0))
    st = core.extrude(path, lambda s: p_at(s).section(lv, cnt), lv, heave(M, lv), name="ramp", stations=np.r_[path.stations(lv), s0 - flare, s0, s1, s1 + flare])
    core.emit(pool, st)
    o0 = -walk(M).width[0]
    P = [core._at(st, s0, o0), core._at(st, s1, o0), core._at(st, s1, o0 + 0.61), core._at(st, s0, o0 + 0.61)]
    for q in P:
        q[2] += 0.003
    pool.free_quad(P, "warning")


def p_end(M, lv, pool):
    p = walk(M)
    s = path_piece(M, lv, pool, p, core.Path2.line((0, 0), (6, 0)), "walk")
    core.end_cap(pool, s, p, lv, heave(M, lv))


def road_corner(M, lv, pool, degs=(0, 90), stub=8.0):
    """A road junction (curbs, no sidewalk: the road's), its arms' stubs; returns (junction, stub strips, arms)."""
    z = heave(M, lv)
    arms = stt.arms_of(M, list(degs), [stt.prof(M, "parking", "parking") for _ in degs])
    j = rk.junction(pool, (0, 0), arms, lv, z)
    strips = []
    for k, a in enumerate(arms):
        m = j["mouths"][k]
        s = rk.extrude(rk.Path2.line(m["s"] * a.u, (m["s"] + stub) * a.u), lambda t, a=a, m=m: a.profile.section(lv, m["counts"]), lv, z, name=f"road{k}")
        rk.emit(pool, s, first=m["ids"])
        stt.finish(pool, s, a.profile, lv, (True, False), (True, False))
        strips.append(s)
    return j, strips, arms


def curb_hosts(j, strips):
    """The curb-back columns a sidewalk network runs along, one list per block (a corner's region): arm a's left
    side from its stub's far end in to the mouth, the corner, arm b's right side out (the walk on their right)."""
    out = []
    for c in j["corners"]:
        if not c["curbed"]:
            continue
        a, b = c["arms"]
        sa, sb = strips[a], strips[b]
        ia, ib = sa["names"].index("L_back"), sb["names"].index("R_back")
        col_a = [r[ia] for r in sa["ids"]][::-1]
        ic = c["names"].index("back")
        icb = c["names_b"].index("back")
        col_c = [r[ic] for r in c["rows"][:-1]] + [c["rows"][-1][icb]]
        col_b = [r[ib] for r in sb["ids"]]
        out.append([col_a, col_c, col_b])
    return out


def walk_network(M, lv, pool, j, strips, error=None, t=1.0, width_at=None):
    """The sidewalk network along the road's curb backs, one run per block; width_at(block, s) -> the walk's width
    there (its own width profile), else the measured width."""
    V = lambda ids: np.array([pool.V[i] for i in ids])
    made = []
    for bi, block in enumerate(curb_hosts(j, strips)):
        hosts = [(ids, V(ids), -1) for ids in block]
        prof = (lambda k, b=bi: (lambda s_: walk(M, "joined", width=width_at(b, s_)))) if width_at else (lambda k: walk(M, "joined"))
        made += sk.along_network(pool, hosts, prof, lv, error=error, t=t)
    return made


def p_width_taper(M, lv, pool):
    """A walk whose own width changes along it (a width profile: 4.5 m narrowing to 2 m and back)."""
    w0 = M["side"]
    cnt = walk(M).counts(lv)
    wid = lambda s: float(np.interp(s, [0, 3, 7, 10], [w0, w0, 2.0, 2.0]))
    st = core.extrude(core.Path2.line((0, 0), (12, 0)), lambda s: walk(M, width=wid(s)).section(lv, cnt), lv, heave(M, lv), name="taper",
                      stations=np.r_[core.Path2.line((0, 0), (12, 0)).stations(lv), 3, 7])
    core.emit(pool, st)


def p_ramp_by_road(M, lv, pool):
    """A curb ramp where a sidewalk meets a road: the road's curb lowered to flush over 1.5 m with 1:10 flares (the
    curb's own ramp), the sidewalk joined to its back dipping to it and climbing back over 1.2 m (ADA 405.2: 1:12),
    and the detectable warning panel (ADA 705: 0.61 m deep, the ramp's width) set in at the bottom, following the
    curb's line."""
    s0, s1, flare = 6.0, 7.5, 1.5
    z = heave(M, lv)

    def r_at(s):
        return 1.0 if s0 <= s <= s1 else max(0.0, 1 - (s0 - s) / flare) if s < s0 else max(0.0, 1 - (s - s1) / flare)
    base = stt.prof(M, "parking", "parking")
    cnt = base.counts(lv)

    def p_at(s):
        q = stt.prof(M, "parking", "parking")
        q.sides[0].ramp = r_at(s)
        return q
    path = rk.Path2.line((0, 0), (14, 0))
    st = rk.extrude(path, lambda s: p_at(s).section(lv, cnt), lv, z, name="road", stations=np.r_[path.stations(lv), s0 - flare, s0, s1, s1 + flare])
    rk.emit(pool, st)
    stt.finish(pool, st, base, lv)
    ic = st["names"].index("R_back")
    ids = [r[ic] for r in st["ids"]]
    h_full = base.sides[0].curb[1]
    lz = lambda xy: z(xy) + h_full  # the walk's own level: the curb's full height
    w = sk.along_network(pool, [(ids, np.array([pool.V[i] for i in ids]), -1)], lambda k: walk(M, "joined"), lv, level_z=lz)[0]
    # the warning panel on the walk at the ramp's bottom: from the curb's back 0.61 m in, the ramp's width
    col = w["names"].index("R_edge")
    o0 = w["offs"][0][col]
    sgn = 1.0 if w["offs"][0][-1] > o0 else -1.0
    sa = float(np.interp(s0, st["s"], np.arange(len(st["s"]))))
    sb = float(np.interp(s1, st["s"], np.arange(len(st["s"]))))
    ws = w["s"]
    rk.along(pool, w, o0 + sgn * 0.33, 0.61, "warning", s_lo=float(np.interp(sa, np.arange(len(ws)), ws)), s_hi=float(np.interp(sb, np.arange(len(ws)), ws)), up=0.003)


def p_corner_without(M, lv, pool):
    road_corner(M, lv, pool, (0, 90))


def p_corner_with(M, lv, pool):
    j, strips, _ = road_corner(M, lv, pool, (0, 90))
    walk_network(M, lv, pool, j, strips)


def p_4way_with(M, lv, pool):
    j, strips, _ = road_corner(M, lv, pool, (0, 90, 180, 270))
    walk_network(M, lv, pool, j, strips)


PIECES = {
    "path": lambda M, lv, pool: path_piece(M, lv, pool, walk(M), core.Path2.line((0, 0), (10, 0)), "path"),
    "path_curve": lambda M, lv, pool: path_piece(M, lv, pool, walk(M), core.Path2.arc((0, 8), 8, -np.pi / 2, 0.0), "curve"),
    "path_spline": lambda M, lv, pool: path_piece(M, lv, pool, walk(M), core.Path2.spline([(0, 0), (8, 2), (16, 0), (24, 2)]), "spline"),
    "walk_by_road": lambda M, lv, pool: path_piece(M, lv, pool, walk(M, "curb"), core.Path2.line((0, 0), (10, 0)), "walk"),
    "median_walk": lambda M, lv, pool: path_piece(M, lv, pool, walk(M, "curb", "curb", width=2.0), core.Path2.line((0, 0), (10, 0)), "median"),
    "curb_ramp_by_road": p_ramp_by_road,
    "walk_curb_ramp": p_ramp,
    "end": p_end,
    "plaza_3way": lambda M, lv, pool: plaza(M, lv, pool, [0, 120, 240], [walk(M)] * 3),
    "plaza_4way": lambda M, lv, pool: plaza(M, lv, pool, [0, 90, 180, 270], [walk(M)] * 4),
    "plaza_mixed": lambda M, lv, pool: plaza(M, lv, pool, [0, 90, 180, 270], [walk(M, "curb"), walk(M, width=2.0), walk(M, "open", "curb"), walk(M, width=1.5)]),
    "width_taper": p_width_taper,
    "road_corner_without": p_corner_without,
    "road_corner_with": p_corner_with,
    "road_4way_with": p_4way_with,
}


def demo_along(M, lv="medium"):
    """A road 4-way laid; a sidewalk network placed beside its curbs from data (25 cm out, 3 cm high, a little
    turned); its edges snap onto the curbs' backs and its strips join end to end; welded (the shared curb-back
    vertices marked)."""
    frames = []
    for phase, t in [("road", 0.0)] * 3 + [("placed", 0.0)] * 3 + [("snap", x) for x in np.linspace(0, 1, 7)] + [("done", 1.0)] * 5:
        pool = core.Pool()
        j, strips, arms = road_corner(M, lv, pool, (0, 90, 180, 270))
        shared = []
        if phase != "road":
            def err(k, row):
                r = row.copy()
                c = r[:, :2].mean(0)
                out = c / max(np.linalg.norm(c), 1e-6)
                r[:, :2] += 0.25 * out
                r[:, 2] += 0.03
                return r
            made = walk_network(M, lv, pool, j, strips, error=err, t=t if phase != "placed" else 0.0)
            if phase == "done":
                shared = [i for st in made for i in st["host_ids"]]
        cap = {"road": "along: a road junction, its curbs (no sidewalk: the road's edge is the curb's back)",
               "placed": "along: a sidewalk network placed from data beside the curbs (25 cm out, 3 cm high)",
               "snap": f"along: its edges snapping onto the curbs' backs, its strips joining end to end ({t * 100:.0f}%)",
               "done": "along: welded: the sidewalk's street edge is the curb's back (shared vertices marked); its own corner wraps the curb return"}[phase]
        frames.append(stt.snapf(pool, uv=False, dec=2, caption=cap, shared=shared))
    return frames


def demo_stretch(M, lv="medium"):
    p = walk(M)
    full = core.Path2.spline([(0, 0), (8, 3), (14, -2), (22, 2), (28, 9)])
    frames = []
    for L in list(np.linspace(1.0, full.length, 12)) + [full.length] * 5:
        pool = core.Pool()
        k = int(np.searchsorted(full.s, L))
        path = core.Path2(np.r_[full.xy[:k], full.at(L)])
        core.emit(pool, core.extrude(path, lambda t: p.section(lv), lv, heave(M, lv), name="walk"))
        frames.append(stt.snapf(pool, uv=False, dec=2, caption=f"stretch: a walk drawn from its anchor along the drag path, {path.length:.1f} m",
                                lines=[{"xyz": np.c_[path.xy, np.full(len(path.xy), 0.2)], "color": "#22d3ee"}], handles=[np.r_[path.xy[0], 0.25], np.r_[path.xy[-1], 0.25]]))
    return frames


def demo_join(M, lv="medium"):
    p = walk(M, "curb")
    frames = []
    zb = heave(M, lv)
    for t in [0.0] * 4 + list(np.linspace(0, 1, 10)) + [1.0] * 6:
        pool = core.Pool()
        a = core.extrude(core.Path2.line((0, 0), (8, 0)), lambda s: p.section(lv), lv, zb, name="A")
        b = core.extrude(core.Path2.line((8.08, 0.12), (16, 0.6)), lambda s: p.section(lv), lv, lambda xy: zb(xy) + 0.02, name="B")
        r = core.join(a, b, t=t)
        welded = t >= 1
        core.emit(pool, a)
        core.emit(pool, b, first=a["ids"][-1] if welded else None)
        bf, af = r["before"], r["after"]
        cap = (f"join: before: gap {bf['gap_m'] * 100:.0f} cm, across {bf['across_m'] * 100:.0f} cm, step {bf['height_m'] * 100:.0f} cm; "
               f"now: gap {abs(af['gap_m']) * 100:.0f}, across {af['across_m'] * 100:.0f}, step {af['height_m'] * 100:.0f} cm" + ("; welded" if welded else ""))
        frames.append(stt.snapf(pool, uv=False, dec=2, caption=cap, shared=a["ids"][-1] if welded else []))
    return frames


def demo_plaza(M, lv="medium"):
    degs = [0, 90, 200]
    zb = heave(M, lv)
    frames = []
    for phase, t in [("gap", 0.0)] * 3 + [("placed", 0.0)] * 3 + [("snap", x) for x in np.linspace(0, 1, 7)] + [("done", 1.0)] * 5:
        pool = core.Pool()
        profs = [walk(M, "curb"), walk(M), walk(M, "open", "curb")]
        arms = [core.Arm((np.cos(np.radians(a)), np.sin(np.radians(a))), pr, min(pr.width) * 2) for a, pr in zip(degs, profs)]
        j = core.junction(pool, (0, 0), arms, lv, zb, name="plaza") if phase != "gap" else None
        shared = []
        for k, a in enumerate(arms):
            m_s = j["mouths"][k]["s"] if j else 4.0
            p0 = (m_s + 0.4) * a.u + [0.1, -0.12, 0.08][k] * core.left(a.u)
            s = core.extrude(core.Path2.line(p0, p0 + 8 * a.u), lambda x, a=a: a.profile.section(lv), lv, zb, name=f"walk{k}")
            done = phase == "done"
            if j:
                core.snap(s, "start", j["mouths"][k]["xyz"], t)
            core.emit(pool, s, first=j["mouths"][k]["ids"] if done else None)
            if done:
                shared += j["mouths"][k]["ids"]
        cap = {"gap": "plaza: three walks end short of each other", "placed": "plaza: a node put in the gap, its mouths from the walks' profiles (curbs carried round, open edges turned)",
               "snap": f"plaza: each walk's end snapping onto its mouth ({t * 100:.0f}%)", "done": "plaza: connected, the walks' ends are the mouths' vertices (marked)"}[phase]
        frames.append(stt.snapf(pool, uv=False, dec=2, caption=cap, shared=shared))
    return frames


def demo_width(M, lv="medium"):
    """A sidewalk joined to a road's curbs; one block's walk widens along its run (to 7.5 m past the corner, then
    back), the other blocks' stay; the curb never moves; joined throughout (the shared curb-back vertices marked)."""
    frames = []
    w0 = M["side"]
    for t in [0.0] * 3 + list(np.linspace(0, 1, 9)) + [1.0] * 4 + list(np.linspace(1, 0, 6)):
        pool = core.Pool()
        j, strips, arms = road_corner(M, lv, pool, (0, 90, 180, 270))
        width_at = lambda b, s: w0 + (t * 3.0 * float(np.interp(s, [0, 5, 11, 17, 30], [0, 0, 1, 0, 0])) if b == 0 else 0.0)
        made = walk_network(M, lv, pool, j, strips, width_at=width_at)
        shared = [i for st in made for i in st["host_ids"]]
        frames.append(stt.snapf(pool, uv=False, dec=2, caption=f"width: one block's sidewalk widening along its run, {w0 + 3 * t:.1f} m at its widest; the curb stays put, the join holds (shared curb-back vertices marked)", shared=shared))
    return frames


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sim_live", type=Path)
    ap.add_argument("--out", type=Path, default=Path.home() / ".cache" / "recording2sim" / "templates" / "sidewalk")
    ap.add_argument("--network", type=Path)
    ap.add_argument("--page", type=Path)
    a = ap.parse_args()
    sim = a.sim_live.resolve()
    sl.make_textures(photo_rgb=stt.photo_tints(sim))
    M = stt.measure(sim, a.network or sim / "verify" / "street_builder" / "network.json")
    a.out.mkdir(parents=True, exist_ok=True)
    for old in a.out.glob("*.usda"):
        old.unlink()
    pieces, summary = {}, {}
    for piece, fn in PIECES.items():
        pieces[piece] = {}
        for lv in LEVELS:
            pool = core.Pool()
            fn(M, lv, pool)
            bad = pool.open_inside()
            ground = sum(1 for f in pool.F if not core.is_overlay(f[3]))
            stt.write_usd(a.out / f"{piece}_{lv}.usda", piece, lv, pool, f"sidewalk template {piece} at {lv} (sidewalk_templates.py, sidewalk_kit.py on spline_kit.py): {ground} ground triangles, {len(bad)} open edges inside")
            s = stt.snapf(pool, path_uv=(lv == "high" and piece in ("path_curve", "plaza_3way")))
            s.update(vertices=len(pool.V), inner_open=len(bad), ground=ground)
            pieces[piece][lv] = s
            summary.setdefault(piece, {})[lv] = {"ground_triangles": ground, "vertices": len(pool.V), "open_inside": len(bad)}
            print(f"{piece:14s} {lv:6s} {ground:6d} ground tris, open edges inside: {len(bad)}", flush=True)
    (a.out / "templates.json").write_text(json.dumps({"pieces": summary}, indent=1))
    demos = {"stretch": demo_stretch(M), "join": demo_join(M), "along a road": demo_along(M), "width along a road": demo_width(M), "plaza": demo_plaza(M)}
    if a.page:
        uris, mats = stt.textures_for_page()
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
        data = {"order": list(PIECES), "pieces": pieces, "demos": packed, "uris": uris, "mats": mats, "close": "path",
                "close_cam": {"pos": [0.5, 0.6, 1.4], "target": [5.0, -0.5, 0.0]},
                "compare": ["path_curve", "plaza_3way"], "close2": "curb_ramp_by_road", "close2_cam": {"pos": [4.0, -14.5, 2.6], "target": [6.8, -9.0, 0.0]},
                "title": "Sidewalk template pieces",
                "intro": ("The sidewalk kind on the same spline core as the roads: a walkway swept along its own path, independent of any road, its edges "
                          "meeting the ground or dropping over a curb to a road beside it; plazas made from their arms' cross-sections; ends joined with no seam. "
                          "Low is flat colour, medium a tiling colour texture with its scored joints, high the full PBR set. Beside a road the sidewalk is laid along the curb's back and joined to it; the road owns its curb. Drag a view to orbit."),
                "summary": f"walk {M['side']:.2f} m wide (the scene's sidewalk runs), {M['curb'][0]} curb {M['curb'][1] * 100:.1f} cm, cross slope 2% to the curb (ADA 1:48), plaza corners at the walk's width"}
        a.page.write_text((HERE / "street_templates_page.html").read_text().replace("__DATA__", json.dumps(data, separators=(",", ":"))))
        print(a.page, f"{a.page.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
