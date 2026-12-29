"""Road markings for a live recording2sim scene, as one USD layer (scene_ws.py `put markings`): lane lines, centre
lines, edge lines, parking-lane lines, bike lanes, crosswalks (zebra or ladder) and stop lines, laid where the street
says they are even where the camera barely saw them.

    PY road_markings.py SIM_LIVE OUT.usda [--geo GEO] [--reach 40]   # then: scene_ws.py SIM_LIVE put markings OUT.usda
    (scene_ws.py reruns it after every layout or traffic publish; --stencil specs are kept in model/markings.json)

Every line runs along its street's OSM centreline, the lane plan laid across the built road: each edge where the
street layer's asphalt meets its gutter or curb, its bays and driveways opened away and smoothed along the street, the
OSM ways of one street chained into one run so its lines never break or jog at a way's join.

Where each street's paint goes comes from, strongest first:
  - the curbs (model/ground/curbs.json): each road edge, per metre along the street; the far edge, when no curb run
    is there, where the road labels turn to sidewalk across from the near curb, else mirrored about the OSM centreline;
  - OpenStreetMap (osm_roads.py, through the GPS fit) as a guide where our data is silent: lanes,
    lanes:forward/backward, oneway, parking:* (parallel, diagonal, perpendicular), cycleway*, the intersections, and
    crossing nodes as hints (crossing:markings zebra -> continental bars, otherwise a ladder);
  - whether a crosswalk is painted: our data decides, OSM only fills in where it is silent: a detected crosswalk
    (detect/objects.json) or stripes in the camera's colours (colored_voxels.npz: 10%+ of the band bright) say yes,
    the camera seeing the band bare says no whatever OSM tags, an OSM crossing node counts only where the camera did
    not see the band; its colour is yellow where most of the bright paint is yellow (a school crossing);
    the "25" stencil seen at vf12 (--stencil X,Y,HEADING_DEG,TEXT, repeatable);
  - nothing is traced from the lidar or the camera's paint (its lines and blobs landed off the road): only the
    structured lines above, all on the road.

Every piece is a thin solid (a 1.5 cm block, its top 9 mm over the road face under each corner, its bottom 6 mm into
it), cut at 1.5 m so it follows slab joints and slopes, raised wherever the road face under it rises (never under the
ground, never poking through it), and dropped unless the face under every corner and a 3 x 3 grid inside it is the
layout's road (a road slab or asphalt leftover; paint and covers set into one count as it), never a sidewalk slab, a
curb, a curb ramp or nothing. topdown_check.py's marking_off_road re-checks the published layer.
One shared material per paint colour (white, yellow: a UsdPreviewSurface tint, no textures), no collider
(mjc:contype 0). Each Mesh carries dimos:marking:kind (lane_line, center_line, edge_line, parking_line, bike_line,
bike_symbol, crosswalk, stop_line, stencil) for topdown_check.py.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ground_surface import GroundSurface  # noqa: E402
from osm_roads import Streets  # noqa: E402

ROOT = "dimpi5_loop"
WHITE, YELLOW = (0.86, 0.86, 0.83), (0.85, 0.66, 0.12)  # linear-ish tints of worn road paint
TOP, BOTTOM = 0.009, -0.006
PARK_W = {"parallel": 2.4, "diagonal": 5.0, "perpendicular": 5.5}
ROAD = ("road_slab",)  # the layout's road: its kit slabs and its asphalt leftovers
INSET = ("paint", "cover")  # laid into the piece under them: the piece under decides
RAMP = ROAD + ("fill_curb",)  # a crosswalk also crosses the corner's curb ramps
BLUE, RED = (0.10, 0.22, 0.55), (0.60, 0.10, 0.08)


# ---------------------------------------------------------------------------------------------------- inputs
def live_ref(live: Path, layer: str) -> Path | None:
    text = (live / "layers" / f"{layer}.usda").read_text() if (live / "layers" / f"{layer}.usda").exists() else ""
    m = re.search(r"@\.\./([^@]+)@", text)
    return (live / m.group(1)) if m else None


def parking(tags: dict, side: str):
    """Parking orientation on a side ('left'/'right') from the OSM tags, or None."""
    for key in (f"parking:{side}:orientation", "parking:both:orientation", f"parking:lane:{side}", "parking:lane:both"):
        v = tags.get(key)
        if v in PARK_W:
            return v
    for key in (f"parking:{side}", "parking:both"):
        if tags.get(key) in ("lane", "yes", "street_side"):
            return "parallel"
    return None


def bikes(tags: dict, side: str, oneway: int) -> bool:
    for key in (f"cycleway:{side}", "cycleway:both", "cycleway"):
        v = tags.get(key)
        if v is not None:
            return v in ("lane", "track") and (key != "cycleway" or side == "right" or not oneway)
    return False


def STREET_KIND(mesh: str) -> str:
    """The street layer's (street_builder.py) mesh names as the layout's kinds: road (asphalt, lot asphalt) is
    paintable road, the walk's slabs and ramps and the lots' slabs are sidewalk, the gutter pan, curbs and the rest
    are not painted on."""
    if mesh == "asphalt" or mesh.endswith("_lot_asphalt"):
        return "road_slab"
    if mesh in ("slab", "ramp") or mesh.endswith("_lot_slab"):
        return "sidewalk_slab"
    if mesh.endswith(("_cover", "_joint")):
        return "cover"  # a manhole cover or a joint line is set into the face under it, which decides
    return "street_" + mesh


def street_surface(live: Path, dock: Path | None):
    """The street layer's visible ground at its high level (and the dock's) when the live street layer has one, else
    None (a street layer with no high level, the old low-only one: the layout stays the ground)."""
    path = live / "layers" / "street.usda"
    if not path.exists():
        return None
    from pxr import Usd

    st = Usd.Stage.Open(str(path))
    g = GroundSurface.from_prims([st.GetDefaultPrim()], skip=("/walls/", "/collision/"))
    if not len(g):
        return None
    if dock:
        g = GroundSurface(np.concatenate([g.T, GroundSurface.from_layers([dock]).T]), np.concatenate([g.src, GroundSurface.from_layers([dock]).src]))
    return g


def kinds_of(layout_usd: Path):
    """src prim path -> kit piece kind (road_slab, sidewalk_slab, curb, paint, cover, ...) for a layout's ground faces;
    its leftover fill meshes: asphalt -> road_slab, the rest fill_<name> (fill_slab: sidewalk, fill_curb: the curb
    leftovers and ramps at corners, fill_concrete)."""
    pieces = json.loads((Path(layout_usd).parent / "pieces.json").read_text())["pieces"]

    by_name = {p.get("name", f"k{i:05d}"): p for i, p in enumerate(pieces)}

    def piece_kind(src: str) -> str:
        if "/ground/street/" in str(src):
            return STREET_KIND(str(src).rsplit("/", 1)[-1])
        hit = next((by_name[q] for q in str(src).split("/") if q in by_name), None)
        if hit is not None:
            return hit["kind"].replace("road_slab_concrete", "road_slab")
        name = str(src).rsplit("/", 1)[-1]
        return "road_slab" if name == "asphalt" else ("fill_" + name if "/fill/" in str(src) else name)

    return piece_kind


# ---------------------------------------------------------------------------------------------------- the street's edges
def stations(xy, step=1.0):
    """Points every `step` m along a polyline, their unit tangents and arc length."""
    seg = np.diff(xy, axis=0)
    length = np.linalg.norm(seg, axis=1)
    s_cum = np.r_[0, np.cumsum(length)]
    s = np.r_[np.arange(0, s_cum[-1], step), s_cum[-1]]  # the end too: a joined way's lines meet the next way's
    k = np.clip(np.searchsorted(s_cum, s, side="right") - 1, 0, len(seg) - 1)
    t = (s - s_cum[k]) / np.maximum(length[k], 1e-9)
    p = xy[k] + seg[k] * t[:, None]
    tan = seg[k] / np.maximum(length[k], 1e-9)[:, None]
    return p, tan, s


def smooth(v, win=15):
    """Rolling median over the finite values, gaps filled by interpolation along the street, ends held."""
    out = np.full(len(v), np.nan)
    for i in range(len(v)):
        w = v[max(0, i - win // 2): i + win // 2 + 1]
        w = w[np.isfinite(w)]
        if len(w) >= 3:
            out[i] = np.median(w)
    ok = np.isfinite(out)
    if ok.sum() == 0:
        return out
    return np.interp(np.arange(len(v)), np.nonzero(ok)[0], out[ok])


def edges(p, tan, curbs, labels, tag_w):
    """Per station: (right edge offset (< 0), left edge offset (> 0), how) across the street (left = +normal)."""
    from scipy.spatial import cKDTree

    nrm = np.c_[-tan[:, 1], tan[:, 0]]
    cp, cin = curbs[:, :2], curbs[:, 4:6]
    tree = cKDTree(cp)
    left, right = np.full(len(p), np.nan), np.full(len(p), np.nan)
    for i, (c, t, n) in enumerate(zip(p, tan, nrm)):
        idx = tree.query_ball_point(c, 22.0)
        if not idx:
            continue
        d = cp[idx] - c
        along, off = d @ t, d @ n
        road_side = -cin[idx]
        toward = -np.sign(off)  # the centreline is this way from the curb point
        ok = (np.abs(along) < 1.5) & ((road_side @ n) * toward > 0.6) & (np.abs(off) > 2.0)
        if (ok & (off > 0)).any():
            left[i] = off[ok & (off > 0)].min()
        if (ok & (off < 0)).any():
            right[i] = off[ok & (off < 0)].max()
    how = {"left": f"curb at {np.isfinite(left).mean():.0%} of stations", "right": f"curb at {np.isfinite(right).mean():.0%} of stations"}
    cov_l, cov_r = np.isfinite(left).mean(), np.isfinite(right).mean()
    have_l, have_r = cov_l > 0.15, cov_r > 0.15
    left, right = smooth(left) if have_l else left, smooth(right) if have_r else right
    # a side with no curb: where the road labels turn to sidewalk, across from the other side, else mirrored
    for side, have in (("left", have_l), ("right", have_r)):
        if have:
            continue
        other = right if side == "left" else left
        sign = 1 if side == "left" else -1
        found = np.full(len(p), np.nan)
        for i, (c, n) in enumerate(zip(p, nrm)):
            for o in np.arange(3.0, 25.0, 0.25):
                lab = labels(c + n * sign * o)
                if lab == 2 and labels(c + n * sign * (o - 0.5)) == 1:
                    found[i] = sign * o
                    break
        if np.isfinite(found).mean() > 0.3:
            f = smooth(found)
            if side == "left":
                left = f
            else:
                right = f
            how[side] = f"road labels meet sidewalk at {np.isfinite(found).mean():.0%} of stations"
        elif np.isfinite(other).any():
            # the near curb plus the street's tagged width (the OSM centreline is a metre or two off; a mirror doubles it)
            if side == "left":
                left = right + tag_w
            else:
                right = left - tag_w
            how[side] = "the other curb plus the OSM tags' width"
        else:
            if side == "left":
                left = np.full(len(p), tag_w / 2)
            else:
                right = np.full(len(p), -tag_w / 2)
            how[side] = "OSM tags' width about the OSM centreline"
    # a width far from the tagged one (a curb of the other carriageway, a plaza's edge): the tagged width from the
    # side seen more, so a split street or a light-rail median never spreads one carriageway's lanes over both
    width = left - right
    off = (width < 0.75 * tag_w) | (width > 1.35 * tag_w)
    if off.any():
        if cov_l >= cov_r:
            right = np.where(off, left - tag_w, right)
        else:
            left = np.where(off, right + tag_w, left)
        how["clamped"] = f"{off.mean():.0%} of stations to the tagged {tag_w:.1f} m"
    return right, left, how


def built_edges(surface, p, tan, right, left, tag_w):
    """Per station, the street layer's own road edges across the street (right < 0, left > 0): from the OSM centreline
    (else the middle of the curbs' edges) out to where its asphalt ribbon meets the gutter or curb, to 0.05 m; a side
    whose asphalt runs on past the tagged width (one ribbon over both carriageways of a split street) is the other
    side's edge plus the tagged width; NaN where neither side ends on the asphalt."""
    nrm = np.c_[-tan[:, 1], tan[:, 0]]

    def on_asphalt(xy):
        return any(str(s).rsplit("/", 1)[-1] == "asphalt" for s in surface.hits(xy[0], xy[1], with_src=True)[1])

    out = {-1: np.full(len(p), np.nan), 1: np.full(len(p), np.nan)}
    for i in range(len(p)):
        start = 0.0 if on_asphalt(p[i]) else (right[i] + left[i]) / 2
        # the nearest edge over the station's stretch (to the next station): a bay's pointed corner between stations is seen
        gap = np.linalg.norm(p[min(i + 1, len(p) - 1)] - p[i])
        for c in p[i] + np.outer(np.arange(0, 1, 0.25) * gap, tan[i]):
            if not on_asphalt(c + nrm[i] * start):
                continue
            for sign in (-1, 1):
                o = 0.0
                for step in (0.25, 0.05):  # 0.25 m never steps over a gutter and curb
                    while o + step <= tag_w and on_asphalt(c + nrm[i] * (start + sign * (o + step))):
                        o += step
                if o + 0.05 <= tag_w:
                    out[sign][i] = np.nanmin([sign * out[sign][i], start * sign + o]) * sign
    r, l = out[-1], out[1]
    return np.where(np.isnan(r), l - tag_w, r), np.where(np.isnan(l), r + tag_w, l)


def runs_of_ways(near):
    """The nearby streets chained end to start into runs (a street split into several OSM ways mid-block is one run):
    [(index into near, reversed)] in travel order; a way joins where its start (end, reversed) is within a station of
    the run's end, heading on the same way (never a U-turn onto the other carriageway)."""
    ends = lambda st, rev: (st["p"][-1], st["tan"][-1]) if not rev else (st["p"][0], -st["tan"][0])
    starts = lambda st, rev: (st["p"][0], st["tan"][0]) if not rev else (st["p"][-1], -st["tan"][-1])
    left, out = set(range(len(near))), []
    while left:
        run = [(min(left), False)]
        left.discard(run[0][0])
        for grow, at in ((1, -1), (-1, 0)):  # forward from the run's end, then backward from its start
            while True:
                i, rev = run[at]
                e, t = ends(near[i], rev) if grow == 1 else starts(near[i], rev)
                hit = None
                for j in left:
                    if near[j]["w"]["name"] != near[i]["w"]["name"]:
                        continue
                    for r in (False, True):
                        q, u = starts(near[j], r) if grow == 1 else ends(near[j], r)
                        if np.linalg.norm(q - e) < 1.0 and u @ t > 0.5 and (near[j]["w"]["oneway"] == 0 or not r):
                            hit = (j, r)
                if hit is None:
                    break
                left.discard(hit[0])
                run.insert(len(run) if grow == 1 else 0, hit)
        out.append(run)
    return out


def open_notches(v, win=15):
    """A morphological opening (rolling min, then rolling max) over a distance from the street's middle: an outward
    notch shorter than `win` stations (a parking bay, a driveway, a lot's mouth) is cut away, the rest kept as it is."""
    def roll(x, f):
        out = np.full(len(x), np.nan)
        for i in range(len(x)):
            w = x[max(0, i - win // 2): i + win // 2 + 1]
            w = w[np.isfinite(w)]
            if len(w):
                out[i] = f(w)
        return out

    return roll(roll(v, np.min), np.max)


def fit_edges_along_runs(near, raw, zd):
    """Each run's road edges from the street layer's measured ones (`raw`: per street, right and left per station,
    NaN unknown): junctions left out, outward notches opened away, then the rolling median and mean, over the whole run, so a
    bay or driveway never bends a line and the lines run on unbroken across a way's join; a junction's stations take
    their neighbours' edge. Writes st right/left/how."""
    for run in runs_of_ways(near):
        R, L, Z = [], [], []
        for k, (i, rev) in enumerate(run):
            r, l = raw[i]
            sl = slice(None, None, -1 if rev else 1)
            first = 1 if k else 0  # a joined way's first station is the run's last one: one station, one edge
            R.append((-l if rev else r)[sl][first:])
            L.append((-r if rev else l)[sl][first:])
            Z.append(zd[i][sl][first:])
        R, L, Z = np.concatenate(R), np.concatenate(L), np.concatenate(Z)
        fitted = {}
        for side, raw_side, sign in (("right", R, -1), ("left", L, 1)):
            v = np.where(Z > 5.5, raw_side, np.nan) * sign
            if np.isfinite(v).sum() >= 3:  # the rolling mean last: a step in the curb line becomes a taper, never a jog
                fitted[side] = sign * np.convolve(np.pad(smooth(open_notches(v)), 7, mode="edge"), np.ones(15) / 15, "valid")
            else:
                fitted[side] = np.full(len(v), np.nan)
        # where one way joins the next, both end stations take the mean heading, so their lines meet at one point
        for (i, ri), (j, rj) in zip(run[:-1], run[1:]):
            a, b = near[i], near[j]
            ia, ib = (0 if ri else -1), (-1 if rj else 0)
            t = (a["tan"][ia] * (-1 if ri else 1) + b["tan"][ib] * (-1 if rj else 1))
            t /= max(np.linalg.norm(t), 1e-9)
            a["tan"][ia], b["tan"][ib] = t * (-1 if ri else 1), t * (-1 if rj else 1)
        # back onto each way, in its own direction; a run the street layer never measured keeps its curb edges
        o = 0
        for i, rev in run:
            st, n = near[i], len(near[i]["p"])
            fr, fl = fitted["right"][o:o + n], fitted["left"][o:o + n]  # (o: the joint station, shared with the way before)
            if rev:
                fr, fl = -fl[::-1], -fr[::-1]
            for side, f in (("right", fr), ("left", fl)):
                if np.isfinite(f).all():
                    st[side] = f
                    st["how"][side] = "the street layer's asphalt, bays opened away"
            o += n - 1


def plan(tags, lanes, oneway, width):
    """The lane plan across a street, right edge to left edge (in the way's drawing direction): [(kind, width, dir)],
    dir +1 forward, -1 backward, 0 not a travel lane."""
    fwd = int(tags.get("lanes:forward", lanes if oneway == 1 else (lanes + 1) // 2 if lanes > 1 else 1))
    bwd = 0 if oneway else int(tags.get("lanes:backward", max(lanes - fwd, 1)))
    if oneway == -1:
        fwd, bwd = 0, lanes
    pr, pl = parking(tags, "right"), parking(tags, "left")
    br, bl = bikes(tags, "right", oneway), bikes(tags, "left", oneway)
    for _ in range(4):  # drop what does not fit: bike lanes, then parking, keeping lanes at least 2.9 m
        fixed = (PARK_W[pr] if pr else 0) + (PARK_W[pl] if pl else 0) + 1.5 * (br + bl)
        lane_w = (width - fixed) / max(fwd + bwd, 1)
        if lane_w >= 2.9:
            break
        if br or bl:
            br = bl = False
        elif pl:
            pl = None
        elif pr:
            pr = None
    out = []
    if pr:
        out.append(("parking_" + pr, PARK_W[pr], 0))
    if br:
        out.append(("bike", 1.5, 1 if not oneway or oneway == 1 else -1))
    out += [("travel", lane_w, 1)] * fwd + [("travel", lane_w, -1)] * bwd
    if bl:
        out.append(("bike", 1.5, -1 if not oneway else oneway))
    if pl:
        out.append(("parking_" + pl, PARK_W[pl], 0))
    return out, lane_w


# ---------------------------------------------------------------------------------------------------- geometry
class Paint:
    """Pieces per (kind, colour): quads in xy, raised onto the road face; written as one Mesh each."""

    def __init__(self, surface: GroundSurface, piece_kind):
        self.g, self.piece_kind = surface, piece_kind
        self.quads: dict[tuple[str, str], list[np.ndarray]] = {}
        self.dropped = 0
        self.drop_on: dict[str, int] = {}

    def road_top(self, xy, ok_kinds=ROAD):
        """The road face's z under each point (over any paint or cover set into it), NaN where the face there is not
        the layout's road (a sidewalk slab, a curb, a curb ramp, a dock, nothing)."""
        out = np.full(len(xy), np.nan)
        for k, (x, y) in enumerate(xy):
            z, src = self.g.hits(x, y, with_src=True)
            if not len(z):
                continue
            order = np.argsort(-z)
            kinds = [self.piece_kind(src[j]) for j in order]
            support = next((i for i, kd in enumerate(kinds) if kd not in INSET), None)
            if support is not None and kinds[support] in ok_kinds:
                out[k] = z[order[0]]
        return out

    def quad(self, kind, color, corners, whole=False, dry=False, ok_kinds=ROAD, step_tol=0.03):
        """A flat quad (4 x 2, counter-clockwise) of paint, cut into <= 1.5 m pieces along its long side; whole: all
        of its pieces or none (a crosswalk bar, a stop line, a stall line: never half of one)."""
        a, b, c, d = corners
        done = []
        long_ = np.linalg.norm(b - a) >= np.linalg.norm(d - a)
        n = int(np.ceil(max(np.linalg.norm(b - a), np.linalg.norm(d - a)) / 1.5))
        for i in range(n):
            t0, t1 = i / n, (i + 1) / n
            if long_:
                q = np.array([a + (b - a) * t0, a + (b - a) * t1, d + (c - d) * t1, d + (c - d) * t0])
            else:
                q = np.array([a + (d - a) * t0, b + (c - b) * t0, b + (c - b) * t1, a + (d - a) * t1])
            # the face under the corners and a 3 x 3 grid inside: drop it unless all are road; lift the top over the
            # highest (a joint or a tilted slab never shows through)
            uv = np.array([(u, v) for u in (0, 0.5, 1) for v in (0, 0.5, 1)])
            inner = q[0] + np.outer(uv[:, 0], q[1] - q[0]) + np.outer(uv[:, 1], q[3] - q[0])
            z_in = self.road_top(inner, ok_kinds)
            if np.isfinite(z_in).all():
                # a step (a curb, a slab's lip) shows as the grid off the plane through it; a slope or crossfall does not
                A = np.c_[np.ones(9), uv]
                resid = z_in - A @ np.linalg.lstsq(A, z_in, rcond=None)[0]
            if not np.isfinite(z_in).all() or np.abs(resid).max() > step_tol:
                self.dropped += 0 if dry else 1
                for x, y in inner[~np.isfinite(z_in)][:1]:
                    z, src = self.g.hits(x, y, with_src=True)
                    k = self.piece_kind(src[int(np.argmax(z))]) if len(z) else "nothing"
                    self.drop_on[k] = self.drop_on.get(k, 0) + 1
                if whole:
                    return False
                continue
            z_c = self.road_top(q, ok_kinds)
            # bilinear corners from the grid; then raise all so no inner sample sits over the paint's top
            zc = np.array([z_in[0], z_in[6], z_in[8], z_in[2]])
            zc = np.where(np.isfinite(z_c), np.maximum(z_c, zc), zc)
            bil = (zc[0] * (1 - uv[:, 0]) * (1 - uv[:, 1]) + zc[1] * uv[:, 0] * (1 - uv[:, 1])
                   + zc[2] * uv[:, 0] * uv[:, 1] + zc[3] * (1 - uv[:, 0]) * uv[:, 1])
            zc = zc + max(0.0, float((z_in - bil).max()))
            done.append(np.c_[q, zc])
        if not dry:
            self.quads.setdefault((kind, color), []).extend(done)
        return bool(done)

    def strip(self, kind, color, pts, width):
        """A line of `width` along the polyline pts (N x 2), as quads per segment."""
        for p0, p1 in zip(pts[:-1], pts[1:]):
            d = p1 - p0
            L = np.linalg.norm(d)
            if L < 0.05:
                continue
            n = np.array([-d[1], d[0]]) / L * width / 2
            self.quad(kind, color, np.array([p0 - n, p1 - n, p1 + n, p0 + n]))

    def rect(self, kind, color, center, axis, length, width, dry=False, ok_kinds=ROAD):
        axis = axis / np.linalg.norm(axis)
        n = np.array([-axis[1], axis[0]])
        h, w = axis * length / 2, n * width / 2
        return self.quad(kind, color, np.array([center - h - w, center + h - w, center + h + w, center - h + w]), whole=True, dry=dry, ok_kinds=ok_kinds)

    def usda(self) -> tuple[str, dict]:
        lines, counts = [], {}
        for (kind, color), quads in sorted(self.quads.items()):
            pts, idx, cnt = [], [], []
            for q in quads:
                base = len(pts)
                pts += [(x, y, z + TOP) for x, y, z in q] + [(x, y, z + BOTTOM) for x, y, z in q]
                faces = [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]
                for f in faces:
                    idx += [base + i for i in f]
                    cnt.append(4)
            key = f"{kind.partition('#')[0]}_{color}"
            counts[key] = counts.get(key, 0) + len(quads)
            base, _, group = kind.partition("#")  # "crosswalk#3": each crosswalk its own mesh
            lines += [f'        def Mesh "{base}{"_" + group if group else ""}_{color}" (', '            prepend apiSchemas = ["MaterialBindingAPI"]', '        )', '        {',
                      f'            uniform token dimos:marking:kind = "{base}"',
                      f'            int[] faceVertexCounts = [{", ".join(map(str, cnt))}]',
                      f'            int[] faceVertexIndices = [{", ".join(map(str, idx))}]',
                      f'            point3f[] points = [{", ".join(f"({x:.3f}, {y:.3f}, {z:.4f})" for x, y, z in pts)}]',
                      '            uniform token subdivisionScheme = "none"',
                      f'            rel material:binding = </{ROOT}/markings/Looks/paint_{color}>',
                      '            int mjc:contype = 0', '            int mjc:conaffinity = 0', '        }']
        return "\n".join(lines), counts


def material(color, rgb):
    return f'''            def Material "paint_{color}"
            {{
                token outputs:surface.connect = </{ROOT}/markings/Looks/paint_{color}/surface.outputs:surface>
                def Shader "surface"
                {{
                    uniform token info:id = "UsdPreviewSurface"
                    color3f inputs:diffuseColor = ({rgb[0]}, {rgb[1]}, {rgb[2]})
                    float inputs:roughness = 0.65
                    token outputs:surface
                }}
            }}'''


# ---------------------------------------------------------------------------------------------------- stencils
SEG = {"0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc", "5": "afgcd", "6": "afgedc", "7": "abc",
       "8": "abcdefg", "9": "abcdfg"}


def stencil(paint, text, center, heading, h=0.4, color="yellow"):
    """Digits as seven-segment strokes where the photo shows them (the vf12 survey "25", vf18's stall "8"), reading
    along heading, on any paved face (a stall number is on the apron, not the road); never a curb."""
    up = np.array([np.cos(heading), np.sin(heading)])
    right = np.array([up[1], -up[0]])
    w, s = h * 0.55, h * 0.16
    x0 = -(len(text) * w * 1.3) / 2
    for k, ch in enumerate(text):
        o = center + right * (x0 + k * w * 1.3 + w / 2)
        segs = {"a": ((-w / 2, h / 2), (w / 2, h / 2)), "g": ((-w / 2, 0), (w / 2, 0)), "d": ((-w / 2, -h / 2), (w / 2, -h / 2)),
                "f": ((-w / 2, 0), (-w / 2, h / 2)), "b": ((w / 2, 0), (w / 2, h / 2)),
                "e": ((-w / 2, -h / 2), (-w / 2, 0)), "c": ((w / 2, -h / 2), (w / 2, 0))}
        for sg in SEG.get(ch, ""):
            (ax, ay), (bx, by) = segs[sg]
            p0, p1 = o + right * ax + up * ay, o + right * bx + up * by
            d = (p1 - p0) / np.linalg.norm(p1 - p0)
            paint.rect("stencil", color, (p0 + p1) / 2, d, np.linalg.norm(p1 - p0) + s, s, ok_kinds=ROAD)


def bike_symbol(paint, center, heading):
    """A bike lane's rider-less bicycle: two wheels (rings of 8 strokes) and a frame, 1.8 m long, along heading."""
    ax = np.array([np.cos(heading), np.sin(heading)])
    n = np.array([-ax[1], ax[0]])
    r, s = 0.32, 0.08
    wheels = [center - ax * 0.55, center + ax * 0.55]
    for c in wheels:
        ang = np.linspace(0, 2 * np.pi, 9)
        ring = c + r * (np.outer(np.cos(ang), ax) + np.outer(np.sin(ang), n))
        paint.strip("bike_symbol", "white", ring, s)
    seat, bar = center - ax * 0.15 + n * 0.45, center + ax * 0.4 + n * 0.5
    paint.strip("bike_symbol", "white", np.array([wheels[0], seat, center, wheels[0]]), s)
    paint.strip("bike_symbol", "white", np.array([center, bar, wheels[1]]), s)
    # the arrow ahead of it
    tip = center + ax * 1.6
    paint.strip("bike_symbol", "white", np.array([tip - ax * 0.7, tip]), 0.12)
    paint.strip("bike_symbol", "white", np.array([tip - ax * 0.35 + n * 0.25, tip, tip - ax * 0.35 - n * 0.25]), 0.12)


# ---------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sim_live", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--geo", type=Path)
    ap.add_argument("--reach", type=float, default=40.0, help="streets within this of the walk")
    ap.add_argument("--stencil", action="append", default=[], help="X,Y,HEADING_DEG,TEXT[,COLOR] a painted legend")
    a = ap.parse_args()
    from scipy.spatial import cKDTree

    sim = a.sim_live.resolve()
    live = sim / "live"
    geo = (a.geo or sim.parent / "geo").resolve()
    layout_usd = live_ref(live, "layout")
    piece_kind = kinds_of(layout_usd)

    dock = live_ref(live, "dock")
    surface = street_surface(live, dock)
    if surface is None:
        surface = GroundSurface.from_layers([layout_usd] + ([dock] if dock else []))
    print(f"ground faces: {len(surface)} ({'the street layer' if '/ground/street/' in str(surface.src[0]) else layout_usd.parent.name}{', ' + dock.parent.name if dock else ''})")
    paint = Paint(surface, piece_kind)

    streets = Streets(geo)
    traj = np.load(sim / "traj.npz")["T_map_cam"][::20, :2, 3]
    walk = cKDTree(traj)
    curbs = np.vstack([np.array(r, float) for r in json.loads((sim / "model" / "ground" / "curbs.json").read_text())["curbs"] if len(r) >= 2])
    lab = np.load(sim / "model" / "ground" / "labels.npz")
    L, cell, origin = lab["labels"], float(lab["cell"]), lab["origin_xy"].astype(float)

    def labels(xy):
        i, j = int((xy[0] - origin[0]) / cell), int((xy[1] - origin[1]) / cell)  # [i, j] = [x, y] cells
        return int(L[i, j]) if 0 <= i < L.shape[0] and 0 <= j < L.shape[1] else -1

    vox = np.load(sim / "colored_voxels.npz")
    vtree = cKDTree(vox["xyz"][:, :2])

    def paint_seen(center, across, road_w):
        """What the camera saw on a crosswalk's band (road_w across, 3 m along): (colour, evidence, why). evidence:
        "paint" (bright voxels, 40 over the band's median value, are 10% or more of it: stripes; or saturated yellow is: paint), "bare" (the camera
        saw the band and no stripes), "silent" (under 30 voxels: the camera did not see it). The colour is yellow
        when most bright voxels are saturated yellow (a school crossing), else white."""
        import colorsys

        idx = vtree.query_ball_point(center, max(road_w / 2, 2.0))
        d = vox["xyz"][idx, :2] - center if idx else np.zeros((0, 2))
        band = np.abs(d @ np.array([-across[1], across[0]])) < 1.5
        rgb = vox["rgb"][idx][band].astype(float) / 255 if idx else np.zeros((0, 3))
        if len(rgb) < 30:
            return "white", "silent", f"camera saw {len(rgb)} voxels there"
        hsv = np.array([colorsys.rgb_to_hsv(*c) for c in rgb])
        bright = hsv[:, 2] > np.median(hsv[:, 2]) + 0.15
        share_b = float(bright.mean())
        # saturated yellow is paint whatever its brightness (where paint fills the band its median is the paint: 3rd St's
        # yellow crosswalk at 20th St read 9.6% bright, 43% yellow); the colour stays the bright voxels' (white bars with a yellow end stay white)
        sat_yellow = (hsv[:, 0] > 0.08) & (hsv[:, 0] < 0.18) & (hsv[:, 1] > 0.35)
        yellow_paint = sat_yellow.sum() >= 20 and sat_yellow.mean() >= 0.10
        if (bright.sum() < 20 or share_b < 0.10) and not yellow_paint:
            return "white", "bare", f"camera: {len(rgb)} voxels, {share_b:.0%} bright (no stripes)"
        share = float(sat_yellow[bright].mean()) if bright.any() else 1.0
        return ("yellow" if share > 0.5 else "white"), "paint", f"camera: {len(rgb)} voxels, {share_b:.0%} bright, {share:.0%} of those yellow, {sat_yellow.mean():.0%} saturated yellow"

    report = {"streets": [], "crosswalks": [], "stop_lines": 0, "stencils": []}
    # pass 1: each nearby street's stations and edges
    near = []
    for w in streets.ways:
        p, tan, s = stations(w["xy"])
        if len(p) < 2:
            continue
        keep = walk.query(p)[0] < a.reach
        if keep.sum() < 5:
            continue
        lanes, oneway, tags = w["lanes"], w["oneway"], w["tags"]
        tag_w = 3.3 * lanes + sum(PARK_W[x] for x in (parking(tags, "left"), parking(tags, "right")) if x) + 1.5 * (bikes(tags, "left", oneway) + bikes(tags, "right", oneway))
        p, tan, s = p[keep], tan[keep], s[keep]
        right, left, how = edges(p, tan, curbs, labels, tag_w)
        near.append({"w": w, "p": p, "tan": tan, "s": s, "right": right, "left": left, "how": how, "tag_w": tag_w})
    half_w = {st["w"]["id"]: float(np.median(st["left"] - st["right"])) / 2 for st in near}

    # the junction zone: inside another (differently named) street's road, plus a crosswalk's 3 m and 1 m more
    def zone_depth(st):
        """Per station, how far it is outside every crossing street's road (negative: inside a junction)."""
        out = np.full(len(st["p"]), np.inf)
        for o in near:
            if o["w"]["name"] == st["w"]["name"]:
                continue
            d = cKDTree(o["p"]).query(st["p"])[0] - half_w[o["w"]["id"]]
            out = np.minimum(out, d)
        return out

    # the built road is the truth curb to curb: each edge where the street layer's asphalt ends, away from junctions
    if "/ground/street/" in str(surface.src[0]):
        raw = [built_edges(surface, st["p"], st["tan"], st["right"], st["left"], st["tag_w"]) for st in near]
        fit_edges_along_runs(near, raw, [zone_depth(st) for st in near])
        half_w = {st["w"]["id"]: float(np.median(st["left"] - st["right"])) / 2 for st in near}

    anchors = [(c["xy"], c["tags"].get("crossing:markings", c["tags"].get("crossing_ref", "")), "osm " + c["id"]) for c in streets.crossings]
    objs = json.loads((sim / "detect" / "objects.json").read_text())["objects"]
    anchors += [(np.array(o["box"]["center"][:2]), "", "detected " + o["id"]) for o in objs if o.get("label") == "crosswalk"]

    # the lane plan per street, and how far each station is outside the crossing streets' road
    for st in near:
        width = float(np.median(st["left"] - st["right"]))
        lane_plan, lane_w = plan(st["w"]["tags"], st["w"]["lanes"], st["w"]["oneway"], width)
        # the plan laid across the road station by station: parking and bike lanes keep their width, the travel lanes
        # share the rest (so a centre line stays put where a way's join changes the street's median width)
        travel = np.array([k == "travel" for k, _, _ in lane_plan])
        fixed = sum(x for k, x, _ in lane_plan if k != "travel")
        per = np.tile([x for _, x, _ in lane_plan], (len(st["p"]), 1))
        here = st["left"] - st["right"]
        if travel.any():
            per[:, travel] = ((here - fixed) / travel.sum())[:, None]
        else:
            per *= (here / fixed)[:, None]
        st.update(width=width, lane_plan=lane_plan, lane_w=lane_w, cum=np.c_[np.zeros(len(per)), np.cumsum(per, axis=1)], zd=zone_depth(st))


    # ---- intersections, leg by leg: one crosswalk per leg that OSM (a crossing node) or the detector says has one,
    # curb to curb across all its carriageways, its near edge 0.5 m outside the crossing streets' road, 3 m wide, bars
    # along the traffic; a stop line 1.2 m behind it across the lanes coming in
    def draw_crosswalk(center, along, across, span, style, col, why, sources, street, **extra):
        """A crosswalk centred at `center`: bars along `along` (the traffic), spanning `span` metres across."""
        key = f"crosswalk#{len(report['crosswalks'])}"
        bar_len = 2.6 if style == "ladder" else 3.0
        n_bars = max(int((span - 0.6) / 1.2), 1)
        offs = [-(n_bars - 1) * 1.2 / 2 + k * 1.2 for k in range(n_bars)]
        ok = [paint.rect(key, col, center + across * o, along, bar_len, 0.6, dry=True, ok_kinds=RAMP) for o in offs]
        # the longest run of bars the layout's road carries: the crosswalk clipped to the road, never fragments
        runs_, cur = [], []
        for k, good in enumerate(ok):
            if good:
                cur.append(k)
            elif cur:
                runs_.append(cur)
                cur = []
        if cur:
            runs_.append(cur)
        run = max(runs_, key=len) if runs_ else []
        if len(run) < 3:
            report["crosswalks_dropped"] = report.get("crosswalks_dropped", []) + [{"street": street, "xy": [round(float(v), 2) for v in center], "bars_on_road": f"{sum(ok)}/{len(ok)}"}]
            return
        for k in run:
            paint.rect(key, col, center + across * offs[k], along, bar_len, 0.6, ok_kinds=RAMP)
        lo_o, hi_o = offs[run[0]] - 0.6, offs[run[-1]] + 0.6
        if style == "ladder":
            for side in (-1.45, 1.45):
                paint.rect(key, col, center + across * (lo_o + hi_o) / 2 + along * side, across, hi_o - lo_o, 0.30, ok_kinds=RAMP)
        center = center + across * (lo_o + hi_o) / 2
        span = hi_o - lo_o + 0.6
        report["crosswalks"].append({"street": street, "xy": [round(float(v), 2) for v in center], "span_m": round(float(span), 1),
                                     "style": style, "color": col, "evidence": why, "sources": sources, **extra})

    def crosswalk_here(center, across, span, near_anchor):
        """Whether a crosswalk is painted here: our data decides, OSM only fills in where it is silent. A detected
        crosswalk (the photo) or stripes in the camera's colours say yes; the camera seeing the band bare says no
        whatever OSM tags; an OSM crossing node counts only where the camera did not see the band."""
        col, seen, why = paint_seen(center, across, span)
        detected = [src for _, _, _, src in near_anchor if src.startswith("detected")]
        osm = [src for _, _, _, src in near_anchor if src.startswith("osm")]
        if detected:
            return True, col, f"detected ({detected[0]}); {why}"
        if seen == "paint":
            return True, col, f"stripes in the camera colours; {why}"
        if seen == "silent" and osm:
            return True, col, f"OSM crossing node ({osm[0]}) where the camera saw nothing; {why}"
        return False, col, f"{'OSM says a crossing but ' if osm else ''}{why}"

    juncs = [j for j in streets.junctions if walk.query(j)[0] < a.reach + 20]
    clusters = []
    for j in juncs:  # a dual carriageway meets a street at 2-4 points: one intersection
        for c in clusters:
            if np.linalg.norm(np.mean(c, axis=0) - j) < 30:
                c.append(j)
                break
        else:
            clusters.append([j])
    used = set()
    report["intersections"] = []
    boxes = []

    def in_box(pts):
        """Per point: inside an intersection's box."""
        out = np.zeros(len(pts), bool)
        for b in boxes:
            out |= b.contains_points(pts)
        return out

    for c in clusters:
        centre = np.mean(c, axis=0)
        ends = []  # (street name, st, index of the first station 0.5 m outside the crossing roads, away vector)
        for st in near:
            zd, p, tan = st["zd"], st["p"], st["tan"]
            for order in (np.arange(len(p)), np.arange(len(p))[::-1]):
                if zd[order[0]] >= 0 or np.linalg.norm(p[order[0]] - centre) > 40:
                    continue  # this end does not run into this intersection
                k = int(np.argmax(zd[order] >= 0.5))
                if zd[order[k]] < 0.5:
                    continue
                i0 = order[k]
                away = tan[i0] * (1 if order[0] == 0 else -1)
                if (p[i0] - centre) @ away < 0:
                    continue
                ends.append((st["w"]["name"], st, i0, away))
        legs = []
        for name, st, i0, away in ends:  # carriageways of one street leaving the same way are one leg
            for leg in legs:
                if leg["name"] == name and leg["away"] @ away > 0.7:
                    leg["ends"].append((st, i0, away))
                    break
            else:
                legs.append({"name": name, "away": away, "ends": [(st, i0, away)]})
        rec_i = {"centre": [round(float(v), 1) for v in centre], "legs": []}
        hull_pts = [centre]
        for leg in legs:
            away = np.mean([e[2] for e in leg["ends"]], axis=0)
            away /= np.linalg.norm(away)
            across = np.array([-away[1], away[0]])
            s0 = max(float((st["p"][i0] - centre) @ away) for st, i0, _ in leg["ends"])
            # curb to curb: every carriageway's road edges where the crosswalk lies, across the leg
            offs = []
            for st, i0, _ in leg["ends"]:
                j = int(np.argmin(np.abs((st["p"] - centre) @ away - (s0 + 1.5))))
                nrm_j = np.array([-st["tan"][j][1], st["tan"][j][0]])
                for o in (st["right"][j], st["left"][j]):
                    offs.append(float((st["p"][j] + nrm_j * o - centre) @ across))
            lo, hi = min(offs), max(offs)
            for o in (lo, hi):  # the box reaches out to the stop lines
                hull_pts.append(centre + away * (s0 + 3.0 + 1.2 + 0.45) + across * o)
            center = centre + away * (s0 + 1.5) + across * (lo + hi) / 2
            near_anchor = [(n, xy, mk, src) for n, (xy, mk, src) in enumerate(anchors) if np.linalg.norm(xy - center) < 12.0 and n not in used]
            exists, col, why = crosswalk_here(center, across, hi - lo, near_anchor)
            leg_rec = {"street": leg["name"], "carriageways": len(leg["ends"]), "span_m": round(hi - lo, 1), "crosswalk": exists, "why": why}
            used.update(n for n, _, _, _ in near_anchor)
            if exists:
                mk = next((m for _, _, m, _ in near_anchor if m), "")
                draw_crosswalk(center, away, across, hi - lo, "zebra" if mk == "zebra" else "ladder", col, why,
                               [src for _, _, _, src in near_anchor][:4], leg["name"])
            near_anchor = near_anchor if exists else []
            # stop lines across the lanes coming in, 1.2 m behind the crosswalk (1 m outside the crossing road without one)
            for st, i0, _ in leg["ends"]:
                at = s0 + (3.0 + 1.2 + 0.225 if near_anchor else 1.0)
                j = int(np.argmin(np.abs((st["p"] - centre) @ away - at)))
                nrm_j = np.array([-st["tan"][j][1], st["tan"][j][0]])
                for k, (kind, lw, d) in enumerate(st["lane_plan"]):
                    if kind == "travel" and float(st["tan"][j] @ away) * d < 0:
                        a_, b_ = st["cum"][j, k], st["cum"][j, k + 1]
                        paint.rect("stop_line", "white", st["p"][j] + nrm_j * (st["right"][j] + (a_ + b_) / 2), nrm_j, b_ - a_ - 0.2, 0.45)
                        report["stop_lines"] += 1
            rec_i["legs"].append(leg_rec)
        report["intersections"].append(rec_i)
        if len(hull_pts) >= 4:
            from scipy.spatial import ConvexHull
            from matplotlib.path import Path as MPath

            hp = np.array(hull_pts)
            boxes.append(MPath(hp[ConvexHull(hp).vertices]))
        print(f"intersection at ({centre[0]:.1f}, {centre[1]:.1f}): " + "; ".join(
            f"{l['street']} x{l['carriageways']} {l['span_m']} m{' crosswalk' if l['crosswalk'] else ''}" for l in rec_i["legs"]))

    for st in near:
        w, p, tan, right, left = st["w"], st["p"], st["tan"], st["right"], st["left"]
        nrm = np.c_[-tan[:, 1], tan[:, 0]]
        width, lane_plan, lane_w, zd = st["width"], st["lane_plan"], st["lane_w"], st["zd"]
        # longitudinal paint stops short of a crossing street's road (crosswalk 0.5-3.5 m, stop line 4.7 m) and never
        # inside an intersection's box (the hull of its legs' stop lines)
        free = (zd > 5.5) & ~in_box(p)
        rec = {"id": w["id"], "name": w["name"], "highway": w["highway"], "width_m": round(width, 1), "tag_width_m": round(st["tag_w"], 1),
               "edges": st["how"], "plan": [(k, round(x, 2), d) for k, x, d in lane_plan], "length_m": int(len(p)), "pieces_before": sum(len(v) for v in paint.quads.values())}
        # the boundaries between plan elements, as offsets from the right edge
        cum = st["cum"]  # each plan boundary's offset from the right edge, station by station

        def line_at(k):
            return p + nrm * (right + cum[:, k])[:, None]

        def runs(mask):
            idx = np.nonzero(mask)[0]
            if not len(idx):
                return []
            cuts = np.nonzero(np.diff(idx) > 1)[0]
            return np.split(idx, cuts + 1)

        for k in range(1, len(lane_plan)):
            (ka, _, da), (kb, _, db) = lane_plan[k - 1], lane_plan[k]
            pts = line_at(k)
            if ka == "travel" and kb == "travel" and da != db:  # opposing directions: double yellow
                for off in (-0.1, 0.1):
                    for r in runs(free):
                        paint.strip("center_line", "yellow", pts[r] + nrm[r] * off, 0.10)
            elif ka == "travel" and kb == "travel":  # same direction: 3 m dashes, 9 m gaps
                for r in runs(free & ((st["s"] % 12.0) < 3.0)):
                    paint.strip("lane_line", "white", pts[r], 0.10)
            elif "bike" in (ka, kb):
                for r in runs(free):
                    paint.strip("bike_line", "white", pts[r], 0.15)
            elif ka.startswith("parking") or kb.startswith("parking"):
                for r in runs(free):
                    paint.strip("edge_line", "white", pts[r], 0.10)
        # a travel lane at the curb: a solid white edge line; a one-way street's left edge is yellow, unless parking is there
        if lane_plan[0][0] == "travel":
            for r in runs(free):
                paint.strip("edge_line", "white", line_at(0)[r] + nrm[r] * 0.3, 0.10)
        if w["oneway"] and not lane_plan[-1][0].startswith("parking"):
            for r in runs(free):
                paint.strip("edge_line", "yellow", line_at(len(lane_plan))[r] - nrm[r] * 0.3, 0.10)
        elif lane_plan[-1][0] == "travel":
            for r in runs(free):
                paint.strip("edge_line", "white", line_at(len(lane_plan))[r] - nrm[r] * 0.3, 0.10)
        # parking stalls and T-marks
        for k, (kind, pw, _) in enumerate(lane_plan):
            if not kind.startswith("parking"):
                continue
            inner = k + 1 if k == 0 else k  # the boundary on the travel side
            edge = line_at(inner)
            toward_curb = (-1 if k == 0 else 1) * nrm
            orient = kind.split("_", 1)[1]
            spacing = {"parallel": 6.4, "diagonal": 3.2, "perpendicular": 2.7}[orient]
            for i in np.nonzero(free & (np.abs((st["s"] % spacing)) < 1.0))[0][::1]:
                if i > 0 and free[i - 1] and (st["s"][i - 1] % spacing) < 1.0:
                    continue
                if orient == "parallel":
                    paint.rect("parking_line", "white", edge[i] + toward_curb[i] * 0.35, toward_curb[i], 0.7, 0.10)
                else:
                    d = toward_curb[i] if orient == "perpendicular" else (toward_curb[i] + tan[i]) / np.sqrt(2)
                    length = pw / abs(float(d @ toward_curb[i]))
                    paint.rect("parking_line", "white", edge[i] + d * length / 2, d, length * 0.95, 0.10)
        # bike symbols every 60 m in each bike lane
        for k, (kind, bw, d) in enumerate(lane_plan):
            if kind != "bike":
                continue
            mid = p + nrm * (right + (cum[:, k] + cum[:, k + 1]) / 2)[:, None]
            for i in np.nonzero(free & ((st["s"] % 60.0) < 1.0))[0]:
                hd = np.arctan2(*(tan[i] * d)[::-1])
                bike_symbol(paint, mid[i], hd)
        rec["pieces"] = sum(len(v) for v in paint.quads.values()) - rec.pop("pieces_before")
        report["streets"].append(rec)
        print(f"{w['name']:16s} {w['id']:12s} width {width:4.1f} m (tags {st['tag_w']:.1f}) lanes {lane_w:.2f} m: "
              f"{' | '.join(f'{k}{"<" if d < 0 else ">" if d > 0 else ""}' for k, _, d in lane_plan)}  ({st['how']['right']}; {st['how']['left']}) {rec['pieces']} pieces")


    # mid-block crossings: an anchor no leg took, 15 m or more from any intersection, across the street it is on
    centres = [np.mean(c, axis=0) for c in clusters]
    for n, (xy, mk, src) in enumerate(anchors):
        if n in used or walk.query(xy)[0] > a.reach or any(np.linalg.norm(xy - q) < 15 for q in centres):
            continue
        if any(np.linalg.norm(xy - np.array(c["xy"])) < 10 for c in report["crosswalks"]):
            continue
        way, d, along = streets.nearest(xy)
        st = next((q for q in near if q["w"]["id"] == way["id"]), None)
        if st is None or d > 12:
            continue
        i = int(np.argmin(np.linalg.norm(st["p"] - xy, axis=1)))
        nrm = np.array([-st["tan"][i][1], st["tan"][i][0]])
        c_road = st["p"][i] + nrm * ((st["left"][i] + st["right"][i]) / 2)
        exists, col, why = crosswalk_here(c_road, nrm, st["left"][i] - st["right"][i], [(n, xy, mk, src)])
        if exists:
            draw_crosswalk(c_road, st["tan"][i], nrm, st["left"][i] - st["right"][i], "zebra" if mk == "zebra" else "ladder", col, why, [src],
                           way["name"], mid_block=True)

    # the stencils: --stencil, else the ones kept in model/markings.json (so a regeneration after a publish keeps them)
    kept = sim / "model" / "markings.json"
    if a.stencil:
        kept.write_text(json.dumps({"stencils": a.stencil}, indent=1))
    elif kept.exists():
        a.stencil = json.loads(kept.read_text()).get("stencils", [])
    for spec in a.stencil:
        parts = spec.split(",")
        x, y, hd, text = float(parts[0]), float(parts[1]), float(parts[2]), parts[3]
        stencil(paint, text, np.array([x, y]), np.radians(hd), color=parts[4] if len(parts) > 4 else "yellow")
        report["stencils"].append(spec)

    meshes, counts = paint.usda()
    report["pieces"] = counts
    report["dropped_not_on_road"] = paint.dropped
    report["dropped_on"] = paint.drop_on
    text = f'''#usda 1.0
(
    defaultPrim = "{ROOT}"
    doc = "Road markings (road_markings.py): lane, centre, edge, parking and bike lines, crosswalks, stop lines; thin solids on the road face, one material per paint colour, no colliders"
    metersPerUnit = 1
    upAxis = "Z"
)

over "{ROOT}"
{{
    def Xform "markings"
    {{
        def Scope "Looks"
        {{
{material("white", WHITE)}
{material("yellow", YELLOW)}
{material("blue", BLUE)}
{material("red", RED)}
        }}
{meshes}
    }}
}}
'''
    a.out.write_text(text)
    a.out.with_suffix(".json").write_text(json.dumps(report, indent=1))
    print(json.dumps({"pieces": counts, "dropped_not_on_road": paint.dropped, "dropped_on": paint.drop_on, "crosswalks": len(report["crosswalks"]), "stop_lines": report["stop_lines"]}))
    print(f"-> {a.out} ({a.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
