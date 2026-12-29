"""Context sheets for deciding each car's heading (and position) by looking at it where it stands: cars are grouped
into rows (consecutive cars along one curb), and each row gets a top-down map (ground-level voxel colors with the
taller map points over them, the ground's local relief so curbs and lanes show, the walked path, every car box with
its front marked, the cameras its photos came from) and per car three photos with the model's box drawn into them
(front face green, back face red), so headlights vs taillights decide which way it faces.

Cars and their current poses come from model/decisions*.jsonl (build=car) and model/objects/<id>.json (what
build_objects.py placed). With --after, model/placement.jsonl's yaw_deg/xy (the decided heading and final center)
are drawn too, in cyan, in the map and in the photos.

Each card also prints the car's "side line": the longest straight run of car-height map points around it (a car's
side; in angled stalls the slanted sides repeat every stall), which is what a heading should follow.

--curb (also the last step of --write) moves each placed car that sits on a curb onto the road, perpendicular to
the curb (model/ground/curbs.json), until its side is --curb-gap off the curb face (parallel) or its nose --nose-gap
short of it (angled, perpendicular). Curb lines shorter than --curb-min-run (pillar bases, dock lips) and
gaps over 1.5 m within a line are ignored; a needed move over --curb-max-move is listed, not made. Only cars at a curb are touched: the center on the road side, or less than a
car's half width over it; a car whose center is farther in (a lot or garage behind the sidewalk) is listed, not moved.
It is idempotent; a car its photos show up on the curb gets "on_curb": true in its line and is left alone.

--write DRAFT turns decisions made by looking at the sheets into model/placement.jsonl: per car (jsonl) a "front"
(keep / flip / toward_walk / away_from_walk / a target heading in degrees; keep and flip are relative to the
pose drawn on the sheets, i.e. model/objects as built then, so freeze them to degrees before rerunning after a rebuild), an optional "row" tag with
axis_deg "row" (the row's median side line, so a parallel row stays parallel) or a numeric axis_deg, and a note;
the heading is the axis direction nearest the front, and xy is fitted over the car's own points at that heading
(centered where they span the car, else grown away from the side the camera saw).

Writes <sim_build>/model/placement_cards/{rows.png, row_NN_map.jpg, row_NN_cars_K.jpg, rows.json}
(or placement_cards_after/ with --after).

usage: python placement_cards.py <sim_build> [--after] [--gap 10] [--only obj0183 ...] [--write draft.jsonl] [--curb]
"""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy import ndimage
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "verify"))
from labels import put_label  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("sim_build", type=Path)
parser.add_argument("--after", action="store_true", help="also draw model/placement.jsonl's decided poses")
parser.add_argument("--gap", type=float, default=10.0, help="cars closer than this (m, center to center) share a row")
parser.add_argument("--only", nargs="*", help="rows containing these car ids only")
parser.add_argument("--res", type=float, default=0.05, help="top-down map, m per pixel")
parser.add_argument("--curb", action="store_true", help="only move model/placement.jsonl's cars off the curb (see curb_clear) and rewrite it")
parser.add_argument("--curb-gap", type=float, default=0.2, help="a parallel-parked car's side off the curb face (m)")
parser.add_argument("--nose-gap", type=float, default=0.1, help="an angled/perpendicular car's nose short of the curb face (m)")
parser.add_argument("--curb-min-run", type=float, default=5.0, help="curb lines shorter than this (m) are ignored")
parser.add_argument("--curb-max-move", type=float, default=1.2, help="a larger needed move is listed, not made (m)")
parser.add_argument("--write", type=Path, help="decisions by eye (jsonl: id, front, note; optional axis_deg (a number or \"row\" with a row tag), yaw_deg, xy) -> model/placement.jsonl")
args = parser.parse_args()

sb, model = args.sim_build, args.sim_build / "model"
out = model / ("placement_cards_after" if args.after else "placement_cards")
out.mkdir(parents=True, exist_ok=True)
ORANGE, CYAN, RED, GREEN = (0, 160, 255), (255, 230, 0), (40, 40, 255), (60, 230, 60)

# ---- cars: decision, detection, current pose, decided pose
read_jsonl = lambda p: [json.loads(s) for s in p.read_text().splitlines() if s.strip()] if p.exists() else []
decisions = read_jsonl(model / "decisions.jsonl") + read_jsonl(model / "decisions_extra.jsonl")
objects = json.loads((sb / "detect" / "objects.json").read_text())
objects = {o["id"]: o for o in (objects["objects"] if isinstance(objects, dict) else objects)}
if (model / "objects_extra.json").exists():
    objects.update({o["id"]: o for o in json.loads((model / "objects_extra.json").read_text())["objects"]})
placement = {d["id"]: d for d in read_jsonl(model / "placement.jsonl")} if args.after else {}
cars = []
for dec in decisions:
    if dec.get("build") != "car":
        continue
    o = objects[dec["id"]]
    b = o["box"]
    pose_file = model / "objects" / f"{dec['id']}.json"
    if pose_file.exists():
        x, y, z, yaw = json.loads(pose_file.read_text())["pose"]
    else:
        (x, y, _), z, yaw = b["center"], b["center"][2] - b["size"][2] / 2, b["yaw"]
    p = placement.get(dec["id"], {})
    L = p.get("length", dec.get("length", b["size"][0]))
    W = p.get("width", dec.get("width", b["size"][1]))
    H = dec.get("height", min(b["center"][2] + b["size"][2] / 2 - z, 2.0))
    car = {"id": dec["id"], "dec": dec, "o": o, "xy": np.array([x, y]), "z": z, "yaw": yaw, "L": L, "W": W, "H": H}
    if p:
        car["new"] = {"xy": np.array(p.get("xy", [x, y]), float), "yaw": np.radians(p.get("yaw_deg", np.degrees(yaw))), "note": p.get("note", "")}
    cars.append(car)
centers = np.array([c["xy"] for c in cars])


def footprint(xy, yaw, L, W):
    """Corners (4, 2): rear-left, front-left, front-right, rear-right."""
    a, n = np.array([np.cos(yaw), np.sin(yaw)]), np.array([-np.sin(yaw), np.cos(yaw)])
    return np.array([xy - a * L / 2 + n * W / 2, xy + a * L / 2 + n * W / 2, xy + a * L / 2 - n * W / 2, xy - a * L / 2 - n * W / 2])


def curb_clear(entries):
    """Move placed cars (placement.jsonl lines, edited in place) off the curb onto the road; returns [(id, moved m, why)]."""
    curbs = json.loads((model / "ground" / "curbs.json").read_text())["curbs"]
    seg_a, seg_b, seg_in = [], [], []
    for line in curbs:
        q = np.array(line, float)
        steps = np.linalg.norm(np.diff(q[:, :2], axis=0), axis=1)
        if steps.sum() < args.curb_min_run:  # a pillar base, a planter edge, a dock lip: not a street curb
            continue
        for i in range(len(q) - 1):
            if steps[i] > 1.5:  # a jump across a driveway or a gap the rays missed: no curb there
                continue
            inward = q[i, 4:6] + q[i + 1, 4:6]
            seg_a.append(q[i, :2]), seg_b.append(q[i + 1, :2]), seg_in.append(inward / np.linalg.norm(inward))
    seg_a, seg_b, seg_in = np.array(seg_a), np.array(seg_b), np.array(seg_in)
    keep = np.linalg.norm(seg_b - seg_a, axis=1) > 1e-3
    seg_a, seg_b, seg_in = seg_a[keep], seg_b[keep], seg_in[keep]
    seg_d = seg_b - seg_a
    seg_len2 = (seg_d ** 2).sum(1)

    def depth(pts, near_in=None):
        """Per point: how far into the sidewalk side of its nearest curb segment (m, < 0 = road side), that segment's
        inward unit; NaN where no curb within 3 m (or none facing like near_in)."""
        t = np.clip(((pts[:, None] - seg_a) * seg_d).sum(2) / seg_len2, 0, 1)
        closest = seg_a + t[..., None] * seg_d
        dist = np.linalg.norm(pts[:, None] - closest, axis=2)
        if near_in is not None:
            dist[:, seg_in @ near_in < 0.5] = np.inf
        k = dist.argmin(1)
        rows = np.arange(len(pts))
        d = ((pts - closest[rows, k]) * seg_in[k]).sum(1)
        d[dist[rows, k] > 3.0] = np.nan
        return d, seg_in[k]

    by_id = {c["id"]: c for c in cars}
    moves = []
    for e in entries:
        c = by_id.get(e["id"])
        if c is None or e.get("on_curb"):
            continue
        L, W = e.get("length", c["L"]), e.get("width", c["W"])
        yaw = np.radians(e["yaw_deg"])
        xy = np.array(e["xy"], float)
        dc, inward = depth(xy[None])
        dc, inward = dc[0], inward[0]
        if np.isnan(dc):
            continue
        if dc > W / 2:  # behind the curb by more than half a car: a lot or garage beyond the sidewalk
            f = footprint(xy, yaw, L, W)
            if dc < L / 2 + 0.5 and np.nanmax(depth(f, inward)[0]) > 0:
                moves.append((e["id"], 0.0, f"center {dc:.2f} m past the curb: not moved, check its photos"))
            continue
        parallel = abs(np.cos(yaw) * inward[1] - np.sin(yaw) * inward[0]) > np.cos(np.radians(30))
        gap = args.curb_gap if parallel else args.nose_gap
        start = xy.copy()
        for _ in range(3):  # a curved curb: push, re-measure
            f = footprint(xy, yaw, L, W)
            perim = np.concatenate([f[i] + (f[(i + 1) % 4] - f[i]) * np.linspace(0, 1, 9)[:, None] for i in range(4)])
            d, ins = depth(perim, inward)
            push = np.nanmax(d + gap) if np.isfinite(d).any() else 0.0
            if push <= 0.01:
                break
            worst = np.nanargmax(d + gap)
            xy = xy - ins[worst] * push
        moved = float(np.linalg.norm(xy - start))
        if moved > args.curb_max_move:  # more than a misplacement: the curb line or the car is wrong, look
            moves.append((e["id"], 0.0, f"would move {moved:.2f} m: not moved, check the curb line and its photos"))
            continue
        if moved > 0.01:
            e["xy"] = [round(float(v), 2) for v in xy]
            note = e.get("note", "").split("; curb:")[0]
            e["note"] = f"{note}; curb: {moved:.2f} m onto the road, {'side' if parallel else 'nose'} {gap:.2f} m off the curb face"
            moves.append((e["id"], moved, "parallel" if parallel else "nose-in/angled"))
    return moves


if args.curb:
    path = model / "placement.jsonl"
    entries = read_jsonl(path)
    moves = curb_clear(entries)
    path.write_text("".join(json.dumps(x) + "\n" for x in entries))
    for oid, moved, why in moves:
        print(f"{oid}: {moved:.2f} m  {why}")
    print(f"{sum(m > 0 for _, m, _ in moves)} cars moved off the curb -> {path}")
    raise SystemExit

# ---- rows: cars chained within --gap
pairs = cKDTree(centers).query_pairs(args.gap, output_type="ndarray")
adj = np.zeros((len(cars), len(cars)), bool)
adj[pairs[:, 0], pairs[:, 1]] = True
n_rows, row_of = connected_components(adj, directed=False)

# ---- map data
mp = np.load(sb / "map_points.npz")["xyz"].astype(np.float32)
vox = np.load(sb / "colored_voxels.npz")
vxyz, vrgb = vox["xyz"].astype(np.float32), vox["rgb"]
g = np.load(sb / "ground.npz")
gh, cell, gorigin = g["height"], float(g["cell"]), g["origin_xy"].astype(float)
_, near = ndimage.distance_transform_edt(np.isnan(gh), return_indices=True)
gh_filled = gh[near[0], near[1]]  # ground height everywhere (nearest walked cell where the walk didn't reach)


def ground_z(xy):
    ij = np.floor((np.asarray(xy, float) - gorigin) / cell).astype(int)
    i = np.clip(ij[..., 0], 0, gh.shape[0] - 1)
    j = np.clip(ij[..., 1], 0, gh.shape[1] - 1)
    return gh_filled[i, j]


_hag = mp[:, 2] - ground_z(mp[:, :2])
car_height_xy = mp[(_hag > 0.4) & (_hag < 1.3), :2].astype(float)  # car bodies, below mirrors and above curbs
car_height_tree = cKDTree(car_height_xy)
del _hag
cams = np.load(sb / "traj.npz")["T_map_cam"][:, :3, 3]
cam = json.loads((sb / "camera.json").read_text())
K, D, IW, IH = np.array(cam["K"]), np.array(cam["D"]), cam["width"], cam["height"]
keyframes = json.loads((sb / "keyframes.json").read_text())["keyframes"]
kposes = np.array([k["T_map_cam"] for k in keyframes])
corr = sb / "verify" / "camera_correction.json"
if corr.exists():
    kposes = kposes @ np.array(json.loads(corr.read_text())["T_cam_corrected"])
ktree = cKDTree(kposes[:, :2, 3])
gamma = np.array([min(255, int(255 * (i / 255) ** 0.8)) for i in range(256)], np.uint8)  # night frames, lifted


def box3d(xy, yaw, L, W, z, H):
    f = footprint(xy, yaw, L, W)
    return np.r_[np.c_[f, np.full(4, z)], np.c_[f, np.full(4, z + H)]]


def project(k, pts):
    Ti = np.linalg.inv(kposes[k])
    pc = pts @ Ti[:3, :3].T + Ti[:3, 3]
    if (pc[:, 2] < 0.3).any():
        return None
    uv, _ = cv2.projectPoints(pc, np.zeros(3), np.zeros(3), K, D)
    uv = uv.reshape(-1, 2)
    # the lens polynomial blows up far outside the frame: such a view is useless anyway
    return uv if np.isfinite(uv).all() and (np.abs(uv) < 4 * IW).all() else None


def draw_box(img, uv, color, thick=2):
    p = uv.astype(int)
    # bottom 0-3, top 4-7; corners 0 rear-left, 1 front-left, 2 front-right, 3 rear-right
    for a, b in [(0, 3), (4, 7), (0, 4), (3, 7), (0, 1), (3, 2), (4, 5), (7, 6)]:
        cv2.line(img, tuple(p[a]), tuple(p[b]), color, 1)
    for a, b in [(0, 3), (4, 7), (0, 4), (3, 7)]:
        cv2.line(img, tuple(p[a]), tuple(p[b]), RED, thick)
    for a, b in [(1, 2), (5, 6), (1, 5), (2, 6), (1, 6), (2, 5)]:
        cv2.line(img, tuple(p[a]), tuple(p[b]), GREEN, thick)


def side_line(xy, R=3.5):
    """The longest straight run of car-height map points (0.4-1.3 m up) within R of xy, as (angle mod 180, length m):
    a car's side, or for an angled stall its long side; neighbours in a row share it."""
    p = car_height_xy[car_height_tree.query_ball_point(xy, R * 1.42)]
    p = p[np.abs(p - xy).max(1) < R]
    n = int(2 * R / 0.05)
    img = np.zeros((n, n), np.uint8)
    img[((p[:, 1] - xy[1] + R) / 0.05).astype(int).clip(0, n - 1), ((p[:, 0] - xy[0] + R) / 0.05).astype(int).clip(0, n - 1)] = 255
    lines = cv2.HoughLinesP(cv2.dilate(img, np.ones((3, 3), np.uint8)), 1, np.pi / 180, 30, minLineLength=24, maxLineGap=6)
    if lines is None:
        return None, 0.0
    l = max(lines[:, 0], key=lambda l: np.hypot(l[2] - l[0], l[3] - l[1]))
    return float(np.degrees(np.arctan2(l[3] - l[1], l[2] - l[0])) % 180), float(np.hypot(l[2] - l[0], l[3] - l[1]) * 0.05)


def fit_center(c, yaw):
    """Center of an L x W footprint at yaw over the car's own points: centered on them along an axis they span,
    else from the end/side the camera saw, extending away from it."""
    o = c["o"]
    f = sb / "detect" / o["points_file"] if o.get("points_file") else None
    if f is None or not f.exists():
        return c["xy"]
    p = np.load(f)["xyz"].astype(float)
    hag = p[:, 2] - ground_z(p[:, :2])
    p = p[(hag > 0.25) & (hag < 2.2), :2]
    if len(p) < 20:
        return c["xy"]
    ks = [fr["index"] for fr in o.get("frames", [])]
    cam_xy = kposes[ks, :2, 3].mean(0) if ks else cams[np.argmin(np.linalg.norm(cams[:, :2] - c["xy"], axis=1)), :2]
    a, n = np.array([np.cos(yaw), np.sin(yaw)]), np.array([-np.sin(yaw), np.cos(yaw)])
    base = c["xy"]
    center = base.copy()
    for axis, size in ((a, c["L"]), (n, c["W"])):
        u = (p - base) @ axis
        lo, hi = np.percentile(u, [3, 97])
        if hi - lo >= 0.85 * size:
            m = (lo + hi) / 2
        elif (cam_xy - base) @ axis > (lo + hi) / 2:
            m = hi - size / 2
        else:
            m = lo + size / 2
        center = center + axis * m
    return center


def views(c, n=3):
    """Up to n keyframes from different sides (bearings > 30 degrees apart): the detector's own frames first (where
    the car was found, at 4-10 m preferred, not cut by the border), then any keyframe that sees the box whole."""
    corners = box3d(c["xy"], c["yaw"], c["L"], c["W"], c["z"], c["H"])
    cand = []
    for f in c["o"].get("frames", []):
        k = f["index"]
        if project(k, corners) is None:
            continue
        d = np.linalg.norm(kposes[k, :2, 3] - c["xy"])
        cand.append((abs(d - 7.0) + 3.0 * f.get("touches_border", False) - 2.0 * f.get("conf", 0), k, f["bbox"]))
    for k in ktree.query_ball_point(c["xy"], 16.0):
        d = np.linalg.norm(kposes[k, :2, 3] - c["xy"])
        uv = project(k, corners) if d > 2.5 else None
        if uv is None or not ((uv[:, 0] > 0) & (uv[:, 0] < IW) & (uv[:, 1] > -0.1 * IH) & (uv[:, 1] < IH)).all():
            continue
        cand.append((abs(d - 8.0) + 4.0, k, None))
    chosen, bearings = [], []
    for _, k, bbox in sorted(cand, key=lambda t: t[0]):
        v = kposes[k, :2, 3] - c["xy"]
        bearing = np.arctan2(v[1], v[0])
        if all(abs(np.angle(np.exp(1j * (bearing - b)))) > np.radians(30) for b in bearings):
            chosen.append((k, bbox))
            bearings.append(bearing)
        if len(chosen) == n:
            break
    return chosen


def crop_view(c, k, bbox, h=300, w=420):
    img = cv2.LUT(cv2.imread(str(sb / keyframes[k]["file"])), gamma)
    uv = project(k, box3d(c["xy"], c["yaw"], c["L"], c["W"], c["z"], c["H"]))
    allp = np.zeros((0, 2))
    if uv is not None:
        draw_box(img, uv, ORANGE)
        allp = uv
    if "new" in c:
        nuv = project(k, box3d(c["new"]["xy"], c["new"]["yaw"], c["L"], c["W"], ground_z(c["new"]["xy"]), c["H"]))
        if nuv is not None:
            p = nuv.astype(int)
            for a, b in [(0, 3), (4, 7), (0, 4), (3, 7), (0, 1), (3, 2), (4, 5), (7, 6)]:
                cv2.line(img, tuple(p[a]), tuple(p[b]), CYAN, 2)
            cv2.line(img, tuple(p[1]), tuple(p[6]), CYAN, 3)
            cv2.line(img, tuple(p[2]), tuple(p[5]), CYAN, 3)
            allp = np.r_[allp, nuv]
    if bbox is not None:
        cv2.rectangle(img, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (255, 255, 255), 1)
        allp = np.r_[allp, [bbox[:2], bbox[2:]]]
    allp = np.clip(allp, 0, [IW, IH])
    x0, y0 = allp.min(0)
    x1, y1 = allp.max(0)
    mx, my = (x1 - x0) * 0.35 + 40, (y1 - y0) * 0.35 + 40
    x0, y0 = int(max(0, x0 - mx)), int(max(0, y0 - my))
    x1, y1 = int(min(IW, x1 + mx)), int(min(IH, y1 + my))
    crop = img[y0:y1, x0:x1]
    s = min(h / crop.shape[0], w / crop.shape[1])
    crop = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), max(1, int(crop.shape[0] * s))))
    tile = np.full((h, w, 3), 20, np.uint8)
    tile[: crop.shape[0], : crop.shape[1]] = crop
    return tile


curb_file = model / "ground" / "curbs.json"
curb_lines = [np.array(l, float) for l in json.loads(curb_file.read_text())["curbs"]] if curb_file.exists() else []


def top_down(members, row_id, view_cams):
    """Two stacked panes (colors; relief) of the row's area, rotated so the row runs left to right."""
    xy = centers[members]
    if len(members) > 1:
        _, _, vt = np.linalg.svd(xy - xy.mean(0), full_matrices=False)
        theta = float(np.arctan2(vt[0, 1], vt[0, 0]))
    else:
        theta = cars[members[0]]["yaw"]
    if np.cos(theta) < 0:
        theta += np.pi
    R = np.array([[np.cos(-theta), -np.sin(-theta)], [np.sin(-theta), np.cos(-theta)]])
    mid = xy.mean(0)
    local = (xy - mid) @ R.T
    m = 9.0
    x0, x1 = local[:, 0].min() - m, local[:, 0].max() + m
    y0, y1 = local[:, 1].min() - m, local[:, 1].max() + m
    res = max(args.res, (x1 - x0) / 1900)
    Wp, Hp = int((x1 - x0) / res), int((y1 - y0) / res)
    to_local = lambda p: (np.asarray(p, float) - mid) @ R.T
    px = lambda p: np.c_[((to_local(p)[..., 0] - x0) / res), ((y1 - to_local(p)[..., 1]) / res)].astype(np.int32)
    rad = np.hypot(x1 - x0, y1 - y0) / 2 + 1

    def in_view(pts):
        sel = np.abs(pts[:, :2] - mid).max(1) < rad
        sel_idx = np.nonzero(sel)[0]
        lp = to_local(pts[sel_idx, :2])
        keep = (lp[:, 0] > x0) & (lp[:, 0] < x1) & (lp[:, 1] > y0) & (lp[:, 1] < y1)
        return sel_idx[keep], lp[keep]

    # pane A: ground-level voxel colors, then taller points as a gray veil
    ia, la = in_view(vxyz)
    hag = vxyz[ia, 2] - ground_z(vxyz[ia, :2])
    A = np.full((Hp, Wp, 3), 25, np.uint8)
    low = (hag > -0.4) & (hag < 0.3)
    u = ((la[low, 0] - x0) / res).astype(int).clip(0, Wp - 1)
    v = ((y1 - la[low, 1]) / res).astype(int).clip(0, Hp - 1)
    col = vrgb[ia[low]][:, ::-1].astype(np.float32)
    hi = np.percentile(col, 98) if len(col) else 255
    order = np.argsort(hag[low])  # highest ground voxel wins
    A[v[order], u[order]] = np.clip(col[order] * (235 / max(hi, 1)), 0, 255).astype(np.uint8)
    A = cv2.dilate(A, np.ones((3, 3), np.uint8)) if res < 0.08 else A
    im, lm = in_view(mp)
    mhag = mp[im, 2] - ground_z(mp[im, :2])
    tall = (mhag > 0.35) & (mhag < 3.0)
    u = ((lm[tall, 0] - x0) / res).astype(int).clip(0, Wp - 1)
    v = ((y1 - lm[tall, 1]) / res).astype(int).clip(0, Hp - 1)
    veil = np.zeros((Hp, Wp), np.uint8)
    veil[v, u] = 1
    A[veil > 0] = (A[veil > 0] * 0.35 + 150).astype(np.uint8)

    # pane B: lowest point per pixel, minus its 4 m median, colored: curbs and kerbs as steps
    zmin = np.full((Hp, Wp), np.nan, np.float32)
    lowm = mhag < 0.5
    u = ((lm[lowm, 0] - x0) / res).astype(int).clip(0, Wp - 1)
    v = ((y1 - lm[lowm, 1]) / res).astype(int).clip(0, Hp - 1)
    zz = mp[im[lowm], 2]
    order = np.argsort(-zz)
    zmin[v[order], u[order]] = zz[order]
    ds = max(1, int(0.25 / res))
    small = zmin[::ds, ::ds]
    filled = np.where(np.isnan(small), np.nanmedian(small) if np.isfinite(small).any() else 0, small)
    base = ndimage.median_filter(filled, size=max(3, int(4.0 / (res * ds))))
    base = cv2.resize(base, (Wp, Hp), interpolation=cv2.INTER_LINEAR)
    rel = np.clip((zmin - base + 0.2) / 0.4, 0, 1)
    B = cv2.applyColorMap((np.nan_to_num(rel, nan=0) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    B[np.isnan(zmin)] = 25
    B = cv2.dilate(B, np.ones((2, 2), np.uint8))
    B[veil > 0] = (B[veil > 0] * 0.3 + 120).astype(np.uint8)

    for pane in (A, B):
        path = px(cams[::5, :2])
        cv2.polylines(pane, [path], False, (60, 60, 230), 1)
        for line in curb_lines:  # curb faces in magenta, a tick toward the sidewalk every point
            cv2.polylines(pane, [px(line[:, :2])], False, (255, 0, 255), 2)
            for q, t in zip(px(line[:, :2]), px(line[:, :2] + line[:, 4:6] * 0.4)):
                cv2.line(pane, tuple(q), tuple(t), (255, 0, 255), 1)
        for idx, letter_cams in view_cams.items():
            for n, (k, _) in enumerate(letter_cams):
                a = px(kposes[k, :2, 3][None])[0]
                bpt = px(cars[idx]["xy"][None])[0]
                cv2.line(pane, tuple(a), tuple(bpt), (150, 150, 150), 1)
                cv2.circle(pane, tuple(a), 4, (230, 230, 230), -1)
        for idx in range(len(cars)):
            c = cars[idx]
            if np.abs(c["xy"] - mid).max() > rad:
                continue
            ours = idx in members
            for pose, color in [((c["xy"], c["yaw"]), ORANGE if ours else (130, 130, 130))] + ([((c["new"]["xy"], c["new"]["yaw"]), CYAN)] if "new" in c and ours else []):
                f = footprint(pose[0], pose[1], c["L"], c["W"])
                cv2.polylines(pane, [px(f)], True, color, 2)
                tip = pose[0] + np.array([np.cos(pose[1]), np.sin(pose[1])]) * (c["L"] / 2)
                cv2.line(pane, tuple(px(pose[0][None])[0]), tuple(px(tip[None])[0]), color, 2)
                cv2.fillPoly(pane, [px(np.array([f[1], f[2], (f[1] + f[2]) / 2 + np.array([np.cos(pose[1]), np.sin(pose[1])]) * 0.9]))], color)
            if ours:
                lab = px(c["xy"][None])[0]
                text = f"{c['id'][3:]} {np.degrees(c['yaw']):.0f}" + (f">{np.degrees(c['new']['yaw']):.0f}" if "new" in c else "")
                pane[:] = put_label(pane, text, (int(lab[0]) - 30, int(lab[1]) - 7), size=14)
    # odom compass
    for pane in (A, B):
        o = np.array([40, 40])
        for vec, name in [((1, 0), "+x"), ((0, 1), "+y")]:
            d = np.array([np.cos(-theta) * vec[0] - np.sin(-theta) * vec[1], np.sin(-theta) * vec[0] + np.cos(-theta) * vec[1]])
            e = (o + np.array([d[0], -d[1]]) * 28).astype(int)
            cv2.arrowedLine(pane, tuple(o), tuple(e), (255, 255, 255), 2, tipLength=0.3)
            pane[:] = put_label(pane, name, (int(e[0]) + 3, int(e[1]) - 7), size=14)
    head = np.full((34, Wp, 3), 10, np.uint8)
    head = put_label(head, f"row {row_id}: {len(members)} cars, row axis {np.degrees(theta):.0f} deg odom; {res * 100:.0f} cm/px; orange = current pose (triangle = front), cyan = decided, magenta = curb; top: colors, bottom: relief (blue low, red high)", (6, 9), size=15)
    return np.vstack([head, A, np.full((6, Wp, 3), 0, np.uint8), B]), theta


if args.write:
    by_id = {c["id"]: c for c in cars}
    draft = read_jsonl(args.write)
    side_cache = {}
    box_xy = lambda c: np.array(c["o"]["box"]["center"][:2])  # the detection, not the built pose: a rerun after a rebuild picks the same mates
    side_line_cached = lambda c: side_cache.setdefault(c["id"], side_line(c["xy"])[0])
    lines_out = []
    for e in draft:
        c = by_id[e["id"]]
        if "yaw_deg" in e:
            yaw = np.radians(e["yaw_deg"])
        else:
            axis = e.get("axis_deg")
            if axis == "row":  # a parallel or angled row: the median side line of the car and its row-mates within 12 m
                mates = [by_id[m["id"]] for m in draft if m.get("row") == e.get("row") and np.linalg.norm(box_xy(by_id[m["id"]]) - box_xy(c)) < 12]
                angles = np.array([a for a in (side_line_cached(m) for m in mates) if a is not None])
                axis = float(np.median((angles - angles[0] + 90) % 180 - 90) + angles[0]) if len(angles) else None
            axis = np.radians(side_line_cached(c) if axis is None else axis)
            front = e.get("front", "keep")
            if front == "keep":
                target = c["yaw"]
            elif front == "flip":
                target = c["yaw"] + np.pi
            elif front in ("toward_walk", "away_from_walk"):  # nose to (or away from) the street the walk ran along
                k = np.argmin(np.linalg.norm(cams[:, :2] - c["xy"], axis=1))
                target = np.arctan2(*(cams[k, :2] - c["xy"])[::-1]) + (np.pi if front == "away_from_walk" else 0.0)
            else:
                target = np.radians(float(front))
            yaw = axis if np.cos(axis - target) >= 0 else axis + np.pi
        yaw = float(np.angle(np.exp(1j * yaw)))
        b = c["o"]["box"]
        out_e = {"id": c["id"], "yaw_deg": round(float(np.degrees(yaw)), 1)}
        if abs(np.sin(yaw - b["yaw"])) > np.sin(np.radians(45)) and not {"length", "width"} <= c["dec"].keys():
            # the box's length runs across the decided heading, so a size taken from the box would be swapped
            out_e["length"], out_e["width"] = c["dec"].get("length", max(b["size"][:2])), c["dec"].get("width", min(b["size"][:2]))
        c2 = {**c, "L": out_e.get("length", c["L"]), "W": out_e.get("width", c["W"])}
        xy = e.get("xy") or fit_center(c2, yaw).tolist()
        out_e["xy"] = [round(float(v), 2) for v in xy]
        out_e["note"] = e.get("note", "")
        lines_out.append(out_e)
        print(f"{c['id']}: yaw {np.degrees(c['yaw']):.0f} -> {out_e['yaw_deg']:.0f}, moved {np.linalg.norm(np.array(xy) - c['xy']):.2f} m  {out_e['note']}")
    for oid, moved, why in curb_clear(lines_out):
        print(f"{oid}: curb {moved:.2f} m  {why}")
    (model / "placement.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines_out))
    print(f"{len(lines_out)} placements -> {model / 'placement.jsonl'}")
    raise SystemExit

rows_meta = []
overview_pts = []
for r in range(n_rows):
    members = list(np.nonzero(row_of == r)[0])
    if args.only and not any(cars[i]["id"] in args.only for i in members):
        continue
    # order along the row
    xy = centers[members]
    if len(members) > 1:
        _, _, vt = np.linalg.svd(xy - xy.mean(0), full_matrices=False)
        members = [members[i] for i in np.argsort((xy - xy.mean(0)) @ vt[0])]
    view_cams = {i: views(cars[i]) for i in members}
    img, theta = top_down(members, r, view_cams)
    cv2.imwrite(str(out / f"row_{r:02d}_map.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    card_rows = []
    for i in members:
        c = cars[i]
        tiles = [crop_view(c, k, bbox) for k, bbox in view_cams[i]]
        tiles += [np.full((300, 420, 3), 20, np.uint8)] * (3 - len(tiles))
        info = np.full((300, 300, 3), 15, np.uint8)
        d = c["dec"]
        sl, sl_len = side_line(c["xy"])
        lines = [c["id"], f"{d.get('kind', '?')} {c['L']:.1f}x{c['W']:.1f}x{c['H']:.1f}", f"side line {sl if sl is None else round(sl)} ({sl_len:.1f} m)", f"yaw now {np.degrees(c['yaw']):.0f} (box {np.degrees(c['o']['box']['yaw']):.0f})",
                 f"xy {c['xy'][0]:.1f}, {c['xy'][1]:.1f}", f"frames {c['o'].get('n_frames', 0)} pts {c['o'].get('n_points', 0)}"]
        if "new" in c:
            lines.append(f"decided {np.degrees(c['new']['yaw']):.0f}")
        note = d.get("note", "")
        lines += [note[i : i + 34] for i in range(0, min(len(note), 102), 34)]
        for n, s in enumerate(lines):
            info = put_label(info, s, (6, 10 + n * 22), size=15, color=(255, 255, 255) if n == 0 else (200, 200, 200))
        card_rows.append(np.hstack([info] + [np.hstack([t, np.zeros((300, 4, 3), np.uint8)]) for t in tiles]))
    for s in range(0, len(card_rows), 4):
        sheet = np.vstack([np.vstack([cr, np.zeros((4, cr.shape[1], 3), np.uint8)]) for cr in card_rows[s : s + 4]])
        cv2.imwrite(str(out / f"row_{r:02d}_cars_{s // 4}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    rows_meta.append({"row": int(r), "axis_deg": round(float(np.degrees(theta)), 1), "cars": [cars[i]["id"] for i in members],
                      "center": [round(float(v), 2) for v in centers[members].mean(0)]})
    print(f"row {r:02d}: {len(members)} cars, axis {np.degrees(theta):.0f}: {' '.join(cars[i]['id'][3:] for i in members)}")
if not args.only:  # a partial run must not overwrite the full row list
    (out / "rows.json").write_text(json.dumps(rows_meta, indent=1))

# overview: every row's number on the whole walk
if not args.only:
    lo, hi = centers.min(0) - 15, centers.max(0) + 15
    s = 1800 / max(hi - lo)
    ov = np.full((int((hi[1] - lo[1]) * s) + 1, int((hi[0] - lo[0]) * s) + 1, 3), 245, np.uint8)
    P = lambda p: np.c_[(p[:, 0] - lo[0]) * s, (hi[1] - p[:, 1]) * s].astype(np.int32)
    cv2.polylines(ov, [P(cams[::5, :2])], False, (60, 60, 230), 1)
    for m in rows_meta:
        pts = P(np.array([cars[[c["id"] for c in cars].index(i)]["xy"] for i in m["cars"]]))
        for p in pts:
            cv2.circle(ov, tuple(p), 3, (0, 120, 220), -1)
        ov = put_label(ov, str(m["row"]), tuple(int(v) for v in pts.mean(0).astype(int) + [8, -14]), size=18)
    cv2.imwrite(str(out / "rows.png"), ov)
print(f"{len(rows_meta)} rows at {out}")
