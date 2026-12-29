"""Top-down sanity check of a live recording2sim scene: the textured, lit scene seen from straight above at a known
metres per pixel, laid against the recording's lidar heatmap (`dtk heatmap`, same extent and scale) and the
OpenStreetMap streets and buildings (GPS fit), with an arrow on every oriented object and a list of what does not
make sense from above.

    PY topdown_check.py SIM_LIVE [--zone C3 --zone C4 | --extent X0,Y0,X1,Y1] [--mpp 0.1] [--out DIR] [--tiles 12]
                             [--with LAYER.usda]   # preview an unpublished layer over the live scene

SIM_LIVE is the live workspace (sim_live/, its live/scene.usda); GEO (default SIM_LIVE/../geo) holds gps_fit.json,
osm_buildings.json and osm_roads.json (osm_roads.py fetch); the recording (default the one .mcap beside SIM_LIVE)
feeds the heatmap, cached in GEO/topdown/heat_<extent>_<mpp>.png.

The render: usdcam (~/repos/usdcam, or $USDCAM) from 20 km straight up with a long lens, so it is orthographic to a
few centimetres (a 10 m wall 150 m off centre leans 7 cm); the scene's night look and sky are left out and a high
sun and a dome light it. North (map +y) is up; pixel (u, v) = ((x - X0) / mpp, (Y1 - y) / mpp).

Out (DIR, default SIM_LIVE/verify/topdown/v<version>): render.png, topdown.jpg (the render, OSM streets yellow,
OSM buildings orange, the lidar heatmap's structure cyan, object arrows, flags numbered), heat_side.jpg (render |
heatmap), flags.json, and sheet.jpg (the flags' zoomed tiles, render | heatmap each).

Flags, each with an xy, a reason and a level: "error" where our data (lidar, photos, the scene) disagrees, "info"
where only OpenStreetMap does (OSM is a guide near the walk, not ground truth: car_against_oneway,
crosswalk_mid_block, road_no_lanes, no_roof):
  open_space_modelled   sim stands taller than 0.8 m where the lidar saw ground and nothing above it
  lidar_unmodelled      lidar structure taller than 0.8 m (>= 2 m^2) with nothing modelled within 0.5 m
  car_off_lane          a car off the street (past the road labels by 1.5 m and past the OSM street's tagged
                        width by 1 m), or at an angle on a street tagged with parallel parking only
  car_against_oneway    a car facing against an OSM one-way street's flow
  lamp_arm_off_road     a street lamp's arm (or a signal mast's) turned more than 45 deg from the way to the road
                        (across the nearest curb, else toward the nearest street)
  facing_off            a signal head or sign not facing its street's oncoming traffic
  crosswalk_mid_block   a crosswalk more than 15 m from an OSM intersection or crossing node
  road_no_lanes         a 10 m stretch of OSM street inside the road surface with no lane line (markings layer)
  lane_off_road         a traffic-layer vehicle lane running off the road labels and outside the OSM street's width
  marking_off_road      a road-marking piece whose face is not the layout's road, or on sidewalk labels 1.5 m from any road label
  ground_past_data      ground drawn more than 20 m from any lidar ground point (a fallback plane)
  no_roof               an OSM building beside the walk drawn as walls only from above
  road_like_sidewalk    road and sidewalk within 25 RGB of each other from above
A car flag lists its distance to the nearest curb and traffic lane and its angle off that lane and off its street.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "model"))
from object_names import oid_of  # noqa: E402
from facing import model_facing  # noqa: E402
from osm_roads import Streets  # noqa: E402

sys.path.insert(0, str(HERE.parent / "sky"))
from far_buildings import footprints_in_map  # noqa: E402

ROOT = "dimpi5_loop"
USDCAM = os.environ.get("USDCAM", str(Path.home() / "repos/usdcam/target/release/usdcam"))
ALT = 20000.0
# flags whose only evidence is OSM (a guide, not ground truth near the walk): listed as info, drawn grey
INFO = {"car_against_oneway", "crosswalk_mid_block", "road_no_lanes", "no_roof"}
FRONT_X = {"car", "bench", "motorcycle", "bicycle", "scooter"}
COLORS = {"open_space_modelled": "#ff3b30", "lidar_unmodelled": "#ff9500", "car_off_lane": "#ff2d95",
          "car_against_oneway": "#ff2d95", "lamp_arm_off_road": "#af52de", "facing_off": "#af52de",
          "crosswalk_mid_block": "#ffcc00", "road_no_lanes": "#5ac8fa", "lane_off_road": "#0a84ff",
          "ground_past_data": "#8e8e93", "marking_off_road": "#ff375f", "no_roof": "#a2845e", "road_like_sidewalk": "#8e8e93"}


class Frame:
    def __init__(self, x0, y0, x1, y1, mpp):
        self.x0, self.y0, self.x1, self.y1, self.mpp = x0, y0, x1, y1, mpp
        self.w, self.h = int(round((x1 - x0) / mpp)), int(round((y1 - y0) / mpp))

    def px(self, xy):
        xy = np.asarray(xy, float)
        return np.stack([(xy[..., 0] - self.x0) / self.mpp, (self.y1 - xy[..., 1]) / self.mpp], -1)

    def tag(self):
        return f"{self.x0:g}_{self.y0:g}_{self.x1:g}_{self.y1:g}_{self.mpp:g}"


# ---------------------------------------------------------------------------------------------------- the render
SUN = f'''#usda 1.0
(
    defaultPrim = "{ROOT}"
    upAxis = "Z"
)
over "{ROOT}"
{{
    def DistantLight "topdown_sun"
    {{
        float inputs:intensity = 6
        double3 xformOp:rotateXYZ = (8, 6, 0)
        uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]
    }}
    def DomeLight "topdown_dome"
    {{
        float inputs:intensity = 2.5
        color3f inputs:color = (0.8, 0.85, 1.0)
    }}
}}
'''


def render(live: Path, f: Frame, out: Path, extra=()) -> tuple[np.ndarray, np.ndarray]:
    """The lit scene from straight above (RGB) and each pixel's top height (NaN where nothing was drawn)."""
    from PIL import Image

    text = (live / "scene.usda").read_text()
    subs = [s for s in text[text.index("subLayers"):].split("@")[1::2]
            if s not in ("layers/look.usda", "layers/sky.usda")]  # the night grade and the sky: a day view from above
    (out / "topdown_sun.usda").write_text(SUN)
    if "layers/sky.usda" in text and (live / "layers" / "far_buildings.usda").exists():
        # the sky layer also holds the far buildings: keep those (their roofs), leave its dome out
        (out / "topdown_far.usda").write_text(f'#usda 1.0\n(\n    defaultPrim = "{ROOT}"\n    upAxis = "Z"\n)\nover "{ROOT}"\n{{\n'
                                              f'    def Xform "far" (\n        references = @{live / "layers" / "far_buildings.usda"}@\n    )\n    {{\n    }}\n}}\n')
        extra = [*extra, out / "topdown_far.usda"]
    (out / "topdown_root.usda").write_text(
        f'#usda 1.0\n(\n    defaultPrim = "{ROOT}"\n    metersPerUnit = 1\n    upAxis = "Z"\n    subLayers = [\n'
        + ",\n".join(f"        @{p}@" for p in ["./topdown_sun.usda"] + [str(Path(e).resolve()) for e in extra] + [str(live / s) for s in subs]) + "\n    ]\n)\n")
    fx = ALT / f.mpp
    cx, cy = (f.x0 + f.x1) / 2, (f.y0 + f.y1) / 2
    pose = {"name": "render", "eye": [cx, cy, ALT], "optical": [[1, 0, 0], [0, -1, 0], [0, 0, -1]]}
    # stdout mode: raw RGB8 then f32 depth (the 16-bit millimetre PNG cannot hold 20 km)
    res = subprocess.run(["timeout", "-k", "30", "900", USDCAM, "poses", str(out / "topdown_root.usda"), "--width",
                          str(f.w), "--height", str(f.h), "--intrinsics", f"{fx},{fx},{f.w / 2},{f.h / 2}", "--depth"],
                         input=(json.dumps(pose) + "\n").encode(), capture_output=True, check=True)
    n = f.w * f.h
    rgb = np.frombuffer(res.stdout[: n * 3], np.uint8).reshape(f.h, f.w, 3)
    depth = np.frombuffer(res.stdout[n * 3: n * 7], np.float32).reshape(f.h, f.w).astype(float)
    Image.fromarray(rgb).save(out / "render.png")
    top = np.where(depth > 0, ALT - depth, np.nan)
    return rgb, top


def heatmap(recording: Path, f: Frame, cache: Path) -> Path:
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"heat_{f.tag()}.png"
    if not path.exists():
        subprocess.run(["timeout", "-k", "30", "1800", "dtk", "heatmap", str(recording), str(path), "--extent",
                        f"{f.x0},{f.y0},{f.x1},{f.y1}", "-w", str(f.w), "--no-measurements"], check=True)
    return path


# ---------------------------------------------------------------------------------------------------- scene data
def ground_grid(sim: Path):
    g = np.load(sim / "ground.npz")
    lab = np.load(sim / "model" / "ground" / "labels.npz")
    return {"height": g["height"], "cell": float(g["cell"]), "origin": g["origin_xy"].astype(float),
            "labels": lab["labels"], "names": list(lab["label_names"])}


def grid_lookup(grid, arr, xy):
    ij = np.floor((np.asarray(xy, float) - grid["origin"]) / grid["cell"]).astype(int)  # [i, j] = [x, y] cells
    ok = (ij >= 0).all(-1) & (ij[..., 0] < arr.shape[0]) & (ij[..., 1] < arr.shape[1])
    out = np.full(ij.shape[:-1], np.nan if arr.dtype.kind == "f" else -1, dtype=float if arr.dtype.kind == "f" else int)
    out[ok] = arr[ij[ok][:, 0], ij[ok][:, 1]]
    return out


def road_mask(grid):
    """Road cells, closed over 1 m gaps (the labels are a rough color + curb heuristic)."""
    from scipy import ndimage

    road = grid["labels"] == grid["names"].index("road")
    return ndimage.binary_closing(road, iterations=4)


def scene_objects(live: Path):
    """Every placed object: id, build, asset, xy, z, yaw (deg), from the composed stage (placement overs applied)."""
    from pxr import Usd, UsdGeom

    index = {m["id"]: m for m in json.loads((live / "objects" / "index.json").read_text())}
    stage = Usd.Stage.Open(str(live / "scene.usda"), Usd.Stage.LoadNone)
    cache = UsdGeom.XformCache()
    out = []
    things = stage.GetPrimAtPath(f"/{ROOT}/things")
    by_id = {oid_of(c): c for c in (things.GetChildren() if things else [])}
    for oid, m in index.items():
        prim = by_id.get(oid)
        if not prim:
            continue
        vis = prim.GetChild("visuals")  # the pose is on the first visual (build_objects.py), the root stays identity
        kids = vis.GetChildren() if vis else []
        mat = np.array(cache.GetLocalToWorldTransform(kids[0] if kids else prim)).T
        dec = m.get("decision", {})
        asset = dec.get("asset") or (m.get("info", {}).get("library") or {}).get("library")
        out.append({"id": oid, "build": m["build"], "asset": asset, "xy": mat[:2, 3], "z": float(mat[2, 3]),
                    "R": mat[:3, :3] / np.linalg.norm(mat[:3, :3], axis=0)})
    return out


def facing_of(o):
    """(world xy unit vector, role) of what an object faces, or None."""
    f = model_facing(o["build"], o["asset"])
    if f is None and o["asset"]:
        f = model_facing("street_lamp" if "lamp" in o["asset"] else "traffic_light" if "traffic" in o["asset"] else "",
                         o["asset"])
    if f is None and o["build"] in FRONT_X:
        f = (np.array([1.0, 0.0]), "front")
    if f is None:
        return None
    v = o["R"][:2, :2] @ np.asarray(f[0], float)
    return v / max(np.linalg.norm(v), 1e-9), f[1]


def traffic_prims(live: Path):
    from pxr import Usd

    lanes, crosswalks = [], []
    path = live / "layers" / "traffic.usda"
    if path.exists():
        stage = Usd.Stage.Open(str(path))
        for prim in stage.TraverseAll():
            cl = prim.GetAttribute("dimos:traffic:centerline")
            if cl and cl.Get() and prim.GetAttribute("dimos:traffic:agents").Get() == "vehicle":
                lanes.append((prim.GetName(), np.array(cl.Get(), float)[:, :2]))
            ol = prim.GetAttribute("dimos:traffic:outline")
            if ol and ol.Get() and "/crosswalks/" in str(prim.GetPath()):
                crosswalks.append((prim.GetName(), np.array(ol.Get(), float)[:, :2]))
    return lanes, crosswalks


def markings(live: Path, extra=()):
    """The markings layer's pieces: [{kind, outline (N x 2)}] (road_markings.py writes dimos:marking:kind)."""
    from pxr import Usd, UsdGeom

    out = []
    for path in [live / "layers" / "markings.usda", *map(Path, extra)]:
        if path.exists():
            out += marking_prims(Usd.Stage.Open(str(path)))
    return out


def marking_prims(stage):
    from pxr import UsdGeom

    out = []
    for prim in stage.TraverseAll():
        kind = prim.GetAttribute("dimos:marking:kind")
        if kind and kind.Get() and prim.IsA(UsdGeom.Mesh):
            pts = np.array(UsdGeom.Mesh(prim).GetPointsAttr().Get(), float)
            # road_markings.py writes each piece as 8 points (4 top, 4 bottom): a piece's centre is its top's mean
            centres = pts[: len(pts) // 8 * 8].reshape(-1, 8, 3)[:, :4, :2].mean(1) if len(pts) % 8 == 0 else pts[:, :2]
            out.append({"kind": kind.Get(), "name": prim.GetName(), "pts": pts[:, :2], "centres": centres})
    return out


# ---------------------------------------------------------------------------------------------------- the checks
def blobs(mask, min_cells):
    from scipy import ndimage

    lab, n = ndimage.label(mask)
    if not n:
        return []
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    cents = ndimage.center_of_mass(mask, lab, range(1, n + 1))
    return [(c, int(s)) for c, s in zip(cents, sizes) if s >= min_cells]


def check(sim: Path, live: Path, f: Frame, top: np.ndarray, objs, streets: Streets, grid, geo: Path, rgb: np.ndarray, extra=()):
    from scipy import ndimage
    from scipy.spatial import cKDTree

    flags = []
    tag_half = {}

    def street_half(way):
        if way["id"] not in tag_half:
            t = way["tags"]
            park = sum({"parallel": 2.4, "diagonal": 5.0, "perpendicular": 5.5}.get(v, 2.4 if v in ("lane", "yes") else 0)
                       for k, v in t.items() if k.startswith("parking") and not k.endswith(("orientation", "restriction")))
            bike = 1.5 * sum(1 for k, v in t.items() if k.startswith("cycleway") and v == "lane") * (2 if "both" in str(t) or not way["oneway"] else 1)
            tag_half[way["id"]] = (3.3 * way["lanes"] + min(park, 11) + min(bike, 3)) / 2
        return tag_half[way["id"]]

    def flag(kind, xy, why, **extra):
        flags.append({"kind": kind, "level": "info" if kind in INFO else "error", "xy": [round(float(xy[0]), 2), round(float(xy[1]), 2)], "why": why, **extra})

    # --- structure: sim tall vs lidar tall, on a 0.5 m grid, only where the lidar saw the ground
    cell = 0.5
    nx, ny = int((f.x1 - f.x0) / cell), int((f.y1 - f.y0) / cell)
    pts = np.load(sim / "map_points.npz")["xyz"]
    pts = pts[(pts[:, 0] >= f.x0) & (pts[:, 0] < f.x1) & (pts[:, 1] >= f.y0) & (pts[:, 1] < f.y1)]
    gz = grid_lookup(grid, grid["height"], pts[:, :2])
    rel = pts[:, 2] - gz
    ci = ((f.y1 - pts[:, 1]) / cell).astype(int).clip(0, ny - 1)
    cj = ((pts[:, 0] - f.x0) / cell).astype(int).clip(0, nx - 1)
    seen = np.zeros((ny, nx), int)
    np.add.at(seen, (ci[np.abs(rel) < 0.3], cj[np.abs(rel) < 0.3]), 1)
    tall_l = np.zeros((ny, nx), int)
    up = (rel > 0.8) & (rel < 25)
    np.add.at(tall_l, (ci[up], cj[up]), 1)
    lidar_tall = tall_l >= 3
    k = int(round(cell / f.mpp))
    sim_top = top[: ny * k, : nx * k].reshape(ny, k, nx, k)
    sim_top = np.nanmax(np.where(np.isnan(sim_top), -1e9, sim_top), axis=(1, 3))
    cx = f.x0 + (np.arange(nx) + 0.5) * cell
    cy = f.y1 - (np.arange(ny) + 0.5) * cell
    gxx, gyy = np.meshgrid(cx, cy)
    g_here = grid_lookup(grid, grid["height"], np.stack([gxx, gyy], -1))
    sim_tall = (sim_top - g_here) > 0.8
    rgb_small = rgb[: ny * k, : nx * k].reshape(ny, k, nx, k, 3).mean(axis=(1, 3))
    open_seen = (seen >= 2) & ~ndimage.binary_dilation(lidar_tall, iterations=2)
    walk = np.isfinite(g_here)
    for (i, j), n in blobs(sim_tall & open_seen & walk, 4):
        xy = (f.x0 + (j + 0.5) * cell, f.y1 - (i + 0.5) * cell)
        near = min(objs, key=lambda o: np.linalg.norm(o["xy"] - xy))
        what = near["id"] + f" ({near['build']})" if np.linalg.norm(near["xy"] - xy) < 2.5 else "layout (wall or slab)"
        flag("open_space_modelled", xy, f"{n * cell * cell:.1f} m^2 modelled over 0.8 m where the lidar saw open ground: {what}")
    for (i, j), n in blobs(lidar_tall & ~ndimage.binary_dilation(sim_tall, iterations=1) & walk, 8):
        xy = (f.x0 + (j + 0.5) * cell, f.y1 - (i + 0.5) * cell)
        flag("lidar_unmodelled", xy, f"{n * cell * cell:.1f} m^2 of lidar structure over 0.8 m with nothing modelled")

    road = road_mask(grid)
    on_road = lambda xy: grid_lookup(grid, road.astype(np.uint8), xy) == 1
    road_d = ndimage.distance_transform_edt(~road) * grid["cell"]  # metres from the road surface
    dist_road = lambda xy: grid_lookup(grid, road_d, xy)

    # the street band: within the OSM street's tagged width of its centreline (the far half of a street the walk
    # did not cross has no road labels)
    def band_excess(xy):
        way, d, _ = streets.nearest(xy)
        return d - street_half(way), way

    lanes, crosswalks = traffic_prims(live)
    lane_pts = np.vstack([c for _, c in lanes]) if lanes else np.zeros((0, 2))
    lane_dir = np.vstack([np.gradient(c, axis=0) / np.maximum(np.linalg.norm(np.gradient(c, axis=0), axis=1, keepdims=True), 1e-9) for _, c in lanes]) if lanes else np.zeros((0, 2))
    lane_tree = cKDTree(lane_pts) if len(lane_pts) else None
    curbs = np.vstack([np.array(r, float) for r in json.loads((sim / "model" / "ground" / "curbs.json").read_text())["curbs"] if len(r) >= 2])
    curb_tree = cKDTree(curbs[:, :2])

    def on_street(xy):
        dr = float(dist_road(xy))
        ex, way = band_excess(xy)
        return (np.isfinite(dr) and dr <= 1.5) or ex <= 1.0, dr, ex, way

    from matplotlib.path import Path as MPath

    footprints = footprints_in_map(geo)
    # --- cars: on the road (a lane or parking lane), parallel to the street unless it parks at an angle, with a one-way's flow
    for o in objs:
        if o["build"] != "car":
            continue
        v, _ = facing_of(o)
        ok, dr, ex, way = on_street(o["xy"])
        _, d, along = streets.nearest(o["xy"])
        cos = abs(float(v @ along))
        dc = curb_tree.query(o["xy"])[0]
        if lane_tree is not None:
            dl, kl = lane_tree.query(o["xy"])
            off_lane = np.degrees(np.arccos(min(abs(float(v @ lane_dir[kl])), 1.0)))
        else:
            dl, off_lane = np.inf, np.nan
        where = f"curb {dc:.1f} m, traffic lane {dl:.1f} m, {off_lane:.0f} deg off the lane, {np.degrees(np.arccos(min(cos, 1))):.0f} deg off {way['name']}"
        orient = " ".join(f"{k}={way['tags'][k]}" for k in way["tags"] if "parking" in k)
        angled = any(t in orient for t in ("perpendicular", "diagonal"))
        in_lot = next((b["id"] for b, fp in footprints if MPath(fp).contains_point(o["xy"])), None)
        if not ok and in_lot:
            continue  # parked off-street, in a lot under or inside OSM building in_lot
        if not ok:
            flag("car_off_lane", o["xy"], f"{o['id']} off the street ({ex:.1f} m past {way['name']}'s tagged width, road labels {dr:.1f} m): {where}", id=o["id"])
        elif cos < 0.9 and not angled:
            flag("car_off_lane", o["xy"], f"{o['id']} at an angle on a street with {orient or 'no parking tags'} (parallel only): {where}", id=o["id"])
        if way["oneway"] and ok and cos > 0.7 and float(v @ along) * way["oneway"] < 0:
            flag("car_against_oneway", o["xy"], f"{o['id']} faces against one-way {way['name']}: {where}", id=o["id"])

    # --- lamps, signals, signs
    for o in objs:
        fc = facing_of(o)
        if fc is None or fc[1] in ("front",):
            continue
        v, role = fc
        if role == "arm":
            # the road is across the nearest curb (its road side), else toward the nearest street's centreline
            dc, kc = curb_tree.query(o["xy"])
            if dc < 8:
                near = np.linalg.norm(curbs[:, :2] - curbs[kc, :2], axis=1) < 2.0
                to_road = -curbs[near, 4:6].mean(0)
            else:
                way, d, along = streets.nearest(o["xy"])
                to_road = np.array([-along[1], along[0]])
                to_road *= np.sign(float(to_road @ (way["xy"].mean(0) - o["xy"]))) or 1
            to_road /= max(np.linalg.norm(to_road), 1e-9)
            ang = np.degrees(np.arccos(np.clip(float(v @ to_road), -1, 1)))
            tip = o["xy"] + v * 2.0
            if ang > 45:
                flag("lamp_arm_off_road", o["xy"], f"{o['id']} ({o['asset']}) arm {ang:.0f} deg off the way to the road (tip {float(dist_road(tip)):.1f} m from road labels)", id=o["id"])
        else:
            way, d, along = streets.nearest(o["xy"])
            if d > 25:
                continue
            want = -along * (way["oneway"] or 1)  # face the traffic coming at it
            ang = np.degrees(np.arccos(np.clip(abs(float(v @ want)) if o["build"] == "sign_pole" else float(v @ want), -1, 1)))
            if ang > 60 and not (not way["oneway"] and abs(float(v @ along)) > 0.5):
                flag("facing_off", o["xy"], f"{o['id']} ({o['build']}) faces {ang:.0f} deg off {way['name']}'s oncoming traffic", id=o["id"])

    # --- crosswalks: traffic layer's and the markings layer's
    anchors = np.vstack([streets.junctions] + [c["xy"][None] for c in streets.crossings]) if len(streets.junctions) else np.zeros((0, 2))
    marks = markings(live, extra)
    xw = [(n, c) for n, c in crosswalks] + [(m["name"], m["pts"]) for m in marks if m["kind"] == "crosswalk"]
    for name, outline in xw:
        c = outline.mean(0)
        d = np.min(np.linalg.norm(anchors - c, axis=1)) if len(anchors) else np.inf
        if d > 15:
            flag("crosswalk_mid_block", c, f"{name}: {d:.0f} m from the nearest OSM intersection or crossing")

    # --- road with no lane structure: OSM streets sampled every 10 m on the road surface
    lane_line_pts = np.vstack([m["pts"] for m in marks if m["kind"] in ("lane_line", "center_line", "edge_line")]) if marks else np.zeros((0, 2))
    tree = cKDTree(lane_line_pts) if len(lane_line_pts) else None
    for w in streets.ways:
        xy = w["xy"]
        for a, b in zip(xy[:-1], xy[1:]):
            n = max(int(np.linalg.norm(b - a) / 10), 1)
            for t in (np.arange(n) + 0.5) / n:
                p = a + (b - a) * t
                if not (f.x0 <= p[0] < f.x1 and f.y0 <= p[1] < f.y1) or not on_road(p):
                    continue
                if tree is None or tree.query(p)[0] > 4.0 * w["lanes"]:
                    flag("road_no_lanes", p, f"{w['name']} ({w['lanes']} lanes{', one-way' if w['oneway'] else ''}): no lane line within the road here")

    # --- markings off the road: the face under a piece is not the layout's road (road_markings.py's own rule,
    # re-checked on what is published), or the camera's labels (rough near curbs) call it sidewalk with no road within 1.5 m
    if marks:
        from ground_surface import GroundSurface
        from road_markings import INSET, RAMP, ROAD, kinds_of, live_ref

        lay, dock = live_ref(live, "layout"), live_ref(live, "dock")
        gs = GroundSurface.from_layers([lay] + ([dock] if dock else []))
        piece_kind = kinds_of(lay)
        side_lab = grid["labels"] == grid["names"].index("sidewalk")
        bad = []
        for m in marks:
            for c in m["centres"]:
                z, src = gs.hits(c[0], c[1], with_src=True)
                kinds = [piece_kind(src[j]) for j in np.argsort(-z)] if len(z) else []
                support = next((k for k in kinds if k not in INSET), "nothing")
                on_sidewalk = grid_lookup(grid, side_lab.astype(np.uint8), c) == 1 and dist_road(c) > 1.5
                ok_kinds = RAMP if m["kind"] == "crosswalk" else ROAD
                if support not in ok_kinds or on_sidewalk:
                    bad.append((c, m["kind"], support if support not in ok_kinds else "sidewalk labels"))
        cells = {}
        for c, k, why in bad:
            cells.setdefault((int(c[0] // 3), int(c[1] // 3)), []).append((c, k, why))
        for group in cells.values():
            c = np.mean([g[0] for g in group], axis=0)
            flag("marking_off_road", c, f"{len(group)} {group[0][1]} piece(s) on {group[0][2]}, not the road")

    # --- traffic lanes off the road: off the road labels and outside the OSM street's tagged width
    for name, c in lanes:
        dd = dist_road(c)
        ex = np.array([band_excess(q)[0] for q in c])
        bad = (~np.isfinite(dd) | (dd > 1.0)) & (ex > 1.0)
        lab, n = ndimage.label(bad)
        for k in range(1, n + 1):
            seg = c[lab == k]
            length = float(np.sum(np.linalg.norm(np.diff(seg, axis=0), axis=1))) if len(seg) > 1 else 0.0
            if length >= 5:
                flag("lane_off_road", seg[len(seg) // 2], f"traffic lane {name}: {length:.0f} m runs {np.nanmax(np.where(np.isfinite(dd[lab == k]), dd[lab == k], 0)):.1f} m off the road surface", length_m=round(length, 1))
    # --- ground drawn far past the data, and buildings with no roof (OSM footprints the render shows open)
    drawn = sim_top > -1e8
    seen_d = ndimage.distance_transform_edt(seen < 1) * cell
    beyond = drawn & (seen_d > 20)
    if beyond.sum() * cell * cell > 200:
        ii, jj = np.nonzero(beyond)
        xy = (f.x0 + (jj.mean() + 0.5) * cell, f.y1 - (ii.mean() + 0.5) * cell)
        flag("ground_past_data", xy, f"{beyond.sum() * cell * cell:,.0f} m^2 of ground drawn more than 20 m from any lidar ground point "
             f"(of {drawn.sum() * cell * cell:,.0f} m^2 drawn): the fallback plane runs past the recording")
    for b, xy in footprints:
        c = xy.mean(0)
        ci_, cj_ = int((f.y1 - c[1]) / cell), int((c[0] - f.x0) / cell)
        if not (0 <= ci_ < ny and 0 <= cj_ < nx) or seen_d[ci_, cj_] > 40:  # only the buildings the walk passed
            continue
        inside = MPath(xy).contains_points(np.c_[gxx.ravel(), gyy.ravel()]).reshape(gxx.shape)
        if inside.sum() < 40:
            continue
        roofed = ((sim_top - g_here) > 3.0) & inside
        if roofed.sum() / inside.sum() < 0.2:
            flag("no_roof", c, f"OSM building {b['id']} ({inside.sum() * cell * cell:,.0f} m^2, {b['tags'].get('building:levels', '?')} levels): "
                 f"{roofed.sum() / inside.sum():.0%} of its footprint drawn over 3 m from above (walls only, no roof)")

    # --- road vs sidewalk from above: the render's mean colour over each label
    names = grid["names"]
    lab_here = grid_lookup(grid, grid["labels"], np.stack([gxx, gyy], -1))
    rgb_c = rgb_small
    notes = {}
    for nm in ("road", "sidewalk"):
        m = (lab_here == names.index(nm)) & drawn
        if m.any():
            notes[f"{nm}_rgb_from_above"] = [int(v) for v in rgb_c[m].mean(0)]
    if len(notes) == 2:
        d = float(np.linalg.norm(np.subtract(notes["road_rgb_from_above"], notes["sidewalk_rgb_from_above"])))
        notes["road_vs_sidewalk_rgb_distance"] = round(d, 1)
        if d < 25:
            ii, jj = np.nonzero(lab_here == names.index("sidewalk"))
            flag("road_like_sidewalk", (f.x0 + (jj.mean() + 0.5) * cell, f.y1 - (ii.mean() + 0.5) * cell),
                 f"from above the road ({notes['road_rgb_from_above']}) and the sidewalk ({notes['sidewalk_rgb_from_above']}) are {d:.0f} apart in RGB: hard to tell apart")
    return flags, lanes, xw, marks, notes


# ---------------------------------------------------------------------------------------------------- drawing
def svg_overlay(f: Frame, objs, streets, geo, lanes, xw, marks, flags, heat_rgb, numbered=True):
    s = []
    sw = max(2.0, 0.25 / f.mpp)
    for b, xy in footprints_in_map(geo):
        p = f.px(xy)
        if (p[:, 0].max() < 0) or (p[:, 1].max() < 0) or (p[:, 0].min() > f.w) or (p[:, 1].min() > f.h):
            continue
        s.append(f'<polygon points="{" ".join(f"{u:.0f},{v:.0f}" for u, v in p)}" fill="none" stroke="#ff8c1a" stroke-width="{sw:.1f}" stroke-opacity="0.8"/>')
    for w in streets.ways:
        p = f.px(w["xy"])
        s.append(f'<polyline points="{" ".join(f"{u:.0f},{v:.0f}" for u, v in p)}" fill="none" stroke="#ffd60a" stroke-width="{sw * 1.5:.1f}" stroke-dasharray="{sw * 8:.0f},{sw * 5:.0f}" stroke-opacity="0.85"/>')
        if w["oneway"]:
            mid = len(w["xy"]) // 2
            a, b = (w["xy"][max(mid - 1, 0)], w["xy"][min(mid, len(w["xy"]) - 1)])[:: w["oneway"]]
            d = (b - a) / max(np.linalg.norm(b - a), 1e-9)
            (u0, v0), (u1, v1) = f.px(np.array([(a + b) / 2, (a + b) / 2 + d * 6]))
            s.append(f'<line x1="{u0:.0f}" y1="{v0:.0f}" x2="{u1:.0f}" y2="{v1:.0f}" stroke="#ffd60a" stroke-width="{sw * 2:.1f}" marker-end="url(#ah_y)"/>')
    for j in streets.junctions:
        u, v = f.px(j)
        s.append(f'<circle cx="{u:.0f}" cy="{v:.0f}" r="{sw * 6:.0f}" fill="none" stroke="#ffd60a" stroke-width="{sw:.1f}"/>')
    for c in streets.crossings:
        u, v = f.px(c["xy"])
        s.append(f'<rect x="{u - sw * 3:.0f}" y="{v - sw * 3:.0f}" width="{sw * 6:.0f}" height="{sw * 6:.0f}" fill="#ffd60a"/>')
    for name, c in lanes:
        p = f.px(c)
        s.append(f'<polyline points="{" ".join(f"{u:.0f},{v:.0f}" for u, v in p)}" fill="none" stroke="#0a84ff" stroke-width="{sw:.1f}" stroke-dasharray="{sw * 2:.0f},{sw * 2:.0f}"/>')
    for name, c in xw:
        p = f.px(c)
        s.append(f'<polygon points="{" ".join(f"{u:.0f},{v:.0f}" for u, v in p)}" fill="none" stroke="#ffffff" stroke-width="{sw:.1f}" stroke-dasharray="{sw:.0f},{sw:.0f}"/>')
    for o in objs:
        fc = facing_of(o)
        if fc is None:
            continue
        v, role = fc
        length = {"car": 3.0, "arm": 2.0}.get(o["build"], 2.0 if role == "arm" else 1.5)
        (u0, v0), (u1, v1) = f.px(np.array([o["xy"], o["xy"] + v * length]))
        col = {"car": "#30d158", "bench": "#64d2ff"}.get(o["build"], "#bf5af2" if role != "front" else "#ffffff")
        s.append(f'<line x1="{u0:.1f}" y1="{v0:.1f}" x2="{u1:.1f}" y2="{v1:.1f}" stroke="{col}" stroke-width="{sw:.1f}" marker-end="url(#ah)"/>')
        s.append(f'<circle cx="{u0:.1f}" cy="{v0:.1f}" r="{sw:.1f}" fill="{col}"/>')
    if numbered:
        for n, fl in enumerate(flags, 1):
            u, v = f.px(fl["xy"])
            col = COLORS[fl["kind"]] if fl["level"] == "error" else "#8e8e93"
            dash = "" if fl["level"] == "error" else f' stroke-dasharray="{sw * 2:.0f},{sw * 2:.0f}"'
            s.append(f'<circle cx="{u:.0f}" cy="{v:.0f}" r="{sw * 7:.0f}" fill="none" stroke="{col}" stroke-width="{sw * 1.2:.1f}"{dash}/>')
            s.append(f'<text x="{u + sw * 8:.0f}" y="{v + sw * 3:.0f}" font-size="{sw * 9:.0f}" fill="{col}" stroke="#000" stroke-width="{sw * 0.6:.1f}" paint-order="stroke">{n}</text>')
    defs = (f'<defs><marker id="ah" markerWidth="4" markerHeight="4" refX="3" refY="2" orient="auto"><path d="M0,0 L4,2 L0,4 z" fill="context-stroke"/></marker>'
            f'<marker id="ah_y" markerWidth="4" markerHeight="4" refX="3" refY="2" orient="auto"><path d="M0,0 L4,2 L0,4 z" fill="#ffd60a"/></marker></defs>')
    return defs + "\n".join(s)


def main():
    from PIL import Image

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sim_live", type=Path)
    ap.add_argument("--zone", action="append", default=[], help="a zone (repeatable): the extent is their union")
    ap.add_argument("--extent", help="X0,Y0,X1,Y1 in map metres")
    ap.add_argument("--mpp", type=float, default=0.1)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--geo", type=Path)
    ap.add_argument("--recording", type=Path)
    ap.add_argument("--tiles", type=int, default=12, help="zoomed tiles in the flag sheet")
    ap.add_argument("--tile-m", type=float, default=24.0)
    ap.add_argument("--with", dest="with_layer", action="append", default=[], help="an unpublished layer (USD) rendered and checked over the live scene, to preview it before scene_ws put")
    ap.add_argument("--intersections", action="store_true", help="also one plain render per OSM intersection (DIR/intersections/, intersections.jpg)")
    ap.add_argument("--reuse-render", action="store_true", help="keep DIR/render.png (only the checks changed)")
    a = ap.parse_args()
    sim = a.sim_live.resolve()
    live = sim / "live"
    geo = (a.geo or sim.parent / "geo").resolve()
    zones = json.loads((live / "ws" / "zones.json").read_text())["zones"]
    if a.extent:
        x0, y0, x1, y1 = map(float, a.extent.split(","))
    else:
        corners = np.vstack([np.array(zones[z]) for z in (a.zone or zones)])
        (x0, y0), (x1, y1) = corners.min(0), corners.max(0)
    f = Frame(x0, y0, x1, y1, a.mpp)
    version = (live / "ws" / "version").read_text().strip()
    out = (a.out or sim / "verify" / "topdown" / f"v{version}{'_' + '_'.join(a.zone) if a.zone else ''}").resolve()
    out.mkdir(parents=True, exist_ok=True)
    recording = a.recording or next(sim.parent.glob("*.mcap"))

    if a.reuse_render and (out / "render.png").exists():
        rgb = np.asarray(Image.open(out / "render.png").convert("RGB"))
        top = np.load(out / "top.npz")["top"]
        version = json.loads((out / "render.json").read_text())["version"] if (out / "render.json").exists() else version
    else:
        rgb, top = render(live, f, out, a.with_layer)
        np.savez_compressed(out / "top.npz", top=top.astype(np.float32))
        (out / "render.json").write_text(json.dumps({"version": version, "extent": [x0, y0, x1, y1], "mpp": f.mpp, "alt_m": ALT}))
    heat = np.asarray(Image.open(heatmap(recording, f, geo / "topdown")).convert("RGB")).astype(float)
    print(f"render {f.w}x{f.h} at {f.mpp} m/px, v{version}; heatmap {heat.shape[1]}x{heat.shape[0]}")

    grid = ground_grid(sim)
    streets = Streets(geo)
    objs = scene_objects(live)
    flags, lanes, xw, marks, notes = check(sim, live, f, top, objs, streets, grid, geo, rgb, a.with_layer)
    counts = {}
    for fl in flags:
        counts[fl["kind"]] = counts.get(fl["kind"], 0) + 1
    (out / "flags.json").write_text(json.dumps({"version": version, "extent": [x0, y0, x1, y1], "mpp": f.mpp,
                                                "counts": counts, "notes": notes, "flags": flags}, indent=1))

    # the base: the render with the lidar's structure (bright heatmap pixels) tinted cyan over it
    lum = heat.mean(-1)
    struct = np.clip((lum - 60) / 120, 0, 1)[..., None] * 0.4
    base = rgb.astype(float) * (1 - struct) + np.array([0, 230, 255]) * struct
    Image.fromarray(base.clip(0, 255).astype(np.uint8)).save(out / "_base.png")
    svg = svg_overlay(f, objs, streets, geo, lanes, xw, marks, flags, heat)
    (out / "overlay.svg").write_text(svg)
    errs = sorted({fl["kind"] for fl in flags if fl["level"] == "error"})
    infos = sorted({fl["kind"] for fl in flags if fl["level"] == "info"})
    items = [f"{k} {counts[k]}" for k in errs] + ([f"info (OSM disagrees, grey dashed): {', '.join(f'{k} {counts[k]}' for k in infos)}"] if infos else [])
    legend = (f"sim_live v{version} from above, {f.mpp} m/px, north up\\ncyan: lidar structure (dtk heatmap)\\nyellow dashed: OSM streets (arrow: one-way)"
              "\\n  circles: intersections, squares: crossings\\norange: OSM buildings\\nblue dotted: traffic lanes\\nwhite dashed: crosswalks"
              "\\narrows: car green, lamp arm / signal purple,\\n  bench light blue, two-wheeler white\\nflags (numbered circles):\\n  "
              + "\\n  ".join(items or ["none"]))
    subprocess.run(["timeout", "-k", "30", "600", "dtk", "markup_image", str(out / "_base.png"), str(out / "overlay.svg"),
                    "--label", legend, "--font-size", str(max(14, f.w // 120)), "--quality", "80", "-o", str(out / "topdown.jpg")], check=True)
    subprocess.run(["timeout", "-k", "30", "600", "dtk", "markup_image", "concat", str(out / "render.png"),
                    str(geo / "topdown" / f"heat_{f.tag()}.png"), "-o", str(out / "heat_side.jpg"), "--quality", "75",
                    "--scale", str(min(1.0, 3000 / (2 * f.w)))], check=True)

    # zoomed tiles of the flags: one per flag up to --tiles (the most kinds first), render+overlay | heatmap
    marked = np.asarray(Image.open(out / "topdown.jpg").convert("RGB"))
    tiles, seen_kind = [], {}
    order = sorted(range(len(flags)), key=lambda i: (seen_kind.setdefault(flags[i]["kind"], len(seen_kind)), i))
    order = sorted(order, key=lambda i: (flags[i]["level"] != "error", [fl["kind"] for fl in flags][: i + 1].count(flags[i]["kind"])))[: a.tiles]
    (out / "tiles").mkdir(exist_ok=True)
    half = int(a.tile_m / 2 / f.mpp)
    for i in order:
        fl = flags[i]
        u, v = f.px(fl["xy"]).astype(int)
        box = (max(u - half, 0), max(v - half, 0), min(u + half, f.w), min(v + half, f.h))
        for name, img in (("sim", marked), ("heat", heat.astype(np.uint8))):
            Image.fromarray(img[box[1]:box[3], box[0]:box[2]]).save(out / "tiles" / f"{i + 1}_{name}.jpg", quality=85)
        tiles.append({"image": f"tiles/{i + 1}_sim.jpg", "caption": f"{i + 1}. {fl['kind']}: {fl['why'][:90]}"})
        tiles.append({"image": f"tiles/{i + 1}_heat.jpg", "caption": f"{i + 1}. lidar heatmap"})
    if tiles:
        spec = {"title": f"top-down flags, v{version} ({len(flags)} flags; {', '.join(f'{k} {v}' for k, v in sorted(counts.items()))})",
                "tiles": tiles, "cols": 4, "height": 420, "quality": 80}
        (out / "sheet.json").write_text(json.dumps(spec))
        subprocess.run(["timeout", "-k", "30", "600", "dtk", "markup_image", "sheet", str(out / "sheet.json"), "-o", str(out / "sheet.jpg")], check=True)
    (out / "_base.png").unlink()
    if a.intersections:
        # one plain render per OSM intersection (junctions 30 m apart merged), 50 m square, named by its streets
        clusters = []
        for j in streets.junctions:
            if not (f.x0 + 10 < j[0] < f.x1 - 10 and f.y0 + 10 < j[1] < f.y1 - 10):
                continue
            for c in clusters:
                if np.linalg.norm(np.mean(c, axis=0) - j) < 30:
                    c.append(j)
                    break
            else:
                clusters.append([j])
        (out / "intersections").mkdir(exist_ok=True)
        tiles = []
        for c in clusters:
            centre = np.mean(c, axis=0)
            names = sorted({streets.nearest(centre + 12 * np.array([np.cos(t), np.sin(t)]))[0]["name"] for t in np.linspace(0, 2 * np.pi, 12, endpoint=False)})
            u, v = f.px(centre).astype(int)
            half = int(25 / f.mpp)
            crop = rgb[max(v - half, 0): v + half, max(u - half, 0): u + half]
            name = "_".join(n.replace(" ", "") for n in names)
            Image.fromarray(np.ascontiguousarray(crop)).save(out / "intersections" / f"{name}.jpg", quality=88)
            tiles.append({"image": f"intersections/{name}.jpg", "caption": f"{' & '.join(names)} ({centre[0]:.0f}, {centre[1]:.0f}), 50 m, north up"})
        if tiles:
            (out / "intersections.json").write_text(json.dumps({"title": f"intersections from above, v{version}", "tiles": tiles, "cols": 3, "height": 500, "quality": 85}))
            subprocess.run(["timeout", "-k", "30", "600", "dtk", "markup_image", "sheet", str(out / "intersections.json"), "-o", str(out / "intersections.jpg")], check=True)
            print(f"-> {out / 'intersections.jpg'} ({len(tiles)} intersections)")
    for n, fl in enumerate(flags, 1):
        print(f"{n:3d} {fl['kind']:20s} ({fl['xy'][0]:7.1f}, {fl['xy'][1]:7.1f})  {fl['why']}")
    print(json.dumps(counts))
    print(f"-> {out / 'topdown.jpg'}  {out / 'sheet.jpg' if tiles else ''}")


if __name__ == "__main__":
    main()
