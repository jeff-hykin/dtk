"""Far buildings for a recording2sim scene: place the map on the earth with the recording's GPS, pull the
OpenStreetMap building footprints in a ring beyond what the lidar saw, and extrude them into one low-detail USD
layer (plain grey boxes, lit by the scene) that stands between the modelled block and the sky dome.

    python far_buildings.py gps-fit  RECORDING.mcap SIM_BUILD OUTDIR   # OUTDIR/gps_fit.json (+ gps_track.npz)
    python far_buildings.py osm      OUTDIR [--radius 550]             # OUTDIR/osm_buildings.json (Overpass)
    python far_buildings.py usd      OUTDIR SIM_BUILD [--inner 50 --outer 500]   # OUTDIR/far_buildings.usda
    python far_buildings.py topdown  OUTDIR SIM_BUILD                   # OUTDIR/topdown.png (map points + footprints)

gps-fit: horizontal only (GPS altitude drifts tens of meters over a walk). The camera path (traj.npz, map frame)
is interpolated at each /gps/fix stamp and a 2D rigid transform map -> local east/north is fit with Huber IRLS
(a similarity fit is reported too, as a check that the map's scale is right). The map's origin lat/lon and the
compass bearing of its +x axis come out of it.

usd: a building is kept when its footprint lies between --inner m from the nearest map point of the walk's
footprint (the camera path, buffered) and --outer m from the path. Height: OSM `height`, else `building:levels`
x 3.2 m + 1 m, else a default by building type. The base sits on the ground height of the nearest walked ground
(SIM_BUILD/ground.npz height grid), extended flat beyond it, sunk 2 m so it never floats on a slope.
"""

import argparse
import json
import math
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

EARTH_RADIUS = 6378137.0
OVERPASS = ["https://overpass-api.de/api/interpreter", "https://overpass.private.coffee/api/interpreter",
            "https://overpass.kumi.systems/api/interpreter"]


def to_enu(lat, lon, lat0, lon0):
    east = np.radians(np.asarray(lon) - lon0) * EARTH_RADIUS * math.cos(math.radians(lat0))
    north = np.radians(np.asarray(lat) - lat0) * EARTH_RADIUS
    return np.stack([east, north], axis=-1)


def from_enu(en, lat0, lon0):
    lat = lat0 + np.degrees(en[..., 1] / EARTH_RADIUS)
    lon = lon0 + np.degrees(en[..., 0] / (EARTH_RADIUS * math.cos(math.radians(lat0))))
    return lat, lon


def fit_2d(src, dst, weights, similarity):
    w = weights / weights.sum()
    mu_s, mu_d = w @ src, w @ dst
    s0, d0 = src - mu_s, dst - mu_d
    cov = (d0 * w[:, None]).T @ s0
    u, sig, vt = np.linalg.svd(cov)
    fix = np.diag([1.0, np.sign(np.linalg.det(u @ vt))])
    rot = u @ fix @ vt
    scale = (sig * np.diag(fix)).sum() / (w @ (s0 ** 2).sum(1)) if similarity else 1.0
    return scale, rot, mu_d - scale * rot @ mu_s


def robust_fit(src, dst, similarity, huber=3.0, iters=30):
    weights = np.ones(len(src))
    for _ in range(iters):
        scale, rot, trans = fit_2d(src, dst, weights, similarity)
        resid = np.linalg.norm(dst - (scale * src @ rot.T + trans), axis=1)
        weights = np.where(resid <= huber, 1.0, huber / np.maximum(resid, 1e-9))
    return scale, rot, trans, resid


def cmd_gps_fit(args):
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory

    traj = np.load(args.sim_build / "traj.npz")
    cam_ts, cam_xy = traj["ts"], traj["T_map_cam"][:, :2, 3]
    fixes = []
    with open(args.recording, "rb") as f:
        reader = make_reader(f, decoder_factories=[DecoderFactory()])
        for _, channel, _, msg in reader.iter_decoded_messages(topics=["/gps/fix", "gps/fix"]):
            if msg.status.status < 0 or not np.isfinite(msg.latitude):
                continue
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            fixes.append((stamp, msg.latitude, msg.longitude, msg.altitude, msg.position_covariance[0]))
    fixes = np.array(fixes)
    inside = (fixes[:, 0] >= cam_ts[0]) & (fixes[:, 0] <= cam_ts[-1])
    fixes = fixes[inside]
    lat0, lon0 = float(np.median(fixes[:, 1])), float(np.median(fixes[:, 2]))
    gps_en = to_enu(fixes[:, 1], fixes[:, 2], lat0, lon0)

    # the GPS stamp may lag the fix it reports: pick the time shift with the smallest robust residual
    best = None
    for shift in np.arange(-30.0, 30.01, 0.5):
        map_xy = np.stack([np.interp(fixes[:, 0] + shift, cam_ts, cam_xy[:, i]) for i in range(2)], axis=1)
        scale, rot, trans, resid = robust_fit(map_xy, gps_en, similarity=False)
        if best is None or np.median(resid) < best[0]:
            best = (float(np.median(resid)), float(shift), map_xy)
    _, shift, map_xy = best
    scale, rot, trans, resid = robust_fit(map_xy, gps_en, similarity=False)
    sim_scale, sim_rot, sim_trans, sim_resid = robust_fit(map_xy, gps_en, similarity=True)

    yaw_east = math.degrees(math.atan2(rot[1, 0], rot[0, 0]))  # map +x measured from east, counterclockwise
    origin_lat, origin_lon = from_enu(trans, lat0, lon0)
    out = {
        "how": "2D rigid fit map(odom) xy -> local east/north (equirectangular about lat0/lon0), Huber IRLS 3 m, "
               "camera path interpolated at each /gps/fix header stamp + time_shift_s; horizontal only",
        "lat0": lat0, "lon0": lon0,
        "R_enu_map": rot.tolist(), "t_enu_map": trans.tolist(),
        "map_origin_lat": float(origin_lat), "map_origin_lon": float(origin_lon),
        "map_x_axis_yaw_from_east_deg": yaw_east,
        "map_x_axis_compass_bearing_deg": (90.0 - yaw_east) % 360.0,
        "time_shift_s": shift,
        "n_fixes": int(len(fixes)),
        "residual_m": {"median": float(np.median(resid)), "rms": float(np.sqrt((resid ** 2).mean())),
                       "p90": float(np.percentile(resid, 90)), "max": float(resid.max()),
                       "share_over_10m": float((resid > 10).mean())},
        "similarity_check": {"scale": float(sim_scale), "median_m": float(np.median(sim_resid)),
                             "yaw_from_east_deg": math.degrees(math.atan2(sim_rot[1, 0], sim_rot[0, 0]))},
        "altitude_m": {"first": float(fixes[0, 3]), "last": float(fixes[-1, 3]),
                       "range": float(np.ptp(fixes[:, 3]))},
    }
    args.outdir.mkdir(parents=True, exist_ok=True)
    (args.outdir / "gps_fit.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(args.outdir / "gps_track.npz", stamp=fixes[:, 0], lat=fixes[:, 1], lon=fixes[:, 2],
                        gps_en=gps_en, map_xy=map_xy, resid=resid)
    print(json.dumps(out, indent=1))


def load_fit(outdir):
    fit = json.loads((outdir / "gps_fit.json").read_text())
    return fit, np.array(fit["R_enu_map"]), np.array(fit["t_enu_map"])


def enu_to_map(en, rot, trans):
    return (en - trans) @ rot  # inverse of en = R @ map + t


def cmd_osm(args):
    fit, rot, trans = load_fit(args.outdir)
    traj = np.load(args.sim_build / "traj.npz")
    center_en = rot @ traj["T_map_cam"][:, :2, 3].mean(0) + trans
    lat, lon = from_enu(center_en, fit["lat0"], fit["lon0"])
    query = f"""[out:json][timeout:90];
(way["building"](around:{args.radius},{lat},{lon});
 relation["building"](around:{args.radius},{lat},{lon}););
out geom tags;"""
    data = None
    for url in OVERPASS:  # public mirrors; the main one often answers 502/504 under load
        request = urllib.request.Request(url, data=urllib.parse.urlencode({"data": query}).encode(),
                                         headers={"User-Agent": "recording2sim-far-buildings"})
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                data = json.loads(response.read())
            break
        except OSError as error:
            print(f"{url}: {error}", file=sys.stderr)
    if data is None:
        raise SystemExit("every Overpass mirror failed")
    buildings = []
    for element in data["elements"]:
        rings = []
        if element["type"] == "way" and "geometry" in element:
            rings = [element["geometry"]]
        elif element["type"] == "relation":
            rings = [m["geometry"] for m in element.get("members", []) if m.get("role") == "outer" and "geometry" in m]
        for ring in rings:
            if len(ring) >= 4:
                buildings.append({"id": f'{element["type"][0]}{element["id"]}', "tags": element.get("tags", {}),
                                  "latlon": [[p["lat"], p["lon"]] for p in ring]})
    (args.outdir / "osm_buildings.json").write_text(json.dumps(
        {"source": "OpenStreetMap contributors (ODbL), Overpass API", "center": [lat, lon], "radius_m": args.radius,
         "buildings": buildings}))
    tagged = sum(1 for b in buildings if "height" in b["tags"] or "building:levels" in b["tags"])
    print(f"{len(buildings)} footprints within {args.radius} m of {lat:.6f},{lon:.6f}; {tagged} with height or levels")


def facade_samples(sim_build, step=0.5):
    samples = []
    for name in ("detect/facades.json", "model/facades_extra.json"):
        path = sim_build / name
        if path.exists():
            for f in json.loads(path.read_text())["facades"]:
                p0, p1 = np.array(f["p0"]), np.array(f["p1"])
                n = max(2, int(np.linalg.norm(p1 - p0) / step))
                samples.append(p0 + np.linspace(0, 1, n)[:, None] * (p1 - p0))
    return np.concatenate(samples)


def cmd_align(args):
    """Refine the GPS fit by snapping the lidar facades onto the OSM building outlines (2D trimmed ICP, rigid)."""
    from scipy.spatial import cKDTree

    fit, rot, trans = load_fit(args.outdir)
    if "gps_only" in fit:  # re-running: start again from the GPS-only fit
        rot, trans = np.array(fit["gps_only"]["R_enu_map"]), np.array(fit["gps_only"]["t_enu_map"])
    osm = json.loads((args.outdir / "osm_buildings.json").read_text())
    edges = []
    for b in osm["buildings"]:
        ll = np.array(b["latlon"])
        en = to_enu(ll[:, 0], ll[:, 1], fit["lat0"], fit["lon0"])
        for a, c in zip(en[:-1], en[1:]):
            n = max(2, int(np.linalg.norm(c - a) / 0.25))
            edges.append(a + np.linspace(0, 1, n)[:, None] * (c - a))
    tree = cKDTree(np.concatenate(edges))
    facades = facade_samples(args.sim_build)
    report = {}

    def distances(r, t):
        return tree.query(facades @ r.T + t)[0]

    before = distances(rot, trans)
    r, t = rot.copy(), trans.copy()
    for gate in [8.0] * 10 + [4.0] * 10 + [2.0] * 10:
        moved = facades @ r.T + t
        dist, idx = tree.query(moved)
        keep = dist < gate
        _, dr, dt = fit_2d(moved[keep], tree.data[idx[keep]], np.ones(keep.sum()), similarity=False)
        r, t = dr @ r, dr @ t + dt
    after = distances(r, t)
    shift = np.linalg.norm(t - trans + (r - rot) @ facades.mean(0))
    dyaw = math.degrees(math.atan2(r[1, 0], r[0, 0]) - math.atan2(rot[1, 0], rot[0, 0]))
    stats = lambda d: {"median": float(np.median(d)), "p75": float(np.percentile(d, 75)),
                       "share_within_1m": float((d < 1).mean()), "share_within_2m": float((d < 2).mean())}
    report = {"facade_samples": int(len(facades)), "facade_to_osm_edge_m_gps_only": stats(before),
              "facade_to_osm_edge_m_refined": stats(after), "refine_shift_m_at_block": float(shift),
              "refine_yaw_deg": dyaw}
    if "gps_only" not in fit:
        fit["gps_only"] = {"R_enu_map": fit["R_enu_map"], "t_enu_map": fit["t_enu_map"],
                           "map_origin_lat": fit["map_origin_lat"], "map_origin_lon": fit["map_origin_lon"],
                           "map_x_axis_compass_bearing_deg": fit["map_x_axis_compass_bearing_deg"]}
    yaw_east = math.degrees(math.atan2(r[1, 0], r[0, 0]))
    lat, lon = from_enu(t, fit["lat0"], fit["lon0"])
    fit.update({"R_enu_map": r.tolist(), "t_enu_map": t.tolist(), "map_origin_lat": float(lat),
                "map_origin_lon": float(lon), "map_x_axis_yaw_from_east_deg": yaw_east,
                "map_x_axis_compass_bearing_deg": (90.0 - yaw_east) % 360.0, "osm_refine": report,
                "how": fit["how"].split(" | ")[0] + " | then refined: lidar facades snapped to OSM building "
                       "outlines (trimmed 2D ICP, rigid); gps_only keeps the GPS-only fit"})
    (args.outdir / "gps_fit.json").write_text(json.dumps(fit, indent=1))
    print(json.dumps(report, indent=1))


WINDOW_EMISSION = [(1.0, 0.72, 0.38), (1.0, 0.83, 0.55), (0.95, 0.9, 0.8)]  # warm incandescent, warm LED, office white


def parse_height(tags):
    for key in ("height", "building:height"):
        if key in tags:
            try:
                value = tags[key].lower().replace("m", "").strip()
                return float(value.split(";")[0]), "height"
            except ValueError:
                pass
    if "building:levels" in tags:
        try:
            return float(tags["building:levels"].split(";")[0]) * 3.2 + 1.0, "levels"
        except ValueError:
            pass
    kind = tags.get("building", "yes")
    defaults = {"house": 8.0, "residential": 10.0, "apartments": 14.0, "garage": 4.0, "shed": 3.0,
                "industrial": 9.0, "warehouse": 9.0, "commercial": 10.0, "retail": 6.0, "office": 16.0}
    return defaults.get(kind, 9.0), "default"


NAMED_COLORS = {"white": (0.8, 0.8, 0.78), "grey": (0.45, 0.45, 0.45), "gray": (0.45, 0.45, 0.45),
                "beige": (0.7, 0.62, 0.48), "brown": (0.4, 0.27, 0.18), "red": (0.55, 0.2, 0.15),
                "yellow": (0.75, 0.65, 0.3), "black": (0.08, 0.08, 0.08), "blue": (0.25, 0.32, 0.5)}
MATERIAL_COLORS = {"brick": (0.5, 0.28, 0.2), "concrete": (0.55, 0.54, 0.5), "glass": (0.2, 0.25, 0.3),
                   "metal": (0.5, 0.52, 0.55), "wood": (0.5, 0.38, 0.25), "plaster": (0.72, 0.68, 0.6),
                   "stone": (0.6, 0.57, 0.5), "steel": (0.5, 0.52, 0.55)}


def osm_tint(tags):
    """Wall color (0-1 sRGB-ish albedo) from building:colour / building:material, or None when untagged."""
    colour = tags.get("building:colour") or tags.get("colour")
    if colour:
        colour = colour.strip().lower()
        if colour.startswith("#") and len(colour) in (4, 7):
            hexes = colour[1:] if len(colour) == 7 else "".join(c * 2 for c in colour[1:])
            return tuple(int(hexes[i:i + 2], 16) / 255 for i in (0, 2, 4))
        if colour in NAMED_COLORS:
            return NAMED_COLORS[colour]
    material = (tags.get("building:material") or tags.get("material") or "").lower()
    return MATERIAL_COLORS.get(material)


def footprints_in_map(outdir):
    fit, rot, trans = load_fit(outdir)
    osm = json.loads((outdir / "osm_buildings.json").read_text())
    out = []
    for b in osm["buildings"]:
        ll = np.array(b["latlon"])
        xy = enu_to_map(to_enu(ll[:, 0], ll[:, 1], fit["lat0"], fit["lon0"]), rot, trans)
        if np.allclose(xy[0], xy[-1]):
            xy = xy[:-1]
        out.append((b, xy))
    return out


def polygon_area(xy):
    x, y = xy[:, 0], xy[:, 1]
    return 0.5 * (x @ np.roll(y, -1) - y @ np.roll(x, -1))


def cmd_usd(args):
    from scipy.spatial import cKDTree

    traj = np.load(args.sim_build / "traj.npz")
    path_tree = cKDTree(traj["T_map_cam"][::10, :2, 3])
    ground = np.load(args.sim_build / "ground.npz")
    height_grid, origin, cell = ground["height"], ground["origin_xy"], 0.25
    rows, cols = np.nonzero(np.isfinite(height_grid))
    ground_xy = np.stack([origin[0] + (cols + 0.5) * cell, origin[1] + (rows + 0.5) * cell], 1)
    ground_z = height_grid[rows, cols]
    ground_tree = cKDTree(ground_xy[::7])
    ground_z = ground_z[::7]

    facade_tree = cKDTree(facade_samples(args.sim_build))
    kept, sources, tints = [], {"height": 0, "levels": 0, "default": 0}, {}
    for b, xy in footprints_in_map(args.outdir):
        dist = path_tree.query(xy)[0]
        if dist.min() < args.inner or dist.min() > args.outer:
            continue
        closed = np.vstack([xy, xy[:1]])
        outline = np.concatenate([a + np.linspace(0, 1, 20)[:, None] * (c - a) for a, c in zip(closed[:-1], closed[1:])])
        if facade_tree.query(outline)[0].min() < args.modelled:
            continue  # the scene already models this building from the lidar
        height, source = parse_height(b["tags"])
        base = float(ground_z[ground_tree.query(xy)[1]].min()) - 2.0
        if polygon_area(xy) < 0:
            xy = xy[::-1]
        kept.append((b["id"], xy, base, base + 2.0 + height))
        tints[b["id"]] = osm_tint(b["tags"])
        sources[source] += 1

    rng = np.random.default_rng(7)
    tinted = 0
    # windows: a slot every 3 m along each wall and 3.2 m up, lit with --lit-share, as warm emissive quads
    window_quads = {k: [] for k in range(len(WINDOW_EMISSION))}
    for name, xy, z0, z1 in kept:
        closed = np.vstack([xy, xy[:1]])
        for a, c in zip(closed[:-1], closed[1:]):
            edge = c - a
            length = float(np.linalg.norm(edge))
            if length < 3.0:
                continue
            along, out = edge / length, np.array([edge[1], -edge[0]]) / length
            for t in np.arange(1.5, length - 1.0, 3.0):
                for zc in np.arange(z0 + 2.0 + 2.2, z1 - 1.0, 3.2):
                    if rng.random() < args.lit_share:
                        center = a + along * t + out * 0.15
                        window_quads[int(rng.integers(len(WINDOW_EMISSION)))].append((center, along, zc))

    lines = ['#usda 1.0', '(', '    defaultPrim = "far_buildings"', '    metersPerUnit = 1', '    upAxis = "Z"',
             f'    doc = "OSM building footprints {args.inner}-{args.outer} m from the walk, not modelled from the lidar, extruded '
             'with sparse lit windows (far_buildings.py). Data: OpenStreetMap contributors, ODbL."', ')', '',
             'def Xform "far_buildings"', '{']

    def material(mat_name, diffuse, emission=None):
        out = [f'    def Material "{mat_name}"', '    {',
               f'        token outputs:surface.connect = </far_buildings/{mat_name}/shader.outputs:surface>',
               '        def Shader "shader"', '        {', '            uniform token info:id = "UsdPreviewSurface"',
               f'            color3f inputs:diffuseColor = ({diffuse[0]:.3f}, {diffuse[1]:.3f}, {diffuse[2]:.3f})',
               '            float inputs:roughness = 0.9']
        if emission is not None:
            out.append(f'            color3f inputs:emissiveColor = ({emission[0]:.3f}, {emission[1]:.3f}, {emission[2]:.3f})')
        return out + ['            token outputs:surface', '        }', '    }']

    lines += material("far_grey", (args.grey, args.grey, args.grey * 1.04))
    for k, emission in enumerate(WINDOW_EMISSION):
        lines += material(f"window_{k}", (0.02, 0.02, 0.02), tuple(e * args.window_glow for e in emission))
    for name, xy, z0, z1 in kept:
        n = len(xy)
        points = [(x, y, z0) for x, y in xy] + [(x, y, z1) for x, y in xy]
        counts, indices = [], []
        for i in range(n):  # walls, outward (footprint counterclockwise)
            j = (i + 1) % n
            counts.append(4)
            indices += [i, j, n + j, n + i]
        counts.append(n)
        indices += [n + i for i in range(n)]  # roof (a polygon face; the reader triangulates it)
        pts = ", ".join(f"({x:.2f}, {y:.2f}, {z:.2f})" for x, y, z in points)
        tint = tints.get(name)
        if tint is not None:
            tinted += 1
            mat = f"tint_{name}"
            lines += material(mat, tuple(c * args.grey / 0.35 for c in tint))  # tagged color, darkened like the grey
        else:
            mat = "far_grey"
        lines += [f'    def Mesh "b_{name}"', '    {', '        uniform bool doubleSided = 1',
                  f'        int[] faceVertexCounts = [{", ".join(map(str, counts))}]',
                  f'        int[] faceVertexIndices = [{", ".join(map(str, indices))}]',
                  f'        point3f[] points = [{pts}]', '        uniform token subdivisionScheme = "none"',
                  f'        rel material:binding = </far_buildings/{mat}>', '    }']
    n_windows = 0
    for k, quads in window_quads.items():
        if not quads:
            continue
        pts = []
        for center, along, zc in quads:
            for du, dz in ((-0.7, -0.8), (0.7, -0.8), (0.7, 0.8), (-0.7, 0.8)):
                x, y = center + along * du
                pts.append(f"({x:.2f}, {y:.2f}, {zc + dz:.2f})")
        n_windows += len(quads)
        lines += [f'    def Mesh "windows_{k}"', '    {', '        uniform bool doubleSided = 1',
                  f'        int[] faceVertexCounts = [{", ".join(["4"] * len(quads))}]',
                  f'        int[] faceVertexIndices = [{", ".join(map(str, range(4 * len(quads))))}]',
                  f'        point3f[] points = [{", ".join(pts)}]', '        uniform token subdivisionScheme = "none"',
                  f'        rel material:binding = </far_buildings/window_{k}>', '    }']
    lines.append('}')
    (args.outdir / "far_buildings.usda").write_text("\n".join(lines) + "\n")
    print(f"{len(kept)} buildings {args.inner}-{args.outer} m out -> far_buildings.usda; height from {sources}; "
          f"{tinted} tinted from OSM colour/material tags; {n_windows} lit windows")


def cmd_sky(args):
    """The sky owner's layer with the far buildings: the dome's HDRI in gradient mode (its sky only, no baked
    skyline: the far buildings are the horizon) at the same ambient light the current dome gives, plus the far
    buildings referenced under the root."""
    sys.path.insert(0, str(Path(__file__).parent))
    import hashlib
    import cv2
    import skies

    current = args.current_sky.read_text()
    intensity = float(current.split("inputs:intensity = ")[1].split()[0])
    rotate = current.split("xformOp:rotateXYZ = ")[1].split("\n")[0].strip()
    old_hdr = args.current_sky.parent / current.split("inputs:texture:file = @")[1].split("@")[0]
    lum = lambda rgb: float(np.dot(rgb, [0.2126, 0.7152, 0.0722]))
    ambient_lum = intensity * lum(skies.mean_radiance(old_hdr))  # the scene's ambient light now: keep it
    source = skies.fetch(args.hdri)
    tint = np.array(args.ambient_color) / lum(args.ambient_color)
    cleaned = skies.sky_only(skies.read_hdr(source), tint * lum(skies.mean_radiance(source)), args.horizon)
    tmp = args.outdir / "sky_gradient.hdr"
    cv2.imwrite(str(tmp), np.ascontiguousarray(cleaned[..., ::-1]))
    digest = hashlib.sha1(tmp.read_bytes()).hexdigest()[:8]
    hdr = args.outdir / f"sky_gradient_{digest}.hdr"
    tmp.rename(hdr)
    new_intensity = ambient_lum / lum(skies.mean_radiance(hdr))
    (args.outdir / "sky_far.usda").write_text(f"""#usda 1.0
(
    defaultPrim = "{args.root}"
    metersPerUnit = 1
    upAxis = "Z"
)

over "{args.root}"
{{
    def DomeLight "sky" (
        doc = "{args.hdri} in gradient mode (sky only above {args.horizon} deg, no skyline): far_buildings.py sky"
    )
    {{
        float inputs:intensity = {new_intensity:.5g}
        asset inputs:texture:file = @{hdr.name}@
        token inputs:texture:format = "latlong"
        float3 xformOp:rotateXYZ = {rotate}
        uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]
    }}

    def Xform "far" (
        doc = "OSM buildings beyond the lidar, extruded, sparse lit windows (far_buildings.py usd)"
        references = @far_buildings.usda@
    )
    {{
    }}
}}
""")
    print(f"sky_far.usda: dome {hdr.name} intensity {new_intensity:.4g} (was {intensity} on {old_hdr.name}), far buildings")


def cmd_topdown(args):
    from PIL import Image

    pts = np.load(args.sim_build / "map_points.npz")["xyz"][::4]
    traj = np.load(args.sim_build / "traj.npz")["T_map_cam"][:, :2, 3]
    center, half, px = traj.mean(0), args.half, args.px
    size = int(2 * half / px)
    to_px = lambda xy: np.stack([(xy[:, 0] - center[0] + half) / px, (center[1] + half - xy[:, 1]) / px], 1)
    uv = to_px(pts[:, :2]).astype(int)
    ok = (uv >= 0).all(1) & (uv < size).all(1)
    density = np.zeros((size, size))
    np.add.at(density, (uv[ok, 1], uv[ok, 0]), 1)
    img = (255 - np.clip(np.log1p(density) * 60, 0, 200)).astype(np.uint8)
    Image.fromarray(np.stack([img] * 3, -1)).save(args.outdir / f"{args.name}.png")
    svg = []
    kept = {}
    if (args.outdir / "far_buildings.usda").exists():
        kept = {l.split('"')[1][2:] for l in (args.outdir / "far_buildings.usda").read_text().splitlines()
                if l.strip().startswith('def Mesh "b_')}
    for b, xy in footprints_in_map(args.outdir):
        p = to_px(xy)
        color = "#e0662a" if b["id"] in kept else "#2a7ae0"
        svg.append(f'<polygon points="{" ".join(f"{u:.1f},{v:.1f}" for u, v in p)}" fill="{color}" '
                   f'fill-opacity="0.25" stroke="{color}" stroke-width="1.5"/>')
    for name in ("detect/facades.json", "model/facades_extra.json"):
        if (args.sim_build / name).exists():
            for f in json.loads((args.sim_build / name).read_text())["facades"]:
                (u0, v0), (u1, v1) = to_px(np.array([f["p0"], f["p1"]]))
                svg.append(f'<line x1="{u0:.1f}" y1="{v0:.1f}" x2="{u1:.1f}" y2="{v1:.1f}" stroke="#c218c8" '
                           'stroke-width="3"/>')
    path = to_px(traj[::20])
    svg.append(f'<polyline points="{" ".join(f"{u:.1f},{v:.1f}" for u, v in path)}" fill="none" '
               'stroke="#d0021b" stroke-width="3"/>')
    track = np.load(args.outdir / "gps_track.npz")
    fit, rot, trans = load_fit(args.outdir)
    for u, v in to_px(enu_to_map(track["gps_en"], rot, trans)):
        svg.append(f'<circle cx="{u:.1f}" cy="{v:.1f}" r="2" fill="#11a84a"/>')
    (args.outdir / f"{args.name}_overlay.svg").write_text("\n".join(svg))
    print(f"{args.name}.png {size}x{size} px at {px} m/px; overlay {args.name}_overlay.svg")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("gps-fit")
    p.add_argument("recording", type=Path)
    p.add_argument("sim_build", type=Path)
    p.add_argument("outdir", type=Path)
    p = sub.add_parser("osm")
    p.add_argument("outdir", type=Path)
    p.add_argument("sim_build", type=Path)
    p.add_argument("--radius", type=float, default=650.0)
    p = sub.add_parser("align")
    p.add_argument("outdir", type=Path)
    p.add_argument("sim_build", type=Path)
    p = sub.add_parser("usd")
    p.add_argument("outdir", type=Path)
    p.add_argument("sim_build", type=Path)
    p.add_argument("--inner", type=float, default=12.0)
    p.add_argument("--modelled", type=float, default=3.0, help="skip a building this close to a lidar facade")
    p.add_argument("--outer", type=float, default=500.0)
    p.add_argument("--grey", type=float, default=0.06, help="diffuse grey (night: dark, the dome lights it)")
    p.add_argument("--lit-share", type=float, default=0.07, help="share of window slots lit")
    p.add_argument("--window-glow", type=float, default=2.5, help="lit window emission scale")
    p = sub.add_parser("sky")
    p.add_argument("outdir", type=Path)
    p.add_argument("current_sky", type=Path, help="the live sky layer (its dome intensity, yaw and HDRI)")
    p.add_argument("--hdri", default="blue_lagoon_night", help="gradient mode source (sky4, the look Jeff picked)")
    p.add_argument("--horizon", type=float, default=3.0)
    p.add_argument("--ambient-color", type=float, nargs=3, default=[0.95, 1.0, 1.08])
    p.add_argument("--root", default="dimpi5_loop")
    p = sub.add_parser("topdown")
    p.add_argument("outdir", type=Path)
    p.add_argument("sim_build", type=Path)
    p.add_argument("--half", type=float, default=550.0)
    p.add_argument("--px", type=float, default=0.5)
    p.add_argument("--name", default="topdown")
    args = parser.parse_args()
    {"gps-fit": cmd_gps_fit, "osm": cmd_osm, "align": cmd_align, "sky": cmd_sky, "usd": cmd_usd, "topdown": cmd_topdown}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
