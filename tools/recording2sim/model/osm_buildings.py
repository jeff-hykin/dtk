"""The near buildings of a live recording2sim scene from OpenStreetMap: every footprint beside the walk that the
far-buildings layer leaves out (it skips what is within --inner m of the walk or modelled from the lidar) becomes a
solid building, so no ground shows inside any footprint, from above or from the street.

    PY osm_buildings.py SIM_LIVE OUT.usda [--geo GEO] [--outer 120]   # then: scene_ws.py SIM_LIVE put buildings OUT.usda

Per footprint (OSM, placed through the GPS fit that already snapped the lidar facades onto the OSM outlines):
  - a flat roof (a 0.3 m slab, tar and gravel) and a parapet (0.25 m thick, 0.9 m over the roof) along the outline;
  - height: OSM `height`, else `building:levels` x 3.2 m + 1 m, else a default by type (far_buildings.parse_height),
    raised to the lidar's top of its walls (the 95th percentile of the map points within 1.5 m of the outline) + 0.3 m
    where the lidar saw higher, so the laid walls never stand over the roof;
  - walls along each outline edge, except where the scene already has the street face: an edge within 1.5 m of a
    lidar facade (the layout's walls stand there) or one the walk saw through (lidar ground within 1 m inside it: an
    open ground floor, a lot under the building) gets no wall, the roof alone covers it;
  - base: the lowest walked ground near it, 0.3 m down; box colliders per wall (MuJoCo), none for roofs.
Materials: one shared wall grey (the far layer's) and one roof tar, UsdPreviewSurface, no textures.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sky"))
from far_buildings import facade_samples, footprints_in_map, parse_height, polygon_area  # noqa: E402

ROOT = "dimpi5_loop"
WALL, ROOF = (0.35, 0.35, 0.364), (0.16, 0.16, 0.17)
PARAPET_W, PARAPET_H, ROOF_T = 0.25, 0.9, 0.3


def tri(poly):
    """Triangles (k x 3 x 2) of a shapely polygon, constrained to it."""
    import shapely

    return [np.array(t.exterior.coords)[:3] for t in shapely.constrained_delaunay_triangles(poly).geoms]


class Mesh:
    def __init__(self):
        self.pts, self.idx, self.cnt = [], [], []

    def face(self, pts):
        base = len(self.pts)
        self.pts += [tuple(p) for p in pts]
        self.idx += list(range(base, base + len(pts)))
        self.cnt.append(len(pts))

    def slab(self, poly, z0, z1):
        """A polygon extruded from z0 to z1: top, bottom, and its rings' sides."""
        for t in tri(poly):
            self.face([(x, y, z1) for x, y in t])
            self.face([(x, y, z0) for x, y in t[::-1]])
        for ring in [poly.exterior, *poly.interiors]:
            c = np.array(ring.coords)
            for a, b in zip(c[:-1], c[1:]):
                self.face([(a[0], a[1], z0), (b[0], b[1], z0), (b[0], b[1], z1), (a[0], a[1], z1)])

    def text(self, name, material, extra=""):
        return (f'        def Mesh "{name}" (\n            prepend apiSchemas = ["MaterialBindingAPI"]\n        )\n        {{\n'
                '            uniform bool doubleSided = 1\n'
                f'            int[] faceVertexCounts = [{", ".join(map(str, self.cnt))}]\n'
                f'            int[] faceVertexIndices = [{", ".join(map(str, self.idx))}]\n'
                f'            point3f[] points = [{", ".join(f"({x:.3f}, {y:.3f}, {z:.3f})" for x, y, z in self.pts)}]\n'
                '            uniform token subdivisionScheme = "none"\n'
                f'            rel material:binding = </{ROOT}/buildings/Looks/{material}>\n{extra}        }}\n')


def material(name, rgb):
    return (f'            def Material "{name}"\n            {{\n'
            f'                token outputs:surface.connect = </{ROOT}/buildings/Looks/{name}/surface.outputs:surface>\n'
            '                def Shader "surface"\n                {\n                    uniform token info:id = "UsdPreviewSurface"\n'
            f'                    color3f inputs:diffuseColor = ({rgb[0]}, {rgb[1]}, {rgb[2]})\n'
            '                    float inputs:roughness = 0.92\n                    token outputs:surface\n                }\n            }\n')


def main():
    from scipy.spatial import cKDTree
    from shapely.geometry import Polygon

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sim_live", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--geo", type=Path)
    ap.add_argument("--outer", type=float, default=120.0, help="footprints within this of the walk")
    ap.add_argument("--facade-m", type=float, default=1.5, help="an edge this close to a lidar facade is the layout's")
    a = ap.parse_args()
    sim = a.sim_live.resolve()
    live = sim / "live"
    geo = (a.geo or sim.parent / "geo").resolve()
    far_path = live / "layers" / "far_buildings.usda"
    far = {l.split('"')[1][2:] for l in far_path.read_text().splitlines() if l.strip().startswith('def Mesh "b_')} if far_path.exists() else set()

    walk = cKDTree(np.load(sim / "traj.npz")["T_map_cam"][::10, :2, 3])
    g = np.load(sim / "ground.npz")
    H, cell, origin = g["height"], float(g["cell"]), g["origin_xy"].astype(float)
    ii, jj = np.nonzero(np.isfinite(H))  # height[i, j] at origin + (i + 0.5, j + 0.5) * cell: i along x
    gxy = origin + (np.c_[ii, jj] + 0.5) * cell
    gz = H[ii, jj]
    gtree = cKDTree(gxy)
    facades = cKDTree(facade_samples(sim))
    pts = np.load(sim / "map_points.npz")["xyz"][::3]
    ptree = cKDTree(pts[:, :2])

    walls, roofs, parapets, colliders, report = Mesh(), Mesh(), Mesh(), [], []
    for b, xy in footprints_in_map(geo):
        if b["id"] in far or walk.query(xy)[0].min() > a.outer or len(xy) < 3:
            continue
        if polygon_area(xy) < 0:
            xy = xy[::-1]
        poly = Polygon(xy).buffer(0)
        if poly.is_empty or poly.area < 8 or poly.geom_type != "Polygon":
            continue
        # base: the lowest walked ground within 15 m of it
        near = gtree.query_ball_point(xy, 15.0)
        near = sorted({k for n in near for k in n})
        base = (float(np.min(gz[near])) if near else float(gz[gtree.query(xy.mean(0))[1]])) - 0.3
        height, source = parse_height(b["tags"])
        closed = np.vstack([xy, xy[:1]])
        outline = np.concatenate([p + np.linspace(0, 1, max(int(np.linalg.norm(q - p) / 0.5), 2))[:, None] * (q - p)
                                  for p, q in zip(closed[:-1], closed[1:])])
        idx = sorted({k for n in ptree.query_ball_point(outline, 1.5) for k in n})
        lidar_top = float(np.percentile(pts[idx, 2], 95)) - base if len(idx) > 50 else 0.0
        if lidar_top + 0.3 > height:
            height, source = lidar_top + 0.3, f"lidar walls (OSM {source} {height:.1f} m)"
        top = base + height
        roofs.slab(poly, top - ROOF_T, top)
        ring = poly.difference(poly.buffer(-PARAPET_W))
        for part in getattr(ring, "geoms", [ring]):
            if part.geom_type == "Polygon" and part.area > 0.01:
                parapets.slab(part, top, top + PARAPET_H)
        drawn, skipped_facade, skipped_open = 0, 0, 0
        for p, q in zip(closed[:-1], closed[1:]):
            L = float(np.linalg.norm(q - p))
            if L < 0.3:
                continue
            s = p + np.linspace(0.05, 0.95, max(int(L / 0.5), 2))[:, None] * (q - p)
            inward = np.array([-(q - p)[1], (q - p)[0]]) / L  # counterclockwise: the inside is on the left
            if np.median(facades.query(s)[0]) < a.facade_m:
                skipped_facade += 1
                continue
            if np.mean(gtree.query(s + inward * 1.0)[0] < 0.3) > 0.3:
                skipped_open += 1
                continue
            walls.face([(p[0], p[1], base), (q[0], q[1], base), (q[0], q[1], top), (p[0], p[1], top)])
            c = (p + q) / 2 + inward * 0.15
            yaw = float(np.arctan2((q - p)[1], (q - p)[0]))
            colliders.append((c, (base + top) / 2, yaw, (L, 0.3, top - base)))
            drawn += 1
        report.append({"id": b["id"], "area_m2": round(poly.area), "base": round(base, 2), "height_m": round(height, 1), "from": source,
                       "walls": drawn, "edges_left_to_lidar_facades": skipped_facade, "edges_open_to_the_walk": skipped_open})

    coll = []
    for k, (c, zc, yaw, size) in enumerate(colliders):
        coll.append(f'''        def Cube "c{k:05d}" (
            apiSchemas = ["PhysicsCollisionAPI", "MjcCollisionAPI"]
        )
        {{
            double size = 1
            float[] primvars:displayOpacity = [0]
            double3 xformOp:translate = ({c[0]:.3f}, {c[1]:.3f}, {zc:.3f})
            float3 xformOp:rotateXYZ = (0, 0, {np.degrees(yaw):.3f})
            float3 xformOp:scale = ({size[0]:.3f}, {size[1]:.3f}, {size[2]:.3f})
            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ", "xformOp:scale"]
        }}
''')
    no_coll = "            int mjc:contype = 0\n            int mjc:conaffinity = 0\n"
    text = f'''#usda 1.0
(
    defaultPrim = "{ROOT}"
    doc = "OSM buildings beside the walk (osm_buildings.py): {len(report)} footprints, flat roofs with parapets, walls where the lidar has no facade. Data: OpenStreetMap contributors, ODbL."
    metersPerUnit = 1
    upAxis = "Z"
)

over "{ROOT}"
{{
    def Xform "buildings"
    {{
        def Scope "Looks"
        {{
{material("wall_grey", WALL)}{material("roof_tar", ROOF)}        }}
{walls.text("walls", "wall_grey", no_coll) if walls.cnt else ""}{roofs.text("roofs", "roof_tar", no_coll)}{parapets.text("parapets", "wall_grey", no_coll)}        def Scope "collision"
        {{
{"".join(coll)}        }}
    }}
}}
'''
    a.out.write_text(text)
    a.out.with_suffix(".json").write_text(json.dumps({"buildings": report}, indent=1))
    for r in report:
        print(f"{r['id']:12s} {r['area_m2']:6d} m2  h {r['height_m']:5.1f} m ({r['from']})  walls {r['walls']}, "
              f"left to the facades {r['edges_left_to_lidar_facades']}, open {r['edges_open_to_the_walk']}")
    print(f"{len(report)} buildings, {len(colliders)} wall colliders -> {a.out} ({a.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
