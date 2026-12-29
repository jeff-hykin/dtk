"""Road drawn on sidewalk: the layout's top ground surface, top-down, against what the lidar says the ground is
(ground_surface.expected_ground: a measured curb's side near it, else the camera rays' clear votes; where they
disagree the curb wins). Every patch of road (road slabs, road fill, road paint) over 0.5 m2 where the lidar says
sidewalk is listed with where it is and which viewframes see it. Exit code 1 when any is found: scene_ws.py's
`gen layout` refuses to publish then, and `validate` runs it.

    PY surface_label_check.py SIM_BUILD [--layout DIR] [--min-area 0.5] [--out PREFIX]

SIM_BUILD: a sim_build or sim_live (model/ground/labels.npz and curbs.json, verify/viewframes.json, camera.json).
--layout: the layout dir to check (layout.usda + pieces.json; default: the one live/layers/layout.usda names, else
model/layout). --street: a street layer to check (default the live one when it has a high level and no --layout
is given: then its road meshes are the road). Writes PREFIX.json and PREFIX.png (sidewalk the lidar sees light, road dark, road-on-sidewalk red).
"""
import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
from ground_surface import GroundSurface, expected_ground  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("sim_build", type=Path)
parser.add_argument("--layout", type=Path)
parser.add_argument("--min-area", type=float, default=0.5, help="m2 of road on sidewalk that counts as a patch")
parser.add_argument("--out", type=Path)
parser.add_argument("--street", type=Path, help="a street layer (street_builder.py) to check in place of the live one")
args = parser.parse_args()
sb = args.sim_build.resolve()

lay = args.layout
if lay is None:
    named = sb / "live" / "layers" / "layout.usda"
    m = re.search(r"(layout\.v\d+)/layout\.usda", named.read_text()) if named.exists() else None
    lay = sb / "live" / m.group(1) if m else sb / "model" / "layout"
exp, origin, cell = expected_ground(sb / "model")
G = GroundSurface.from_layers([lay / "layout.usda"])
kinds = {p.get("name", f"k{i:05d}"): p["kind"] for i, p in enumerate(json.loads((lay / "pieces.json").read_text())["pieces"])}
ROAD = {"road_slab", "road_slab_concrete", "paint"}
# the visible ground is the street layer's when one with a high level is given or live (and no --layout asks for a
# staged layout): its road is its asphalt, gutter pan and lot asphalt meshes
street = args.street or (sb / "live" / "layers" / "street.usda" if args.layout is None else None)
if street is not None and street.exists():
    from pxr import Usd

    _st = Usd.Stage.Open(str(street))
    _g = GroundSurface.from_prims([_st.GetDefaultPrim()], skip=("/walls/", "/collision/"))
    if len(_g):
        G, lay = _g, street
    else:
        street = None
else:
    street = None


def is_road(path):
    """Road surface: road slabs, road paint, the road's asphalt fill (a manhole cover and concrete aprons are neither);
    on the street layer its asphalt, gutter pan and lot asphalt."""
    parts = path.split("/")
    if street is not None:
        return parts[-1] in ("asphalt", "gutter") or parts[-1].endswith("_lot_asphalt")
    for part in parts:
        if part in kinds:
            return kinds[part] in ROAD
    return parts[-1] == "asphalt" and "/fill" in path


# the drawn top surface at each cell the lidar calls sidewalk (sub-sampled 2 x 2 in a 0.25 m cell)
si, sj = np.nonzero(exp == 2)
bad = np.zeros(exp.shape, np.float32)
for i, j in zip(si, sj):
    hits = 0
    for di in (0.25, 0.75):
        for dj in (0.25, 0.75):
            x, y = origin[0] + (i + di) * cell, origin[1] + (j + dj) * cell
            z, src = G.hits(x, y, with_src=True)
            if len(z) and is_road(str(src[int(np.argmax(z))])):
                hits += 1
    bad[i, j] = hits / 4
lab, n = ndimage.label(bad > 0, np.ones((3, 3)))
cam = json.loads((sb / "camera.json").read_text())
K = np.array(cam["K"], float).reshape(3, 3)
vf_path = sb / "verify" / "viewframes.json"
vfs = json.loads(vf_path.read_text())["viewframes"] if vf_path.exists() else []


def seen_by(xy, z):
    names = []
    for v in vfs:
        p = np.linalg.inv(np.array(v["T_map_cam"], float)) @ np.array([xy[0], xy[1], z, 1.0])
        if 0.5 < p[2] < 25:
            u, w = (K @ p[:3])[:2] / p[2]
            if 0 <= u < cam["width"] and 0 <= w < cam["height"]:
                names.append(v["name"])
    return names


patches = []
for k, sl in enumerate(ndimage.find_objects(lab), start=1):
    inside = lab[sl] == k
    area = float(bad[sl][inside].sum() * cell * cell)
    if area < args.min_area:
        continue
    ii, jj = np.nonzero(inside)
    xy = origin + (np.c_[ii + sl[0].start, jj + sl[1].start] + 0.5).mean(0) * cell
    z = G.top(xy[None])[0]
    patches.append({"at": xy.round(2).tolist(), "area_m2": round(area, 2), "viewframes": seen_by(xy, 0.0 if np.isnan(z) else z)})
patches.sort(key=lambda p: -p["area_m2"])
sw_area = float(len(si) * cell * cell)
print(f"lidar sidewalk {sw_area:.0f} m2; road drawn on it: {bad.sum() * cell * cell:.1f} m2, {len(patches)} patches over {args.min_area} m2 ({lay.name})")
for p in patches[:30]:
    print(f"  {p['area_m2']:6.2f} m2 at {p['at']}  seen in {', '.join(p['viewframes'][:6]) or 'no viewframe'}")
out = args.out or sb / "verify" / "surface_label_check"
out.parent.mkdir(parents=True, exist_ok=True)
out.with_suffix(".json").write_text(json.dumps({"layout": str(lay), "sidewalk_m2": round(sw_area, 1), "road_on_sidewalk_m2": round(float(bad.sum() * cell * cell), 2),
                                                "min_area_m2": args.min_area, "patches": patches}, indent=1))
img = np.full(exp.shape + (3,), 245, np.uint8)
img[exp == 1], img[exp == 2] = (90, 90, 90), (230, 200, 150)
img[bad > 0] = (0, 0, 255)
img = np.flipud(np.transpose(img, (1, 0, 2))).copy()
for p in patches:
    c = ((np.array(p["at"]) - origin) / cell).astype(int)
    cv2.circle(img, (int(c[0]), int(img.shape[0] - 1 - c[1])), 12, (0, 0, 255), 2)
cv2.imwrite(str(out.with_suffix(".png")), img)
sys.exit(1 if patches else 0)
