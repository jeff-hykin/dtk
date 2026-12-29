"""Do every car's four wheels stand on ground a car drives on? For each car in the live objects
(live/objects/index.json, build "car"): its tyres' contact points (the car's model split into the four quadrants of
its own frame about its footprint's centre; in each, the points within a tyre's flattening of that quadrant's lowest,
so a tilted car still finds all four), and the top ground face under each. A wheel on a sidewalk, a curb, a curb ramp
or nothing fails the car (vf13: a Tesla's wheels on the sidewalk); roads, lots, aprons and garage floors are driven
on. The street layer's walk and curb meshes when it is given (--street), else the layout's sidewalk slabs and curbs.

    PY wheels_on_road_check.py SIM_LIVE [--street STREET.usda] [--out PREFIX]

Writes PREFIX.json (every car: its wheels, the ground under each) and prints the failures. Exit code 1 when any
car has a wheel off the road.
"""
import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np
from pxr import Usd, UsdGeom

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
from ground_surface import GroundSurface  # noqa: E402

CURB_REACH = 0.25  # m: a wheel's contact on a curb's top (a curb stands 0.1-0.2 m) is found, a car's own body above is not
TYRE_FLAT = 0.08  # m: a loaded tyre's contact patch and the model's own ground offset lie within this of its lowest point

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("sim_live", type=Path)
ap.add_argument("--street", type=Path, help="a street layer (street_builder.py): its high level's road meshes are the road")
ap.add_argument("--out", type=Path)
a = ap.parse_args()
sim = a.sim_live.resolve()
live = sim / "live"


def ref(layer):
    text = (live / "layers" / f"{layer}.usda").read_text() if (live / "layers" / f"{layer}.usda").exists() else ""
    m = re.search(r"@\.\./([^@]+)@", text)
    return live / m.group(1) if m else None


if a.street:
    st = Usd.Stage.Open(str(a.street))
    G = GroundSurface.from_prims([st.GetDefaultPrim()], skip=("/walls/", "/collision/"))
    WALK = {"slab", "curb", "ramp", "warning"}  # street_builder's walk and curb meshes; lots are <group>_lot_<look>

    def is_road(path):
        name = path.rsplit("/", 1)[-1]
        return name not in WALK and not name.endswith(("_joint", "_well"))

    def label(path):
        return path.rsplit("/", 1)[-1]
else:
    lay = ref("layout")
    dock = ref("dock")
    G = GroundSurface.from_layers([lay] + ([dock] if dock and dock.exists() else []))
    kinds = {}
    for i, p in enumerate(json.loads((lay.parent / "pieces.json").read_text())["pieces"]):
        kinds[p.get("name", f"k{i:05d}")] = kinds[f"p{i:05d}"] = p["kind"]

    def is_road(path):
        parts = path.split("/")
        k = next((kinds[q] for q in parts if q in kinds), None)
        if k is not None:
            return not (k == "sidewalk_slab" or k.startswith("curb"))
        return not ("/fill" in path and parts[-1] == "curb")

    def label(path):
        parts = path.split("/")
        return next((kinds[q] for q in parts if q in kinds), None) or ("fill_" + parts[-1] if "/fill" in path else parts[-1])

cars = [o for o in json.loads((live / "objects" / "index.json").read_text()) if o["build"] == "car"]
rows, bad = [], []
for o in cars:
    path = live / "objects" / f"{o['id']}.usda"
    if not path.exists():
        continue
    stage = Usd.Stage.Open(str(path))
    root = stage.GetDefaultPrim()
    cache = UsdGeom.XformCache()
    P = []
    for prim in Usd.PrimRange(root.GetChild("visuals"), Usd.TraverseInstanceProxies()):
        if prim.IsA(UsdGeom.Mesh):
            pts = UsdGeom.Mesh(prim).GetPointsAttr().Get()
            if pts:
                M = np.array(cache.GetLocalToWorldTransform(prim)).T
                q = np.c_[np.array(pts, float), np.ones(len(pts))] @ M.T
                P.append(q[:, :3])
    if not P:
        continue
    P = np.vstack(P)
    yaw = float(o["pose"][3])
    u, v = np.array([np.cos(yaw), np.sin(yaw)]), np.array([-np.sin(yaw), np.cos(yaw)])
    du, dv = P[:, :2] @ u, P[:, :2] @ v
    du, dv = du - (du.min() + du.max()) / 2, dv - (dv.min() + dv.max()) / 2
    wheels = []
    for su in (1, -1):
        for sv in (1, -1):
            k = (np.sign(du) == su) & (np.sign(dv) == sv)
            if k.any():
                q = P[k]
                low = q[q[:, 2] < q[:, 2].min() + TYRE_FLAT]
                wheels.append({"at": low[:, :2].mean(0), "z": float(low[:, 2].min())})
    info = []
    off = 0
    for w in wheels:
        z, src = G.hits(*w["at"], with_src=True)
        ok_z = z < w["z"] + CURB_REACH
        if not ok_z.any():
            on, road = "nothing", False
        else:
            i = int(np.flatnonzero(ok_z)[np.argmax(z[ok_z])])
            on = str(src[i])
            road = bool(is_road(on))
        off += not road
        info.append({"at": np.round(w["at"], 2).tolist(), "on": label(on) if "/" in on else on, "road": road})
    row = {"id": o["id"], "wheels_found": len(wheels), "off_road": off, "wheels": info, "note": o.get("decision", {}).get("note", "")}
    rows.append(row)
    if off or len(wheels) < 4:
        bad.append(row)
print(f"cars: {len(rows)}; all four wheels on drivable ground: {len(rows) - len(bad)}; a wheel on a sidewalk, curb or nothing (or not found): {len(bad)}")
for r in bad:
    print(f"  {r['id']}: {r['off_road']} of {r['wheels_found']} off  " + ", ".join(f"{w['at']} on {w['on']}" for w in r["wheels"] if not w["road"]) + f"  ({r['note'][:60]})")
out = a.out or sim / "verify" / "wheels_on_road_check"
out.parent.mkdir(parents=True, exist_ok=True)
out.with_suffix(".json").write_text(json.dumps({"street": str(a.street) if a.street else None, "cars": rows}, indent=1))
sys.exit(1 if bad else 0)
