"""What a scene's traffic agents look like: the scene library's cars (not trucks or vans) and its walking people at
their own real size, as the look classes the engine's agent bodies inherit (traffic_layer.py writes them into the
traffic layer). People are the most detailed walkers the library has (meta.json `level`: walkers_hd.py's are high,
walkers.py's low-poly ones low), so a library holding both walks only the detailed ones.

Run alone, it gives the live scene's published traffic layer the library's looks now, leaving everything else in it
(lanes, walkways, spots, the spawn points) as published, and writes the owner layer and its data layer for a put:

    python traffic_looks.py <sim_live> <out_dir>
    scene_ws.py <sim_live> --agent <you> put traffic <out_dir>/layer.usda --asset <out_dir>/traffic_<sha>.usda
"""

import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

from dimos.packages.sim2.traffic.map import Flow, Look, TrafficMap

CAR_KINDS = ("car_sedan", "car_hatch", "car_suv", "car_pickup", "car_smart")
LEVELS = ("low", "medium", "high")


def _meta(kind_dir: Path) -> dict:
    for name in ("meta.json", "info.json"):
        if (kind_dir / name).exists():
            return json.loads((kind_dir / name).read_text())
    return {}


def library_looks(library: Path) -> list[Look]:
    """The looks, referenced from the traffic layer's folder (live/layers/) as the scene's objects name the library."""
    looks, walkers = [], []
    for kind_dir in sorted(library.glob("*")) if library.exists() else []:
        if not (kind_dir / "model.usda").exists():
            continue
        meta = _meta(kind_dir)
        if kind_dir.name.startswith(CAR_KINDS) and (meta.get("size_m") or meta.get("size")):
            looks.append(Look(f"car_{sum(lk.kind == 'vehicle' for lk in looks)}", "vehicle", f"../library/{kind_dir.name}/model.usda", 1.0))
        elif kind_dir.name.startswith(("walker_", "person_")) and "dimos:walk:" in (kind_dir / "model.usda").read_text():
            # people only from models that carry a walk cycle (dimos:walk:*): one without glides
            walkers.append((LEVELS.index(meta["level"]) if meta.get("level") in LEVELS else 0, kind_dir))
    best = max((level for level, _ in walkers), default=0)
    people = [kind_dir for level, kind_dir in walkers if level == best]
    return looks + [Look(f"person_{k}", "pedestrian", f"../library/{d.name}/model.usda", 1.0) for k, d in enumerate(people)]


def relook(sim_live: Path, out: Path) -> Path:
    """The published traffic data layer with its looks scope replaced by the library's looks, and an owner layer naming it."""
    from pxr import Sdf

    layers = sim_live / "live" / "layers"
    owner = Sdf.Layer.FindOrOpen(str(layers / "traffic.usda"))
    root = owner.defaultPrim
    scope = owner.GetPrimAtPath(f"/{root}/traffic")
    data_name = scope.referenceList.prependedItems[0].assetPath
    data = Sdf.Layer.CreateAnonymous(".usda")
    data.TransferContent(Sdf.Layer.FindOrOpen(str(layers / data_name)))
    looks = library_looks(sim_live / "live" / "library")
    # the looks as TrafficMap writes them, copied over the published ones
    with tempfile.TemporaryDirectory() as tmp:
        TrafficMap([], [], [], [], [], np.zeros((0, 3)), np.zeros((0, 3)), Flow(), looks=looks).write_usd(Path(tmp) / "looks.usda", data.defaultPrim)
        fresh = Sdf.Layer.FindOrOpen(str(Path(tmp) / "looks.usda"))
        path = Sdf.Path(f"/{data.defaultPrim}/looks")
        parent = data.GetPrimAtPath(path.GetParentPath())
        if data.GetPrimAtPath(path):
            del parent.nameChildren["looks"]
        Sdf.CopySpec(fresh, path, data, path)
    text = data.ExportToString()
    digest = hashlib.sha256(text.encode()).hexdigest()
    new_name = f"traffic_{digest[:12]}.usda"
    out.mkdir(parents=True, exist_ok=True)
    (out / new_name).write_text(text)
    new_owner = Sdf.Layer.CreateAnonymous(".usda")
    new_owner.TransferContent(owner)
    spec = new_owner.GetPrimAtPath(f"/{root}/traffic")
    spec.referenceList.prependedItems.clear()
    spec.referenceList.prependedItems.append(Sdf.Reference(new_name))
    spec.assetInfo = {"version": f"sha256:{digest}"}
    (out / "layer.usda").write_text(new_owner.ExportToString())
    print(f"{sum(lk.kind == 'pedestrian' for lk in looks)} people, {sum(lk.kind == 'vehicle' for lk in looks)} cars: "
          f"{out / 'layer.usda'} referencing {new_name} (was {data_name})")
    return out / "layer.usda"


if __name__ == "__main__":
    relook(Path(sys.argv[1]), Path(sys.argv[2]))
