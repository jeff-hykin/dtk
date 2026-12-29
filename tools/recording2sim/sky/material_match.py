"""Per material, the rendered color against the real frames' same pixels, over every viewframe of a render
(render_viewframes.py's sim.png, sim_ids.png + instances.json, real.jpg): which materials render too dark, too light
or off in hue, and the tint that would match them.

    python material_match.py SIM_LIVE RENDER_DIR [--json OUT.json] [--gain 1.72]

A material is a laid piece's look (its bound material's name: asphalt, sidewalk, curb, brick...), or an object's
build (car, planter, pole...). Pixels within 4 px of a material's edge are dropped (real and sim are a few pixels
apart). The tint factor is per channel in linear light: (real / sim) ** (1 / gain), gain being how much a change of
light moves the shown linear code through the tone curve and grade (1.72 for AgX contrast 1.7, measured).
"""

import argparse
import re
import json
from pathlib import Path

import cv2
import numpy as np


def linear(code: np.ndarray) -> np.ndarray:
    c = code / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def material_keys(sim_live: Path, prims: set[str]) -> dict[str, str]:
    """prim path -> material key: an object's build, a laid piece's bound material name."""
    from pxr import Usd, UsdShade

    builds = {e["id"]: e["build"] for e in json.loads((sim_live / "live" / "objects" / "index.json").read_text())}
    keys, pieces = {}, []
    for prim in prims:
        name = prim.rsplit("/", 1)[-1]
        if name in builds:
            keys[prim] = f"object:{builds[name]}"
        else:
            pieces.append(prim)
    if pieces:
        stage = Usd.Stage.Open(str(sim_live / "live" / "scene.usda"), Usd.Stage.LoadAll)
        for prim in pieces:
            p = stage.GetPrimAtPath(prim)
            key = None
            for d in Usd.PrimRange(p) if p else []:
                if d.GetTypeName() == "Mesh":
                    mat, _ = UsdShade.MaterialBindingAPI(d).ComputeBoundMaterial()
                    key = f"look:{mat.GetPrim().GetName()}" if mat else None
                    break
            keys[prim] = key or f"prim:{prim.split('/')[2] if prim.count('/') > 1 else prim}"
    # laid wall bays share one material, their finish (brick, stucco, rollup...) is the layout's: one key per finish,
    # so a finish's factor is not measured on every other finish's pixels
    lay = sim_live / "live" / "layers" / "layout.usda"
    m = re.search(r"(layout\.v\d+)/layout\.usda", lay.read_text()) if lay.exists() else None
    pj = sim_live / "live" / m.group(1) / "pieces.json" if m else None
    if pj and pj.exists():
        laid = json.loads(pj.read_text())["pieces"]
        by_name = {p.get("name", f"k{i:05d}"): p for i, p in enumerate(laid)}
        for prim in keys:
            w = re.search(r"/laid/walls/(k[0-9a-f_]+)", prim)
            if w and w.group(1) in by_name and by_name[w.group(1)].get("finish"):
                piece = by_name[w.group(1)]
                # only a solid bay is all wall: a garage, door or window bay's pixels (one id per bay) take in its
                # panel, glass and dark opening too, and read a rollup wall as near black
                solid = piece["kind"] in ("wall_solid", "wall_corner")
                keys[prim] = f"wall:{piece['finish']}" if solid else f"bay:{piece['kind']}:{piece['finish']}"
    return keys


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sim_live", type=Path)
    parser.add_argument("render", type=Path)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--gain", type=float, default=1.72)
    parser.add_argument("--min-pixels", type=int, default=3000)
    args = parser.parse_args()

    frames = []
    prims = set()
    for folder in sorted(args.render.glob("vf*")):
        if not (folder / "sim_ids.png").exists():
            continue
        inst = json.loads((folder / "instances.json").read_text())
        frames.append((folder, inst))
        prims |= {v["prim"] for v in inst.values()}
    keys = material_keys(args.sim_live, prims)
    pooled: dict[str, list] = {}
    for folder, inst in frames:
        sim = cv2.imread(str(folder / "sim.png"))[..., ::-1].astype(float)
        real = cv2.imread(str(folder / "real.jpg"))[..., ::-1].astype(float)
        if real.shape != sim.shape:
            real = cv2.resize(real, (sim.shape[1], sim.shape[0]))
        ids = cv2.imread(str(folder / "sim_ids.png"), cv2.IMREAD_UNCHANGED)
        by_key: dict[str, np.ndarray] = {}
        for number, entry in inst.items():
            key = keys.get(entry["prim"])
            if key:
                m = ids == int(number)
                by_key[key] = by_key.get(key, np.zeros_like(m)) | m
        for key, m in by_key.items():
            m = cv2.erode(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            if m.sum() < 200:
                continue
            pick = np.flatnonzero(m.ravel())[:: max(1, int(m.sum()) // 4000)]
            pooled.setdefault(key, []).append((real.reshape(-1, 3)[pick], sim.reshape(-1, 3)[pick], folder.name))
    rows = []
    for key, chunks in pooled.items():
        r = np.concatenate([c[0] for c in chunks])
        s = np.concatenate([c[1] for c in chunks])
        if len(r) < args.min_pixels:
            continue
        rm, sm = np.median(r, 0), np.median(s, 0)
        factor = np.clip((linear(rm) + 1e-4) / (linear(sm) + 1e-4), 0.05, 20) ** (1 / args.gain)
        rows.append({"key": key, "pixels": int(len(r)), "viewframes": len(chunks), "real": rm.round(1).tolist(),
                     "sim": sm.round(1).tolist(), "luma_real": float(rm @ [0.2126, 0.7152, 0.0722]),
                     "luma_sim": float(sm @ [0.2126, 0.7152, 0.0722]), "tint_factor": np.clip(factor, 0.3, 3).round(3).tolist()})
    rows.sort(key=lambda r: -r["pixels"])
    print(f"{'material':34s} {'px':>7s} {'vf':>3s}  real rgb        sim rgb         luma r/s   tint factor")
    for r in rows:
        print(f"{r['key'][:34]:34s} {r['pixels']:7d} {r['viewframes']:3d}  {str([int(v) for v in r['real']]):15s} "
              f"{str([int(v) for v in r['sim']]):15s} {r['luma_real']:4.0f}/{r['luma_sim']:<4.0f}  {r['tint_factor']}")
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1))
