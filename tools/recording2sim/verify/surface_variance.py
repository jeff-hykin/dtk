"""How uneven each ground or wall material looks in the sim against the real frames' same pixels: the spread of luma
inside the material (robust std, MAD x 1.48) at three scales, so a texture's blotches can be matched in amplitude and
size, not just its mean (material_match.py does the mean).

    python surface_variance.py SIM_LIVE RENDER_DIR [--keys look:slab look:asphalt ...] [--json OUT]

Scales, per viewframe, over the material's pixels (eroded 9 px): `fine` = luma minus its 4 px blur (grain, gum,
cracks), `mid` = the 4 px blur minus the 24 px blur (stains, slab-to-slab), `coarse` = the 24 px blur's spread (big
clouds, light falloff). The real frames are motion-blurred, so `fine` reads low there; compare `mid` and `coarse`.
"""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sky"))
from material_match import material_keys  # noqa: E402


def spread(x):
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) else float("nan")


def scales(luma, m):
    b4 = cv2.GaussianBlur(luma, (0, 0), 4)
    b24 = cv2.GaussianBlur(luma, (0, 0), 24)
    return {"fine": spread((luma - b4)[m]), "mid": spread((b4 - b24)[m]), "coarse": spread(b24[m]), "mean": float(np.median(luma[m]))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sim_live", type=Path)
    ap.add_argument("render", type=Path)
    ap.add_argument("--keys", nargs="*", default=["look:slab", "look:asphalt", "look:curb", "look:wall"])
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    frames, prims = [], set()
    for folder in sorted(a.render.glob("vf*")):
        if (folder / "sim_ids.png").exists():
            inst = json.loads((folder / "instances.json").read_text())
            frames.append((folder, inst))
            prims |= {v["prim"] for v in inst.values()}
    keys = material_keys(a.sim_live, prims)
    rows = {k: [] for k in a.keys}
    for folder, inst in frames:
        sim = cv2.imread(str(folder / "sim.png"))
        real = cv2.imread(str(folder / "real.jpg"))
        if real.shape != sim.shape:
            real = cv2.resize(real, (sim.shape[1], sim.shape[0]))
        luma = lambda img: cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        ids = cv2.imread(str(folder / "sim_ids.png"), cv2.IMREAD_UNCHANGED)
        for key in a.keys:
            m = np.zeros(ids.shape, bool)
            for number, entry in inst.items():
                if keys.get(entry["prim"]) == key:
                    m |= ids == int(number)
            m = cv2.erode(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            if m.sum() < 3000:
                continue
            rows[key].append({"vf": folder.name, "px": int(m.sum()), "real": scales(luma(real), m), "sim": scales(luma(sim), m)})
    print(f"{'material':14s} {'vf':26s} {'px':>7s}   real fine/mid/coarse/mean     sim fine/mid/coarse/mean")
    summary = {}
    for key, rs in rows.items():
        for r in rs:
            f = lambda d: "/".join(f"{d[s]:5.1f}" for s in ("fine", "mid", "coarse", "mean"))
            print(f"{key[:14]:14s} {r['vf'][:26]:26s} {r['px']:7d}   {f(r['real'])}   {f(r['sim'])}")
        if rs:
            med = lambda who, s: float(np.median([r[who][s] for r in rs]))
            summary[key] = {who: {s: round(med(who, s), 1) for s in ("fine", "mid", "coarse", "mean")} for who in ("real", "sim")}
            print(f"{key[:14]:14s} {'MEDIAN':26s} {'':7s}   {summary[key]['real']}   {summary[key]['sim']}")
    if a.json:
        a.json.write_text(json.dumps({"rows": rows, "summary": summary}, indent=1))


if __name__ == "__main__":
    main()
