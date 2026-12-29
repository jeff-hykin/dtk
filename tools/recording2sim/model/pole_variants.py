"""The plain pole's diameter variants in the asset cache: pole_2 ... pole_N, the same shaft (asset `pole`, a round
tapered metal pole 4.8 m tall) at slenderness (height / base diameter) from 12 to 90 in steps of 1.15, so a pole of
any measured diameter and height has a variant within library.py's 15% scale cap (it scales a variant uniformly by
the pole's height and picks the variant whose shaft is then as wide as the points say). Then library_usd.py on each.

    python pole_variants.py            (rewrites pole_2 ... ; leaves `pole` itself as it is)
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import trimesh

ASSETS = Path.home() / ".cache" / "recording2sim" / "assets"
STEP, LO, HI = 1.15, 12.0, 90.0

src = ASSETS / "pole"
meta = json.loads((src / "meta.json").read_text())
scene = trimesh.load(src / "model.glb")
lo, hi = scene.bounds
height, base = float(hi[1] - lo[1]), float(max(hi[0] - lo[0], hi[2] - lo[2]))
made = []
k = 2
slender = LO
while slender <= HI * 1.001:
    factor = height / slender / base
    out = ASSETS / f"pole_{k}"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir()
    variant = scene.copy()
    # glTF is +Y up: the shaft's horizontal axes are x and z
    variant.apply_transform(np.diag([factor, 1.0, factor, 1.0]))
    variant.export(out / "model.glb")
    (out / "meta.json").write_text(json.dumps({**meta, "name": f"{meta['name']}, {height / slender * 100:.0f} cm base",
                                               "derived_from": "pole", "slenderness": round(slender, 1),
                                               "note": f"the plain pole's shaft at {height / slender * 100:.1f} cm base diameter (pole_variants.py): "
                                                       "a thinner or thicker round pole of the same make, picked by library.py from the measured shaft"}, indent=1))
    made.append(out)
    slender *= STEP
    k += 1
subprocess.run([sys.executable, str(Path(__file__).with_name("library_usd.py")), *map(str, made)], check=True)
print(f"{len(made)} pole variants: slenderness {LO:g}-{HI:g}, step {STEP}")
