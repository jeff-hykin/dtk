"""The scene viewer page: the sim scene in 3D (the scene.usda the sim renders, as a small glTF), a toggle to the
camera-colored voxel map (or both at once) for comparing the models against what was recorded, a status line, and
below it every viewframe's real-vs-sim slider (build_slider_page.py's component and images).

    python export_viewer.py SIM_BUILD SLIDER_PAGE_DIR OUTDIR --status "Round 1: ..." [--voxel 0.1] [--texture 512] \\
        --scene SIM_BUILD/scene/NAME/scene.usda [--lod medium,low]

The 3D scene is usd_gltf.py's: library models at the page's lod (medium, else low), each stored once and placed by
many nodes, the terrain decimated, textures <= --texture px, binary split into scene_<k>.wasm chunks of <= 14 MB.
SLIDER_PAGE_DIR is build_slider_page.py's OUTDIR (its img/ and data are reused). Writes OUTDIR/{index.html,
scene.gltf, scene_<k>.wasm, voxels.wasm, viewframe_sliders.js, img/}. Publish OUTDIR/index.html with files =
scene.gltf (contentType application/json), every scene_<k>.wasm, voxels.wasm, viewframe_sliders.js and img/*.jpg
(republish the same URL each round).
"""

import argparse
import json
from pathlib import Path
import re
import shutil

import numpy as np

from render_viewframes import clean_voxel_mask
from usd_gltf import export_scene

parser = argparse.ArgumentParser()
parser.add_argument("sim_build", type=Path)
parser.add_argument("slider_page", type=Path)
parser.add_argument("out", type=Path)
parser.add_argument("--status", default="")
parser.add_argument("--title", default="dimpi5 Loop Scene")
parser.add_argument("--voxel", type=float, default=0.1, help="voxel map downsample for the page (m)")
parser.add_argument("--texture", type=int, default=512, help="largest texture side in the page (px)")
parser.add_argument("--scene", type=Path, required=True, help="the scene.usda the round rendered (its render.json 'scene')")
parser.add_argument("--lod", default="medium,low", help="library models' lod variant for the page, first one a model has")
args = parser.parse_args()

sb = args.sim_build
args.out.mkdir(parents=True, exist_ok=True)


def to_three(v, center):
    """odom (x, y, z up) -> three.js (x, y up, z toward the viewer), centered; a rotation, so faces keep their winding."""
    v = np.asarray(v, float) - center
    return np.c_[v[:, 0], v[:, 2], -v[:, 1]]


# the page's frame: centered on the walked ground (the voxels use the same one)
g = np.load(sb / "ground.npz")
height, cell, origin = g["height"], float(g["cell"]), g["origin_xy"].astype(float)
ij = np.argwhere(~np.isnan(height))
center = np.array([*(origin + (ij.min(0) + ij.max(0)) / 2 * cell), float(np.nanmin(height))])

# ---- the 3D scene: the USD the sim renders, at the page's detail level, each library model stored once
scene_usda = args.scene
for old in args.out.glob("scene*"):
    old.unlink()
scene_counts = export_scene(scene_usda, args.out, lambda v: to_three(v, center), lod=tuple(args.lod.split(",")),
                            texture_side=args.texture)
print(f"scene {scene_usda}: {scene_counts}")

# ---- voxel map: camera-colored voxels at --voxel m, int16 positions (2 cm units) + rgb
# per cell the mean position and mean color of its 4 cm voxels (strays dropped as in the voxel panel)
c = np.load(sb / "colored_voxels.npz")
keep = clean_voxel_mask(sb, c["xyz"], float(c["voxel_size"]))
xyz, rgb = c["xyz"][keep].astype(np.float64), c["rgb"][keep].astype(np.float64)
cell = np.floor(xyz / args.voxel).astype(np.int64)
cell -= cell.min(axis=0)
span = cell.max(axis=0) + 1
_, which, members = np.unique((cell[:, 0] * span[1] + cell[:, 1]) * span[2] + cell[:, 2], return_inverse=True, return_counts=True)
mean_xyz = np.stack([np.bincount(which, xyz[:, i]) for i in range(3)], 1) / members[:, None]
mean_rgb = np.stack([np.bincount(which, rgb[:, i]) for i in range(3)], 1) / members[:, None]
p = to_three(mean_xyz, center)
q = np.clip(np.round(p / 0.02), -32767, 32767).astype(np.int16)
# served as .wasm: the one binary type artifacts serve; the page only fetches its bytes
with open(args.out / "voxels.wasm", "wb") as fh:
    fh.write(np.array([len(q)], np.uint32).tobytes())
    fh.write(q.tobytes())
    fh.write(np.round(mean_rgb).astype(np.uint8).tobytes())

# ---- sliders: reuse the slider page's component, images and data
shutil.copy2(args.slider_page / "viewframe_sliders.js", args.out / "viewframe_sliders.js")
if (args.out / "img").exists():
    shutil.rmtree(args.out / "img")
shutil.copytree(args.slider_page / "img", args.out / "img")
page = (args.slider_page / "index.html").read_text()
data = re.search(r"const DATA = (\{.*?\n\})\n", page, re.S).group(1)

counts = {
    "facades": len(list((scene_usda.parent / "facades").glob("*.usda"))),
    "objects": len(list((scene_usda.parent / "objects").glob("*.usda"))),
    "voxels": int(len(q)),
    "voxel_m": args.voxel,
    "viewframes": len(json.loads(data)["viewframes"]),
}
html = (Path(__file__).parent / "viewer_page.html").read_text()
html = html.replace("__TITLE__", args.title).replace("__STATUS__", args.status).replace("__DATA__", data).replace("__COUNTS__", json.dumps(counts))
(args.out / "index.html").write_text(html)
sizes = {f.name: f.stat().st_size // 1024 for f in args.out.glob("*") if f.is_file()}
print(f"wrote {args.out}: {counts}; sizes KB {sizes}")
