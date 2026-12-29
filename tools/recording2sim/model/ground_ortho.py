"""A top-down photo of the ground from the walk's keyframes: every keyframe's lower half undistorted and cast onto the
ground (ground.npz heights, two refinements), each 5 cm cell the mean colour of the views that saw it --near to --far m away:
steep enough to be sharp, off the image's bottom edge (the walker's shadow and feet), averaged over frames.

    PY ground_ortho.py SIM_BUILD [--reach 6] [--every 1] [--stride 2]

Writes SIM_BUILD/model/ground/ortho.npz (rgb uint8 per cell, votes (5 x cells: frames that saw the cell as ground,
white, yellow, blue, red paint), range: 1 / the number of views per cell (inf unseen), cell, origin_xy) and
ortho.jpg. ground_paint.py reads it for paint the camera saw.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("sim_build", type=Path)
ap.add_argument("--reach", type=float, default=6.0)
ap.add_argument("--every", type=int, default=1)
ap.add_argument("--stride", type=int, default=2)
ap.add_argument("--near", type=float, default=1.2, help="m: views of a cell nearer than this are left out")
ap.add_argument("--far", type=float, default=4.0, help="m: and farther than this")
args = ap.parse_args()
SB = args.sim_build
cam = json.loads((SB / "camera.json").read_text())
K, D = np.array(cam["K"], float).reshape(3, 3), np.array(cam["D"], float)
W, Hh = cam["width"], cam["height"]
g = np.load(SB / "ground.npz")
GH, go, gc = g["height"], g["origin_xy"].astype(float), float(g["cell"])
GHf = np.where(np.isnan(GH), np.nanmedian(GH), GH)
CELL = 0.05
nx, ny = int(GH.shape[0] * gc / CELL), int(GH.shape[1] * gc / CELL)
acc = np.zeros((3, nx * ny), np.float32)
cnt = np.zeros(nx * ny, np.float32)
votes = np.zeros((5, nx * ny), np.uint16)  # per cell: frames that saw it as ground, white, yellow, blue, red paint
# the lower half's rays (undistorted, camera frame), once
v, u = np.mgrid[Hh // 2 : Hh : args.stride, 0:W : args.stride]
pix = np.c_[u.ravel(), v.ravel()].astype(np.float32)
und = cv2.undistortPoints(pix.reshape(-1, 1, 2), K, D).reshape(-1, 2)
rays = np.c_[und, np.ones(len(und))]
kf = json.loads((SB / "keyframes.json").read_text())["keyframes"][:: args.every]


def ground_z(xy):
    i = np.clip(((xy[:, 0] - go[0]) / gc).astype(int), 0, GH.shape[0] - 1)
    j = np.clip(((xy[:, 1] - go[1]) / gc).astype(int), 0, GH.shape[1] - 1)
    return GHf[i, j]


def frame_paint(img):
    """Per pixel: 0 ground, 1 white paint, 2 yellow, 3 blue, 4 red. The pixel's colour divided by the ground's around
    it (a 51 px median) under this frame's own light: sodium or LED casts and the white balance cancel, so faded
    yellow on orange-lit concrete still stands out as yellower than its ground, and a tar seam (darker, no hue) never
    passes."""
    f = img.astype(np.float32) + 1.0
    bg = np.stack([cv2.medianBlur(img[..., c], 51) for c in range(3)], -1).astype(np.float32) + 1.0
    r = f / bg  # BGR ratios: 1 = like the ground
    lum = r.mean(-1)
    b_, g_, r_ = r[..., 0], r[..., 1], r[..., 2]
    out = np.zeros(img.shape[:2], np.uint8)
    out[(lum >= 1.18) & (np.ptp(r, -1) < 0.12)] = 1  # white: brighter, same hue as the ground
    yel = (r_ + g_) / 2 - b_  # yellow: red and green up against blue
    blu = b_ - (r_ + g_) / 2
    red = r_ - (g_ + b_) / 2
    out[(yel >= 0.12) & (lum >= 0.92)] = 2
    out[(blu >= 0.12) & (lum >= 0.85)] = 3
    out[(red >= 0.15) & (lum >= 0.85) & (yel < 0.12)] = 4
    return out


for n_, k in enumerate(kf):
    img = cv2.imread(str(SB / k["file"]))
    if img is None:
        continue
    pp = frame_paint(img)
    T = np.array(k["T_map_cam"], float)
    d = rays @ T[:3, :3].T
    o = T[:3, 3]
    down = d[:, 2] < -0.05
    d, px = d[down], pix[down]
    # cast to the ground: the plane at the ground height under the camera, then twice at the height where it hit
    z0 = ground_z(o[None, :2])[0]
    t = (z0 - o[2]) / d[:, 2]
    for _ in range(2):
        hit = o + t[:, None] * d
        t = (ground_z(hit[:, :2]) - o[2]) / d[:, 2]
    hit = o + t[:, None] * d
    r = np.linalg.norm(hit[:, :2] - o[:2], axis=1)
    ok = (t > 0) & (r < args.reach)
    hit, px, r = hit[ok], px[ok], r[ok]
    ci, cj = ((hit[:, 0] - go[0]) / CELL).astype(int), ((hit[:, 1] - go[1]) / CELL).astype(int)
    inb = (ci >= 0) & (ci < nx) & (cj >= 0) & (cj < ny)
    ci, cj, px, r = ci[inb], cj[inb], px[inb], r[inb]
    # every view 1.2-4 m out (steep enough to be sharp, off the image's bottom edge with the walker's shadow and
    # feet) is averaged: one view alone is that frame's blur and noise
    band = (r >= args.near) & (r <= args.far)
    ci, cj, px, r = ci[band], cj[band], px[band], r[band]
    flat = ci * ny + cj
    col = img[px[:, 1].astype(int), px[:, 0].astype(int)][:, ::-1].astype(np.float32)
    # paint in this frame: a pixel brighter (white paint) or more saturated in a paint hue (yellow, blue, red) than
    # the frame's ground 25 px around it; each frame votes per cell, so worn paint seen faintly in many frames adds
    # up where an average of the frames would blur it into the ground
    pr = pp[px[:, 1].astype(int), px[:, 0].astype(int)]
    np.add.at(votes, (pr, flat), 1)
    for ch in range(3):
        np.add.at(acc[ch], flat, col[:, ch])
    np.add.at(cnt, flat, 1)
    if n_ % 200 == 0:
        print(f"{n_}/{len(kf)} keyframes", flush=True)
rgb = (acc / np.maximum(cnt, 1)).T.reshape(nx, ny, 3).clip(0, 255).astype(np.uint8)
rng = np.where(cnt.reshape(nx, ny) > 0, 1.0 / np.maximum(cnt.reshape(nx, ny), 1), np.inf).astype(np.float32)
out = SB / "model" / "ground" / "ortho.npz"
np.savez_compressed(out, rgb=rgb, range=rng, cell=CELL, origin_xy=go, votes=votes.reshape(5, nx, ny))
cv2.imwrite(str(out.with_suffix(".jpg")), np.flipud(rgb[..., ::-1].transpose(1, 0, 2)))
print(f"-> {out}: {np.isfinite(rng).mean():.1%} of cells seen")
