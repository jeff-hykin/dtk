"""Review sheets for choosing each facade's material by eye: one row per facade (model/facades/index.json) with its
photo texture (facade_photo.py's keyframes projected onto the wall, rectified: shows the pattern, brick rows, doors,
glass; kept in model/facade_cards/photo/) and the three keyframes that see it best (a few m off, looking at it,
spread along it) with its outline, plus its id and size. Writes <sim_build>/model/facade_cards/sheet_NN.jpg.

usage: python facade_cards.py <sim_build> [--per-sheet 6] [--only f001 ...]
"""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "verify"))
from labels import put_label  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("sim_build", type=Path)
parser.add_argument("--per-sheet", type=int, default=6)
parser.add_argument("--only", nargs="*")
args = parser.parse_args()

sb = args.sim_build
camera = json.loads((sb / "camera.json").read_text())
K, D, W, H = np.array(camera["K"]), np.array(camera["D"]), camera["width"], camera["height"]
keyframes = json.loads((sb / "keyframes.json").read_text())["keyframes"]
poses = np.array([k["T_map_cam"] for k in keyframes])
correction = sb / "verify" / "camera_correction.json"
if correction.exists():
    poses = poses @ np.array(json.loads(correction.read_text())["T_cam_corrected"])
centers, forward = poses[:, :3, 3], poses[:, :3, 2]
index = json.loads((sb / "model" / "facades" / "index.json").read_text())
if args.only:
    index = [e for e in index if e["id"] in args.only]
out = sb / "model" / "facade_cards"
out.mkdir(parents=True, exist_ok=True)
for old in out.glob("sheet_*.jpg"):  # photo/ stays
    old.unlink()
PW, PH = 400, 250


def project(k, pts):
    T = np.linalg.inv(poses[k])
    cam = pts @ T[:3, :3].T + T[:3, 3]
    uv, _ = cv2.projectPoints(cam, np.zeros(3), np.zeros(3), K, D)
    return uv.reshape(-1, 2), cam[:, 2]


def best_view(target, normal, used):
    """The keyframe on the street side that sees `target` nearest and most head-on."""
    rel = target[None, :2] - centers[:, :2]
    dist = np.linalg.norm(rel, axis=1)
    side = (centers[:, :2] - target[:2]) @ normal
    look = (forward[:, :2] * rel).sum(1) / np.maximum(np.linalg.norm(forward[:, :2], axis=1) * dist, 1e-6)
    head_on = side / np.maximum(dist, 1e-6)
    score = np.where((side > 1.0) & (dist > 4) & (dist < 25) & (look > 0.6), look + 0.5 * head_on - np.abs(dist - 10) / 12, -np.inf)
    for k in used:
        score[max(0, k - 8) : k + 8] = -np.inf  # spread the views out
    k = int(np.argmax(score))
    if not np.isfinite(score[k]):
        return None
    uv, z = project(k, target[None])
    return k if z[0] > 0 and 0 <= uv[0, 0] < W and 0 <= uv[0, 1] < H else None


def clip_near(poly, near=0.3):
    """The polygon (camera coords) cut to z >= near (Sutherland-Hodgman against one plane)."""
    out = []
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        if a[2] >= near:
            out.append(a)
        if (a[2] >= near) != (b[2] >= near):
            out.append(a + (b - a) * (near - a[2]) / (b[2] - a[2]))
    return np.array(out)


def fit(img, w, h):
    s = min(w / img.shape[1], h / img.shape[0])
    img = cv2.resize(img, (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))))
    canvas = np.full((h, w, 3), 20, np.uint8)
    canvas[: img.shape[0], : img.shape[1]] = img
    return canvas


rows = []
for e in index:
    box = e["box"]
    f0, f1, normal = np.array(box["front0"]), np.array(box["front1"]), np.array(box["normal"])
    bottom, top = e["bottom"], e["top"]
    row = np.full((PH + 24, 4 * PW + 12, 3), 20, np.uint8)
    photo = cv2.imread(str(out / "photo" / f"{e['id']}.png"))
    if photo is not None:
        row[24:, :PW] = fit(photo, PW, PH)
    used = []
    for slot, frac in enumerate((0.2, 0.5, 0.8)):
        p = f0 + (f1 - f0) * frac
        target = np.array([*p, bottom + 1.3])  # about camera height: the camera looks 25 degrees down
        k = best_view(target, normal, used)
        if k is None:
            continue
        used.append(k)
        img = cv2.imread(str(sb / keyframes[k]["file"]))
        # the street face's outline, cut at the camera's near plane, pinhole-projected (the lens bends it by ~1%)
        T = np.linalg.inv(poses[k])
        quad = np.array([[*f0, bottom], [*f1, bottom], [*f1, top], [*f0, top]])
        cam = clip_near(quad @ T[:3, :3].T + T[:3, 3])
        if len(cam) < 3:
            continue
        uv = (cam[:, :2] / cam[:, 2:3] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]).clip(-20000, 20000).astype(np.int32)
        cv2.polylines(img, [uv], True, (0, 255, 255), 2)
        row[24:, (slot + 1) * (PW + 4) : (slot + 1) * (PW + 4) + PW] = fit(img, PW, PH)
    label = f"{e['id']}  {e['length']:.1f} m long x {top - bottom:.1f} m tall  ({len(used)} views)"
    row = put_label(row, label, (6, 4), size=16)
    rows.append(row)

for n in range(0, len(rows), args.per_sheet):
    cv2.imwrite(str(out / f"sheet_{n // args.per_sheet:02d}.jpg"), np.vstack(rows[n : n + args.per_sheet]), [cv2.IMWRITE_JPEG_QUALITY, 80])
print(f"wrote {(len(rows) + args.per_sheet - 1) // args.per_sheet} sheets of {len(rows)} facades to {out}")
