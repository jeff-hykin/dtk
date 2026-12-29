"""Review sheets for placing models by eye: one card per detected object (detect/objects.json) with its photo crops,
a top view and a side view of its map points (in its box frame, the fitted box drawn, the ground line), and its id,
label votes and size. Writes <sim_build>/model/cards/sheet_NN.jpg, CARDS_PER_SHEET cards each.

usage: python object_cards.py <sim_build> [--per-sheet 12] [--only obj0001 ...]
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
parser.add_argument("--per-sheet", type=int, default=12)
parser.add_argument("--only", nargs="*")
args = parser.parse_args()

detect = args.sim_build / "detect"
objects = json.loads((detect / "objects.json").read_text())
objects = objects["objects"] if isinstance(objects, dict) else objects
if args.only:
    objects = [o for o in objects if o["id"] in args.only]
out = args.sim_build / "model" / "cards"
out.mkdir(parents=True, exist_ok=True)
CW, CH = 900, 300  # card size


def point_view(xy: np.ndarray, rgb: np.ndarray, rect, size=200, extent=None, ground=None) -> np.ndarray:
    """Scatter (x, y) points colored, with a rectangle (x0, y0, x1, y1) and optional ground line, y up."""
    img = np.full((size, size, 3), 30, np.uint8)
    if extent is None:
        extent = max(rect[2] - rect[0], rect[3] - rect[1]) * 0.75 + 0.5
    cx, cy = (rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2
    to_px = lambda x, y: (int((x - cx) / extent * size / 2 + size / 2), int(size / 2 - (y - cy) / extent * size / 2))
    for (x, y), c in zip(xy, rgb):
        u, v = to_px(x, y)
        if 0 <= u < size and 0 <= v < size:
            img[v, u] = c[::-1]
    cv2.rectangle(img, to_px(rect[0], rect[3]), to_px(rect[2], rect[1]), (0, 200, 255), 1)
    if ground is not None:
        _, gv = to_px(0, ground)
        cv2.line(img, (0, gv), (size - 1, gv), (80, 160, 80), 1)
    img = put_label(img, f"{2 * extent:.1f} m", (4, size - 16), size=12, color=(180, 180, 180))
    return img


cards = []
for o in objects:
    card = np.full((CH, CW, 3), 15, np.uint8)
    x = 0
    for crop in o.get("crops", [])[:3]:
        im = cv2.imread(str(detect / crop["file"]))
        if im is None:
            continue
        s = min(220 / im.shape[0], 200 / im.shape[1])
        im = cv2.resize(im, (max(1, int(im.shape[1] * s)), max(1, int(im.shape[0] * s))))
        card[30 : 30 + im.shape[0], x : x + im.shape[1]] = im
        x += im.shape[1] + 4
    pts_file = detect / o["points_file"] if o.get("points_file") else None
    box = o["box"]
    c, size, yaw = np.array(box["center"]), np.array(box["size"]), box["yaw"]
    if pts_file and pts_file.exists():
        p = np.load(pts_file)
        xyz = p["xyz"] if "xyz" in p.files else p[p.files[0]]
        rgb = p["rgb"] if "rgb" in p.files else np.full((len(xyz), 3), 200, np.uint8)
        R = np.array([[np.cos(-yaw), -np.sin(-yaw)], [np.sin(-yaw), np.cos(-yaw)]])
        local = (xyz[:, :2] - c[:2]) @ R.T
        top = point_view(local, rgb, (-size[0] / 2, -size[1] / 2, size[0] / 2, size[1] / 2))
        ground_z = o.get("ground_z")
        ground_z = c[2] - size[2] / 2 if ground_z is None else ground_z
        zrel = xyz[:, 2] - ground_z
        z0 = c[2] - size[2] / 2 - ground_z
        side = point_view(np.c_[local[:, 0], zrel], rgb, (-size[0] / 2, z0, size[0] / 2, z0 + size[2]), ground=0.0)
        card[30:230, 480:680] = top
        card[30:230, 690:890] = side
    votes = ", ".join(f"{k} {v:.2f}" for k, v in sorted(o.get("label_votes", {}).items(), key=lambda kv: -kv[1])[:3])
    card = put_label(card, f"{o['id']}  {o['label']}  ({votes})", (6, 7), size=16)
    card = put_label(
        card,
        f"size {size[0]:.2f} x {size[1]:.2f} x {size[2]:.2f} m  pts {o.get('n_points', 0)}  frames {o.get('n_frames', 0)}  facade gap {o.get('facade_clearance_m', 0):.2f} m",
        (6, 243),
        size=15,
        color=(200, 200, 200),
    )
    card = put_label(card, "top (box frame)", (480, 235), size=12, color=(150, 150, 150))
    card = put_label(card, "side (z above ground)", (690, 235), size=12, color=(150, 150, 150))
    cards.append(card)

for i in range(0, len(cards), args.per_sheet):
    chunk = cards[i : i + args.per_sheet]
    sheet = np.vstack(chunk + [np.zeros((CH, CW, 3), np.uint8)] * (args.per_sheet - len(chunk)))
    cv2.imwrite(str(out / f"sheet_{i // args.per_sheet:02d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
print(f"{len(cards)} cards in {(len(cards) + args.per_sheet - 1) // args.per_sheet} sheets at {out}")
