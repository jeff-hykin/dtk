"""Cards for the clusters residual_models.py left for review (model/residual_review.json): each with the cluster's
points drawn into the two nearest keyframes that see it (its outline in yellow on a crop), and a top and a side view
of its points, so it can be decided by eye like an object (a line in model/decisions_extra.jsonl, or nothing).
Writes model/cards/residual_NN.jpg.

usage: python residual_cards.py <sim_build> [--top 48] [--per-sheet 8]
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
parser.add_argument("--top", type=int, default=48)
parser.add_argument("--per-sheet", type=int, default=8)
args = parser.parse_args()

sb, model = args.sim_build, args.sim_build / "model"
review = json.loads((model / "residual_review.json").read_text())[: args.top]
cam = json.loads((sb / "camera.json").read_text())
K, D, W, H = np.array(cam["K"]), np.array(cam["D"]), cam["width"], cam["height"]
keyframes = json.loads((sb / "keyframes.json").read_text())["keyframes"]
poses = np.array([k["T_map_cam"] for k in keyframes])
corr = sb / "verify" / "camera_correction.json"
if corr.exists():
    poses = poses @ np.array(json.loads(corr.read_text())["T_cam_corrected"])
CW, CH = 900, 300


def views(xyz):
    """The two keyframes nearest the cluster that see most of it, as (image crop with its outline)."""
    center = xyz.mean(0)
    dist = np.linalg.norm(poses[:, :3, 3] - center, axis=1)
    out = []
    for k in np.argsort(dist)[:80]:
        if dist[k] < 2.5:
            continue
        Ti = np.linalg.inv(poses[k])
        pc = xyz @ Ti[:3, :3].T + Ti[:3, 3]
        front = pc[:, 2] > 0.5
        if front.mean() < 0.8:
            continue
        uv, _ = cv2.projectPoints(pc[front], np.zeros(3), np.zeros(3), K, D)
        uv = uv.reshape(-1, 2)
        inside = (uv[:, 0] > 0) & (uv[:, 0] < W) & (uv[:, 1] > 0) & (uv[:, 1] < H)
        if inside.mean() < 0.6:
            continue
        img = cv2.imread(str(sb / keyframes[k]["file"]))
        p = uv[inside].astype(int)
        hull = cv2.convexHull(p)
        cv2.polylines(img, [hull], True, (0, 230, 255), 3)
        x0, y0 = np.maximum(p.min(0) - 120, 0)
        x1, y1 = np.minimum(p.max(0) + 120, [W, H])
        crop = img[y0:y1, x0:x1]
        s = min(240 / crop.shape[0], 300 / crop.shape[1])
        out.append(cv2.resize(crop, (max(1, int(crop.shape[1] * s)), max(1, int(crop.shape[0] * s)))))
        if len(out) == 2:
            break
    return out


def scatter(a, b, size=200):
    img = np.full((size, size, 3), 30, np.uint8)
    span = max(np.ptp(a), np.ptp(b), 0.5)
    for x, y in zip((a - a.min()) / span, (b - b.min()) / span):
        img[int(size - 10 - y * (size - 20)), int(10 + x * (size - 20))] = (220, 220, 220)
    return img


cards = []
for c in review:
    xyz = np.load(model / c["points_file"])["xyz"].astype(np.float64)
    card = np.full((CH, CW, 3), 15, np.uint8)
    x = 0
    for crop in views(xyz):
        card[30 : 30 + crop.shape[0], x : x + crop.shape[1]] = crop
        x += crop.shape[1] + 4
    xy = xyz[:, :2] - xyz[:, :2].mean(0)
    _, _, vt = np.linalg.svd(xy, full_matrices=False)
    s, t = xy @ vt[0], xy @ vt[1]
    card[30:230, 690 - 210 : 690 - 10] = scatter(s, t)
    card[30:230, 690:890] = scatter(s, xyz[:, 2])
    card = put_label(card, f"{c['id']}  -> obj9{int(c['id'][1:]):03d}  {c['points']} pts  {c['length']:.1f} x {c['thickness']:.1f} m, {c['bottom_above_ground']:.1f}-{c['top_above_ground']:.1f} m up", (6, 7), size=16)
    card = put_label(card, f"center {np.round(c['center'], 1).tolist()}  rgb {c['rgb'] and [int(v) for v in c['rgb']]}", (6, 243), size=15, color=(200, 200, 200))
    card = put_label(card, "top (main axis)", (480, 235), size=12, color=(150, 150, 150))
    card = put_label(card, "side (along, z)", (690, 235), size=12, color=(150, 150, 150))
    cards.append(card)
(model / "cards").mkdir(parents=True, exist_ok=True)
for i in range(0, len(cards), args.per_sheet):
    chunk = cards[i : i + args.per_sheet]
    sheet = np.vstack(chunk + [np.zeros((CH, CW, 3), np.uint8)] * (args.per_sheet - len(chunk)))
    cv2.imwrite(str(model / "cards" / f"residual_{i // args.per_sheet:02d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
print(f"{len(cards)} residual cards")
