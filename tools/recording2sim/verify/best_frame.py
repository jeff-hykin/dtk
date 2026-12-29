"""The recorded camera frame that sees a spot best, from every frame of the walk (SIM_BUILD/traj.npz, ~16k poses), not
only the keyframes: per candidate, the share of the spot's points the camera sees unoccluded (a z-buffer of the map
points in front of them) and its distance; the closest frame that sees most of it wins. Its image comes out of the
recording (.mcap next to SIM_BUILD), with the spot's box drawn on a copy by `dtk markup_image`.

    PY best_frame.py SIM_BUILD --points X,Y,Z [X,Y,Z ...] | --object obj0220 [--out DIR] [--name NAME] [--max-range 40]

Prints the frame (index, time, distance, seen share) and writes DIR/NAME.jpg and NAME_marked.jpg. Says when no frame
came closer than the range, or saw under half the spot: then the lidar is the better witness there.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "label"))
from detect_common import load_camera, project  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("sim_build", type=Path)
parser.add_argument("--points", nargs="*", help="spot points X,Y,Z (map frame)")
parser.add_argument("--object", help="an object id: its own lidar points (detect/points/<id>.npz)")
parser.add_argument("--out", type=Path, default=Path("."))
parser.add_argument("--name")
parser.add_argument("--max-range", type=float, default=40.0, help="farthest camera considered (m)")
parser.add_argument("--image-topic", default="/orbbec/color_image/compressed")
args = parser.parse_args()
sb = args.sim_build.resolve()
if args.object:
    spot = np.load(sb / "detect" / "points" / f"{args.object}.npz")["xyz"].astype(float)
else:
    spot = np.array([[float(v) for v in p.split(",")] for p in args.points])
if len(spot) > 400:
    spot = spot[np.random.default_rng(0).choice(len(spot), 400, replace=False)]
name = args.name or args.object or "spot"
K, D, W, H = load_camera(sb)
traj = np.load(sb / "traj.npz")
T_all, ts = traj["T_map_cam"], traj["ts"]
center = spot.mean(0)
cam = T_all[:, :3, 3]
dist = np.linalg.norm(cam - center, axis=1)
facing = np.einsum("ij,ij->i", T_all[:, :3, 2], (center - cam)) / np.maximum(dist, 1e-6)
cand = np.flatnonzero((dist < args.max_range) & (facing > 0.5))
if not len(cand):
    print(f"{name}: no frame within {args.max_range} m faces it (nearest camera {dist.min():.1f} m): the lidar decides here")
    sys.exit(2)
pts = np.load(sb / "map_points.npz")["xyz"]
near = pts[np.linalg.norm(pts[:, :2] - center[:2], axis=1) < args.max_range + 5][::2]
cell = 8  # z-buffer cell (px)
best = None
for i in cand[np.argsort(dist[cand])][:300]:
    T = T_all[i]
    pc = (spot - T[:3, 3]) @ T[:3, :3]
    ok = pc[:, 2] > 0.3
    uv = project(pc[ok], K, D, W, H)
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    if inside.sum() < 0.5 * len(spot):
        continue
    qc = (near - T[:3, 3]) @ T[:3, :3]
    qc = qc[(qc[:, 2] > 0.3) & (qc[:, 2] < dist[i] + 5)]
    quv = project(qc, K, D, W, H)
    qin = (quv[:, 0] >= 0) & (quv[:, 0] < W) & (quv[:, 1] >= 0) & (quv[:, 1] < H)
    zbuf = np.full((H // cell + 1, W // cell + 1), np.inf)
    np.minimum.at(zbuf, ((quv[qin, 1] // cell).astype(int), (quv[qin, 0] // cell).astype(int)), qc[qin, 2])
    z = pc[ok][inside, 2]
    front = zbuf[(uv[inside, 1] // cell).astype(int), (uv[inside, 0] // cell).astype(int)]
    seen = float(np.mean(z <= front + 0.3)) * inside.sum() / len(spot)
    score = seen - dist[i] / args.max_range
    if best is None or score > best[0]:
        best = (score, i, seen, uv[inside])
if best is None:
    print(f"{name}: no frame within {args.max_range} m has it in view (nearest camera {dist.min():.1f} m): the lidar decides here")
    sys.exit(2)
_, i, seen, uv = best
t = float(ts[i])
print(f"{name}: frame {i} at t {t:.3f}, {dist[i]:.1f} m away, {seen:.0%} of it seen unoccluded")

from mcap.reader import make_reader  # noqa: E402
from mcap_ros2.decoder import DecoderFactory  # noqa: E402

with open(next(sb.parent.glob("*.mcap")), "rb") as f:
    reader = make_reader(f, decoder_factories=[DecoderFactory()])
    blob, got = None, None
    for _, _, message, decoded in reader.iter_decoded_messages(topics=[args.image_topic], start_time=int((t - 0.2) * 1e9), end_time=int((t + 0.2) * 1e9)):
        if got is None or abs(message.log_time / 1e9 - t) < abs(got - t):
            blob, got = bytes(decoded.data), message.log_time / 1e9
args.out.mkdir(parents=True, exist_ok=True)
img = args.out / f"{name}.jpg"
img.write_bytes(blob)
x0, y0 = np.clip(uv.min(0), 0, [W - 1, H - 1]).astype(int)
x1, y1 = np.clip(uv.max(0), 0, [W - 1, H - 1]).astype(int)
subprocess.run(["dtk", "markup_image", str(img), "--box", f"{x0},{y0},{max(4, x1 - x0)},{max(4, y1 - y0)}",
                "--label", f"{name}: frame {i}, {dist[i]:.0f} m, {seen:.0%} seen", "-o", str(args.out / f"{name}_marked.jpg")],
               capture_output=True)
print(json.dumps({"name": name, "frame": int(i), "t": t, "image_t": got, "distance_m": round(float(dist[i]), 1), "seen": round(seen, 2),
                  "image": str(img), "marked": str(args.out / f"{name}_marked.jpg")}))
