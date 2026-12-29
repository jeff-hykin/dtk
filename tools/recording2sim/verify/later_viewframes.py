"""One viewframe per area, from the walk's last visit there. A walk that passes a place twice (a loop's start and end)
sees it twice, and what is parked there can differ; the scene is built as the later pass saw it, so a viewframe from
the earlier pass would show a real image the scene does not match (aic_loop1's vf02: a car parked there between the
passes). Each viewframe is moved to the keyframe of the latest pass that looks at the same spot (the point --look m ahead of
its camera; more than --gap s later, from within --reach m of it, the spot within --turn degrees of straight ahead,
whichever way the walk came back); viewframes that then land on the same spot are kept once.
Rewrites verify/viewframes.json (the old one kept as viewframes_before_later.json).

usage: python later_viewframes.py SIM_BUILD [--gap 60] [--reach 6] [--turn 45]
"""

import argparse
import json
from pathlib import Path
import shutil

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("sim_build", type=Path)
parser.add_argument("--gap", type=float, default=60.0, help="s after the viewframe that counts as a later pass")
parser.add_argument("--reach", type=float, default=6.0, help="m a later keyframe may be from the viewframe")
parser.add_argument("--turn", type=float, default=35.0, help="degrees off straight ahead the spot may be in a later keyframe")
parser.add_argument("--look", type=float, default=5.0, help="m ahead of the viewframe's camera: the spot it looks at")
args = parser.parse_args()

path = args.sim_build / "verify" / "viewframes.json"
data = json.loads(path.read_text())
before = args.sim_build / "verify" / "viewframes_before_later.json"
if not before.exists():
    shutil.copy(path, before)
    source = data
else:
    source = json.loads(before.read_text())
keyframes = json.loads((args.sim_build / "keyframes.json").read_text())["keyframes"]
poses = np.array([k["T_map_cam"] for k in keyframes])
ts = np.array([k["ts"] for k in keyframes])
heading = lambda T: np.arctan2(T[1, 2], T[0, 2])  # the camera's forward (z) axis on the ground


def angle(a, b):
    return abs((a - b + np.pi) % (2 * np.pi) - np.pi)


out, kept_spots = [], []
for view in source["viewframes"]:
    T = np.array(view["T_map_cam"])
    # what the viewframe looks at: the spot --look m ahead of its camera, on the ground plane's height
    forward = T[:3, 2] / np.linalg.norm(T[:2, 2])
    target = T[:3, 3] + forward * args.look
    to_target = target[None, :2] - poses[:, :2, 3]
    dist = np.linalg.norm(to_target, axis=1)
    fwd = poses[:, :2, 2] / np.linalg.norm(poses[:, :2, 2], axis=1, keepdims=True)
    off = np.arccos(np.clip(np.einsum("ij,ij->i", fwd, to_target / np.maximum(dist[:, None], 1e-6)), -1, 1))
    # later keyframes that look at the same spot from nearby, whichever way the walk came back
    later = np.nonzero((ts > view["ts"] + args.gap) & (dist > 2.0) & (dist < args.reach + args.look) & (off < np.radians(args.turn)))[0]
    new = dict(view)
    if len(later):
        # the last pass through the spot, its keyframe looking most squarely at it from nearest the viewframe's range
        last = later[ts[later] >= ts[later].max() - args.gap]
        k = int(last[np.argmin(abs(dist[last] - args.look) + 3.0 * off[last])])
        new.update(k=k, file=keyframes[k]["file"], ts=keyframes[k]["ts"], T_map_cam=keyframes[k]["T_map_cam"])
        new["why"] = view["why"] + f" (moved to the walk's later pass, {ts[k] - view['ts']:.0f} s on: the scene is that pass)"
        new.pop("along_m", None)
    Tn = np.array(new["T_map_cam"])
    if any(np.linalg.norm(Tn[:2, 3] - s[:2, 3]) < 3.0 and angle(heading(Tn), heading(s)) < np.radians(30) for s in kept_spots):
        print(f"{view['name']}: same spot as one kept, left out")
        continue
    kept_spots.append(Tn)
    if len(later):
        print(f"{view['name']}: moved to keyframe {new['k']} ({ts[new['k']] - view['ts']:.0f} s later)")
    out.append(new)
data["viewframes"] = out
data["note"] = (data.get("note", "") + " One viewframe per area, from the walk's last pass there (later_viewframes.py).").strip()
path.write_text(json.dumps(data, indent=1))
print(f"{len(out)} viewframes")
