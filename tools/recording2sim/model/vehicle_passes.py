"""Did this car move? The lidar's own answer, per pass: a pass is a stretch of the walk with the lidar within --reach of
the car's spot (no scan there for --gap s ends it). In each pass, inside the car's placed footprint, the deskewed scans
(/pointlio_lidar, put in the map by traj.npz as lidar_intensity.py does) hit either a body (0.3-1.2 m over the ground:
a car is there) or the ground in the footprint's interior (0.4 m in from its edges: a parked car hides it, so the spot
was empty). A pass with at least --min-hits of either is decided by which there were more of; fewer is unseen.

A car occupied on every pass that saw it stayed parked: the map's fused points are its own. One empty on a later pass
than it was occupied left (or was moved): the scene is the walk's last pass, so build_objects.py leaves it out, as it
does transient.py's. One empty earlier and occupied later arrived: it is the scene's.

    PY vehicle_passes.py SIM_BUILD RECORDING.mcap [--reach 15] [--gap 60] [--min-hits 20]

Writes SIM_BUILD/model/vehicle_passes.json: {oid: {"passes": [{"t0", "t1", "body", "ground", "state"}], "state":
"parked" | "left" | "arrived" | "unseen"}} with t0, t1 in s from the recording's start.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("sim_build", type=Path)
parser.add_argument("mcap", type=Path)
parser.add_argument("--reach", type=float, default=15.0, help="m: the lidar range used (lidar_intensity.py's)")
parser.add_argument("--gap", type=float, default=60.0, help="s with no scan near the spot that ends a pass (transient.py's)")
# a lidar ring crossing a car's side leaves tens of returns; fewer is a glancing ray, not a look
parser.add_argument("--min-hits", type=int, default=20)
parser.add_argument("--topic", default="/pointlio_lidar")
args = parser.parse_args()
from mcap.reader import make_reader  # noqa: E402
from mcap_ros2.decoder import DecoderFactory  # noqa: E402

SB = args.sim_build
# the placed cars: the live scene's where SIM_BUILD is a live workspace (scene_ws.py), else its own build's
placed = SB / "live" / "objects" / "index.json"
index = json.loads((placed if placed.exists() else SB / "model" / "objects" / "index.json").read_text())
boxes = {o["id"]: o["box"] for o in json.loads((SB / "detect" / "objects.json").read_text())["objects"]}
cars = []
for m in index:
    if m["build"] != "car":
        continue
    d, b = m["decision"], boxes.get(m["id"], {"size": [4.5, 1.8, 1.5]})
    x, y, z, yaw = m["pose"][:4]
    cars.append((m["id"], np.array([x, y]), z, yaw, float(d.get("length", b["size"][0])), float(d.get("width", b["size"][1]))))
centers = cKDTree(np.array([c[1] for c in cars]))
tr = np.load(SB / "traj.npz")
ts, T_map_cam, T_cam_mid = tr["ts"], tr["T_map_cam"], np.linalg.inv(tr["T_mid360_cam"])
t_start = float(ts[0])
hits = {c[0]: [] for c in cars}  # oid -> [(t, body, ground)] per scan that saw its footprint
with open(args.mcap, "rb") as f:
    reader = make_reader(f, decoder_factories=[DecoderFactory()])
    for k, (_, _, _, msg) in enumerate(reader.iter_decoded_messages(topics=[args.topic])):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        i = int(np.clip(np.searchsorted(ts, t), 1, len(ts) - 1))
        i = i - 1 if abs(ts[i - 1] - t) < abs(ts[i] - t) else i
        if abs(ts[i] - t) > 0.06:
            continue
        T = T_map_cam[i] @ T_cam_mid
        near = centers.query_ball_point(T[:2, 3], args.reach + 3.0)
        if not near:
            continue
        a = np.frombuffer(bytes(msg.data), np.uint8).reshape(-1, msg.point_step)
        xyz = a[:, 0:12].copy().view(np.float32).reshape(-1, 3).astype(np.float64)
        rng = np.linalg.norm(xyz, axis=1)
        xyz = xyz[(rng > 0.5) & (rng < args.reach) & np.isfinite(xyz).all(1)]
        w = xyz @ T[:3, :3].T + T[:3, 3]
        for j in near:
            oid, c, z, yaw, L, W = cars[j]
            local = (w[:, :2] - c) @ np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
            inside = (np.abs(local[:, 0]) < L / 2) & (np.abs(local[:, 1]) < W / 2)
            if not inside.any():
                continue
            h = w[inside, 2] - z
            interior = (np.abs(local[inside, 0]) < L / 2 - 0.4) & (np.abs(local[inside, 1]) < W / 2 - 0.4)
            body = int(((h > 0.3) & (h < 1.2)).sum())
            ground = int((interior & (np.abs(h) < 0.1)).sum())
            if body or ground:
                hits[oid].append((t - t_start, body, ground))
        if k % 1000 == 0:
            print(f"{k} scans", flush=True)

out = {}
for oid, rows in hits.items():
    passes = []
    for t, body, ground in sorted(rows):
        if not passes or t - passes[-1]["t1"] > args.gap:
            passes.append({"t0": round(t, 1), "t1": round(t, 1), "body": 0, "ground": 0})
        p = passes[-1]
        p["t1"], p["body"], p["ground"] = round(t, 1), p["body"] + body, p["ground"] + ground
    for p in passes:
        p["state"] = "unseen" if max(p["body"], p["ground"]) < args.min_hits else ("occupied" if p["body"] > p["ground"] else "empty")
    seen = [p["state"] for p in passes if p["state"] != "unseen"]
    if not seen:
        state = "unseen"
    elif "occupied" in seen and seen[-1] == "empty":
        state = "left"
    elif seen[0] == "empty" and seen[-1] == "occupied":
        state = "arrived"
    else:
        state = "parked" if seen[-1] == "occupied" else "unseen"
    out[oid] = {"passes": passes, "state": state}
(SB / "model" / "vehicle_passes.json").write_text(json.dumps(out, indent=1))
counts = {s: sum(1 for v in out.values() if v["state"] == s) for s in ("parked", "left", "arrived", "unseen")}
print(f"{len(out)} cars: {counts}")
for oid, v in out.items():
    if len(v["passes"]) > 1 or v["state"] != "parked":
        print(oid, v["state"], [(p["t0"], p["t1"], p["body"], p["ground"], p["state"]) for p in v["passes"]])
