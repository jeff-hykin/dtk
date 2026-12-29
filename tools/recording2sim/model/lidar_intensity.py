"""The lidar's reflectivity on the ground, top-down: road paint is retro-reflective (glass beads), so stall lines,
stencils and disabled bays stand out in it even where the night camera washed them out. Every scan of the
recording's deskewed lidar (/pointlio_lidar: x, y, z, intensity in the lidar's frame) is put in the map by the walk's
poses (traj.npz: T_map_cam, T_mid360_cam), its points within 12 cm of the ground (ground.npz) and 15 m of the lidar
kept, and binned on a 5 cm grid.

    PY lidar_intensity.py SIM_BUILD RECORDING.mcap [--every 1] [--reach 15]

Writes SIM_BUILD/model/ground/intensity.npz: mean (mean intensity per cell), p_hi (the cell's 90th-percentile-ish:
mean of its top half), count, cell, origin_xy; and intensity.png (top-down, brighter = more reflective).
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("sim_build", type=Path)
parser.add_argument("mcap", type=Path)
parser.add_argument("--every", type=int, default=1, help="use every Nth scan")
parser.add_argument("--reach", type=float, default=15.0)
parser.add_argument("--topic", default="/pointlio_lidar")
args = parser.parse_args()
from mcap.reader import make_reader  # noqa: E402
from mcap_ros2.decoder import DecoderFactory  # noqa: E402

SB = args.sim_build
tr = np.load(SB / "traj.npz")
ts, T_map_cam, T_mid_cam = tr["ts"], tr["T_map_cam"], tr["T_mid360_cam"]
T_cam_mid = np.linalg.inv(T_mid_cam)
g = np.load(SB / "ground.npz")
H, gcell, gorig = g["height"], float(g["cell"]), g["origin_xy"].astype(float)
CELL = 0.05
nx, ny = int(H.shape[0] * gcell / CELL), int(H.shape[1] * gcell / CELL)
s_sum = np.zeros(nx * ny, np.float32)
s_cnt = np.zeros(nx * ny, np.uint16)
s_sq = np.zeros(nx * ny, np.float32)
used = 0
with open(args.mcap, "rb") as f:
    r = make_reader(f, decoder_factories=[DecoderFactory()])
    for k, (_, _, msg, dec) in enumerate(r.iter_decoded_messages(topics=[args.topic])):
        if k % args.every:
            continue
        t = dec.header.stamp.sec + dec.header.stamp.nanosec * 1e-9
        i = int(np.clip(np.searchsorted(ts, t), 1, len(ts) - 1))
        i = i - 1 if abs(ts[i - 1] - t) < abs(ts[i] - t) else i
        if abs(ts[i] - t) > 0.06:
            continue
        a = np.frombuffer(bytes(dec.data), np.uint8).reshape(-1, dec.point_step)
        xyz = a[:, 0:12].copy().view(np.float32).reshape(-1, 3).astype(np.float64)
        inten = a[:, 12:16].copy().view(np.float32).ravel()
        rng = np.linalg.norm(xyz, axis=1)
        keep = (rng > 0.5) & (rng < args.reach) & np.isfinite(xyz).all(1)
        xyz, inten = xyz[keep], inten[keep]
        T = T_map_cam[i] @ T_cam_mid  # the lidar (mid360_link = livox_frame) in the map
        w = xyz @ T[:3, :3].T + T[:3, 3]
        gi = ((w[:, 0] - gorig[0]) / gcell).astype(int)
        gj = ((w[:, 1] - gorig[1]) / gcell).astype(int)
        inb = (gi >= 0) & (gi < H.shape[0]) & (gj >= 0) & (gj < H.shape[1])
        w, inten, gi, gj = w[inb], inten[inb], gi[inb], gj[inb]
        on = np.abs(w[:, 2] - H[gi, gj]) < 0.12
        w, inten = w[on], inten[on]
        ci = ((w[:, 0] - gorig[0]) / CELL).astype(int)
        cj = ((w[:, 1] - gorig[1]) / CELL).astype(int)
        ok = (ci >= 0) & (ci < nx) & (cj >= 0) & (cj < ny)
        flat = ci[ok] * ny + cj[ok]
        np.add.at(s_sum, flat, inten[ok])
        np.add.at(s_sq, flat, inten[ok] ** 2)
        np.add.at(s_cnt, flat, 1)
        used += 1
        if used % 500 == 0:
            print(f"{used} scans", flush=True)
cnt = s_cnt.reshape(nx, ny).astype(np.float32)
mean = np.where(cnt > 0, s_sum.reshape(nx, ny) / np.maximum(cnt, 1), np.nan).astype(np.float32)
std = np.sqrt(np.maximum(np.where(cnt > 0, s_sq.reshape(nx, ny) / np.maximum(cnt, 1), 0) - np.nan_to_num(mean) ** 2, 0))
out = SB / "model" / "ground" / "intensity.npz"
np.savez_compressed(out, mean=mean, std=std.astype(np.float32), count=s_cnt.reshape(nx, ny), cell=CELL, origin_xy=gorig,
                    source=f"{args.mcap.name} {args.topic}, {used} scans")
img = np.clip(np.nan_to_num(mean) * 2, 0, 255).astype(np.uint8)
cv2.imwrite(str(out.with_suffix(".png")), np.flipud(img.T))
print(f"{used} scans -> {out} ({nx}x{ny} at {CELL} m), cells seen {np.mean(cnt > 0):.1%}, intensity p50/p99 {np.nanpercentile(mean, 50):.0f}/{np.nanpercentile(mean, 99):.0f}")
