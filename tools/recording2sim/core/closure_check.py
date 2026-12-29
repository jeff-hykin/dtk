"""Check a loop closure by eye: a top-down map with each time-piece of the walk in its own color. Where the walk
passes the same wall twice, a good closure draws ONE line (the colors mix); a bad one draws two parallel lines
in two colors, or a wall that bends where one piece hands over to the next.

    python closure_check.py walk.db out.png --lidar lio_lidar --odometry lio_odometry [--pieces 6]
    python closure_check.py walk.db out.png --lidar lio_lidar --poses map/poses.npy --split-at 151 312 522 572 939

walk.db: a memory2 recording with a per-scan lidar stream. Poses come from --odometry, or from --poses
(stamp x y z qx qy qz qw rows, e.g. a corrected trajectory). Clouds are taken as in the sensor's frame unless
--clouds-in-world. Pieces are equal time spans, or split at --split-at seconds from the start (put the splits at
the recording's data gaps: those are where odometry jumps). Keeps returns from 0.7 m below to 1.5 m above the
sensor, so walls, poles and cars show and the ground does not. Needs dimos's venv.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("db", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--lidar", required=True)
    parser.add_argument("--odometry")
    parser.add_argument("--poses", type=Path)
    parser.add_argument("--pieces", type=int, default=6)
    parser.add_argument("--split-at", type=float, nargs="*", help="seconds from the start")
    parser.add_argument("--clouds-in-world", action="store_true")
    parser.add_argument("--stride", type=int, default=4, help="use every Nth scan")
    parser.add_argument("--pixel", type=float, default=0.1, help="meters per pixel")
    args = parser.parse_args()

    from dimos.memory.store.sqlite import SqliteStore

    store = SqliteStore(path=str(args.db))
    store.start()
    if args.poses:
        poses = np.load(args.poses)
    else:
        rows = []
        for obs in store.stream(args.odometry).order_by("ts"):
            p = obs.data.pose
            rows.append((obs.ts, p.position.x, p.position.y, p.position.z, p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w))
        poses = np.array(rows)
    start = poses[0, 0]
    edges = (
        [start] + [start + s for s in sorted(args.split_at)] + [poses[-1, 0] + 1]
        if args.split_at
        else list(np.linspace(start, poses[-1, 0] + 1, args.pieces + 1))
    )
    pieces: list[list[np.ndarray]] = [[] for _ in range(len(edges) - 1)]
    for n, obs in enumerate(store.stream(args.lidar).order_by("ts")):
        if n % args.stride:
            continue
        i = int(np.clip(np.searchsorted(poses[:, 0], obs.ts), 0, len(poses) - 1))
        xyz = obs.data.points_f32()[:, :3].astype(np.float64)
        world = xyz if args.clouds_in_world else xyz @ Rotation.from_quat(poses[i, 4:8]).as_matrix().T + poses[i, 1:4]
        rise = world[:, 2] - poses[i, 3]
        keep = (rise > -0.7) & (rise < 1.5) & (np.linalg.norm(world[:, :2] - poses[i, 1:3], axis=1) < 40)
        piece = int(np.clip(np.searchsorted(edges, obs.ts, side="right") - 1, 0, len(pieces) - 1))
        pieces[piece].append(world[keep][::3])
    store.stop()

    everything = np.concatenate([np.concatenate(p) for p in pieces if p])
    low, high = everything[:, :2].min(axis=0), everything[:, :2].max(axis=0)
    size = np.ceil((high - low) / args.pixel).astype(int) + 1
    colors = plt.get_cmap("tab10")(np.arange(len(pieces)) % 10)[:, :3]
    image = np.zeros((size[1], size[0], 3))
    count = np.zeros((size[1], size[0]))
    for color, piece in zip(colors, pieces, strict=True):
        if not piece:
            continue
        cells = ((np.concatenate(piece)[:, :2] - low) / args.pixel).astype(int)
        hits = np.zeros((size[1], size[0]))
        np.add.at(hits, (cells[:, 1], cells[:, 0]), 1)
        seen = hits >= 2
        image[seen] += color
        count[seen] += 1
    image = np.where(count[..., None] > 0, image / np.maximum(count, 1)[..., None], 0.0)
    inches = size / 100
    figure = plt.figure(figsize=(max(inches[0], 6), max(inches[1], 6) + 0.6))
    plt.imshow(image, origin="lower", extent=[low[0], high[0], low[1], high[1]])
    plt.plot(poses[:, 1], poses[:, 2], color="white", lw=0.4, alpha=0.6)
    for k, color in enumerate(colors):
        span = f"{edges[k] - start:.0f}-{edges[k + 1] - start:.0f} s"
        plt.plot([], [], color=color, lw=6, label=f"piece {k + 1}: {span}")
    plt.legend(loc="upper right", fontsize=8, facecolor="black", labelcolor="white")
    plt.gca().set_facecolor("black")
    plt.title("one color per time-piece: overlapping walls must be one line, not two")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out, dpi=100, bbox_inches="tight", facecolor="black")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
