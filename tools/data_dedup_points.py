"""data_dedup_points — drop the points a lidar re-sends from the scan before (the Go2 L1 repeats part of each cloud), in
a memory2 .db, in place. The same test GSC's `drop_reseen_points` applies (keyframes::reseen): a point is a re-sent copy
when it lies, in a fixed frame, within both points' f32 rounding of a point of the previous scan on every axis.

    data_dedup_points <recording.db> [--stream NAME] [-n] [-y]

Each row keeps its timestamp, pose and tags; a cloud keeps its frame and per-point fields (intensity, offset times, tags,
lines, flags) for the points kept. A cloud in a sensor frame is placed by the row's pose to compare (a fixed-frame cloud
— world, odom, map — as it is). The stream is rewritten through dimos' store into a new stream that then takes the old
one's name; nothing is kept of the old one (rerun from the original upload to undo)."""
from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

import numpy as np

FIXED_FRAMES = {"world", "odom", "map"}


def reseen(previous: np.ndarray, previous_rounding: np.ndarray, scan: np.ndarray, scan_rounding: np.ndarray) -> np.ndarray:
    """Which of `scan`'s points (N x 3, f32) are a copy of one of `previous`'s: within both points' rounding on every axis.
    A grid of cell >= twice the largest tolerance, checking the 2 x 2 x 2 cells on the near side, as keyframes::reseen
    (vectorized: each previous cell's first point stands for it; at this cell size a cell holds one point)."""
    if len(previous) == 0 or len(scan) == 0:
        return np.zeros(len(scan), bool)
    cell = 2.0 * (previous_rounding.max() + scan_rounding.max())
    if cell == 0.0:
        cell = 1e-9
    prev64, scan64 = previous.astype(np.float64), scan.astype(np.float64)
    home_prev = np.floor(prev64 / cell).astype(np.int64)
    keys_prev = home_prev[:, 0] * 73856093 ^ home_prev[:, 1] * 19349663 ^ home_prev[:, 2] * 83492791
    order = np.argsort(keys_prev, kind="stable")
    sorted_keys = keys_prev[order]
    scaled = scan64 / cell
    home = np.floor(scaled).astype(np.int64)
    sides = np.where(scaled - home < 0.5, -1, 1)
    out = np.zeros(len(scan), bool)
    for corner in range(8):
        offset = np.stack([((corner >> a) & 1) * sides[:, a] for a in range(3)], axis=1)
        key_cells = home + offset
        keys = key_cells[:, 0] * 73856093 ^ key_cells[:, 1] * 19349663 ^ key_cells[:, 2] * 83492791
        at = np.searchsorted(sorted_keys, keys)
        found = (at < len(sorted_keys)) & (sorted_keys[np.minimum(at, len(sorted_keys) - 1)] == keys)
        idx = order[np.minimum(at, len(order) - 1)]
        tolerance = scan_rounding + previous_rounding[idx]
        close = np.all(np.abs(prev64[idx] - scan64) <= tolerance[:, None], axis=1)
        out |= found & close & (home_prev[idx] == key_cells).all(axis=1)
    return out


def rounding(fixed: np.ndarray, body: np.ndarray) -> np.ndarray:
    """Each point's f32 rounding (keyframes::ReseenPoint::new): half an ulp of each frame's largest coordinate, and a
    rotation moves a body-frame error by its length at most."""
    eps = float(np.finfo(np.float32).eps) / 2.0
    return eps * (np.abs(fixed.astype(np.float64)).max(axis=1) + np.linalg.norm(body.astype(np.float64), axis=1))


def place(points: np.ndarray, pose) -> np.ndarray:
    """Points of a sensor-frame cloud into the fixed frame by the row's pose (f32, as GSC places them)."""
    from scipy.spatial.transform import Rotation as R

    q = pose.orientation
    p = pose.position
    rotated = R.from_quat([q.x, q.y, q.z, q.w]).apply(points.astype(np.float64))
    return (rotated + np.array([p.x, p.y, p.z])).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("recording", type=Path)
    parser.add_argument("--stream", help="the lidar stream (default: the only PointCloud2 stream named lidar or *_clouds)")
    parser.add_argument("-n", "--dry-run", action="store_true", help="count what would be dropped, write nothing")
    parser.add_argument("-y", "--yes", action="store_true", help="no confirmation prompt")
    arguments = parser.parse_args()

    try:
        from dimos.memory.store.sqlite import SqliteStore
    except ImportError:
        from dimos.memory2.store.sqlite import SqliteStore
    from dimos.msgs.sensor_msgs.PointCloud2 import PointCloud2

    with sqlite3.connect(arguments.recording) as connection:
        streams = [row[0] for row in connection.execute("SELECT name FROM _streams")]
    name = arguments.stream
    if name is None:
        guesses = [s for s in streams if s == "lidar" or s.endswith("_clouds") or s.endswith("_lidar")]
        if len(guesses) != 1:
            sys.exit(f"pass --stream: lidar-looking streams are {guesses or 'none'} (all: {streams})")
        name = guesses[0]
    if name not in streams:
        sys.exit(f"no stream {name!r} (streams: {streams})")

    store = SqliteStore(path=str(arguments.recording))
    source = store.stream(name)
    temporary = f"{name}__dedup"
    sink = None if arguments.dry_run else store.stream(temporary, PointCloud2)
    previous = np.zeros((0, 3), np.float32)
    previous_rounding = np.zeros(0)
    total = dropped = rows = 0
    undecodable = 0
    for o in source.order_by("ts"):
        try:
            cloud = o.data
            body = cloud.points_f32()
        except Exception as error:  # a truncated payload: it can't be read, so it can't be kept either
            undecodable += 1
            print(f"row at {o.ts}: undecodable cloud dropped ({type(error).__name__}: {error})", flush=True)
            continue
        if (cloud.frame_id or "world") in FIXED_FRAMES or o.pose is None:
            if (cloud.frame_id or "world") not in FIXED_FRAMES:
                sys.exit(f"row at {o.ts}: cloud in frame {cloud.frame_id!r} has no pose to place it by")
            fixed, body_frame = body, np.zeros_like(body)
        else:
            fixed, body_frame = place(body, o.pose), body
        scan_rounding = rounding(fixed, body_frame)
        copy = reseen(previous, previous_rounding, fixed, scan_rounding)
        previous, previous_rounding = fixed, scan_rounding
        rows += 1
        total += len(body)
        dropped += int(copy.sum())
        if sink is not None:
            keep = ~copy
            field = lambda values: None if values is None else values[keep]  # noqa: E731
            kept = PointCloud2.from_numpy(
                body[keep], frame_id=cloud.frame_id, timestamp=cloud.ts, intensities=field(cloud.intensities_f32()),
                offset_times=field(cloud.offset_times_u32()), tags=field(cloud.tags_u8()), lines=field(cloud.lines_u8()),
                flags=field(cloud.flags_u32()),
            )
            kept.seq = cloud.seq
            sink.append(kept, ts=o.ts, pose=o.pose, tags=o.tags or None)
        if rows % 2000 == 0:
            print(f"{rows} scans, {dropped}/{total} points re-sent so far", flush=True)
    with sqlite3.connect(arguments.recording) as connection:
        expected = connection.execute(f'SELECT count(*) FROM "{name}"').fetchone()[0]
    if rows + undecodable != expected or rows == 0:
        if sink is not None:
            with sqlite3.connect(arguments.recording) as connection:
                drop_stream(connection, temporary)
        sys.exit(f"read {rows} of {expected} rows of {name} through dimos' store: refusing to replace it (left unchanged)")
    share = dropped / max(total, 1)
    print(f"{name}: {rows} scans, {dropped} of {total} points were re-sent copies ({share:.1%}); {undecodable} undecodable clouds dropped")
    if arguments.dry_run:
        return
    store.close() if hasattr(store, "close") else None
    if not arguments.yes and input(f"replace {name} with the deduplicated copy? [y/N] ").strip().lower() != "y":
        with sqlite3.connect(arguments.recording) as connection:
            drop_stream(connection, temporary)
        sys.exit("left unchanged")
    with sqlite3.connect(arguments.recording) as connection:
        drop_stream(connection, name)
        rename_stream(connection, temporary, name)
        connection.commit()
    with sqlite3.connect(arguments.recording) as connection:
        connection.execute("VACUUM")
    print(f"replaced {name}; file is now {arguments.recording.stat().st_size / 1e9:.2f} GB")


def stream_tables(connection, name: str) -> list[str]:
    present = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    return [f"{name}{suffix}" for suffix in ("", "_blob", "_vec", "_rtree") if f"{name}{suffix}" in present]


def rename_stream(connection, old: str, new: str) -> None:
    for table in stream_tables(connection, old):
        connection.execute(f'ALTER TABLE "{table}" RENAME TO "{new}{table[len(old):]}"')
    connection.execute("UPDATE _streams SET name = ? WHERE name = ?", (new, old))


def drop_stream(connection, name: str) -> None:
    for table in reversed(stream_tables(connection, name)):
        connection.execute(f'DROP TABLE IF EXISTS "{table}"')
    connection.execute("DELETE FROM _streams WHERE name = ?", (name,))


if __name__ == "__main__":
    main()
