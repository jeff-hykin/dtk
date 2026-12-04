"""data_clouds_to_body — rewrite a lidar stream whose clouds are in the odometry's fixed frame (the Go2's `lidar` is in
`world`) into the robot's body frame, in a memory2 .db, in place: each cloud is moved by the inverse of the newest odometry
pose at or before it, the way GSC pairs scans with odometry.

    data_clouds_to_body <recording.db> [--lidar NAME] [--odom NAME] [--body-frame NAME] [-n] [-y]

A cloud keeps its timestamp, tags and per-point fields; its frame becomes --body-frame (default base_link). Clouds in any
other frame than the odometry's are left as they are. Nothing of the old stream is kept (re-pull the upload to undo)."""
from __future__ import annotations

import argparse
import bisect
import sqlite3
import sys
from pathlib import Path

import numpy as np

from data_dedup_points import drop_stream, rename_stream


def to_body(points: np.ndarray, pose) -> np.ndarray:
    """World points into the body of `pose` (inverse of the pose's rotation and position)."""
    from scipy.spatial.transform import Rotation as R

    q, p = pose.orientation, pose.position
    rotation = R.from_quat([q.x, q.y, q.z, q.w])
    return rotation.inv().apply(points.astype(np.float64) - np.array([p.x, p.y, p.z])).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("recording", type=Path)
    parser.add_argument("--lidar", default="lidar")
    parser.add_argument("--odom", default="odom")
    parser.add_argument("--body-frame", default="base_link")
    parser.add_argument("-n", "--dry-run", action="store_true", help="count what would move, write nothing")
    parser.add_argument("-y", "--yes", action="store_true", help="no confirmation prompt")
    arguments = parser.parse_args()

    try:
        from dimos.memory.store.sqlite import SqliteStore
    except ImportError:
        from dimos.memory2.store.sqlite import SqliteStore
    from dimos.msgs.sensor_msgs.PointCloud2 import PointCloud2

    store = SqliteStore(path=str(arguments.recording))
    odom_times, odom_poses, odom_frame = [], [], None
    for o in store.stream(arguments.odom).order_by("ts"):
        message = o.data
        pose = getattr(message, "pose", message)
        pose = getattr(pose, "pose", pose)
        odom_times.append(o.ts)
        odom_poses.append(pose)
        odom_frame = odom_frame or getattr(message, "frame_id", None)
    if not odom_times:
        sys.exit(f"no odometry in {arguments.odom!r}")
    print(f"{arguments.odom}: {len(odom_times)} poses in frame {odom_frame!r}")

    temporary = f"{arguments.lidar}__body"
    sink = None if arguments.dry_run else store.stream(temporary, PointCloud2)
    rows = moved = 0
    undecodable = before_odometry = 0
    for o in store.stream(arguments.lidar).order_by("ts"):
        try:
            cloud = o.data
            points = cloud.points_f32()
        except Exception as error:  # a truncated payload: it can't be read, so it can't be kept either
            undecodable += 1
            print(f"row at {o.ts}: undecodable cloud dropped ({type(error).__name__}: {error})", flush=True)
            continue
        rows += 1
        index = bisect.bisect_right(odom_times, o.ts) - 1
        in_fixed_frame = cloud.frame_id == odom_frame
        if in_fixed_frame and index < 0:  # before the first odometry pose: no body to move it into
            before_odometry += 1
            continue
        if in_fixed_frame:
            points = to_body(points, odom_poses[index])
            moved += 1
        if sink is not None:
            out = PointCloud2.from_numpy(
                points, frame_id=arguments.body_frame if in_fixed_frame else cloud.frame_id, timestamp=cloud.ts,
                intensities=cloud.intensities_f32(), offset_times=cloud.offset_times_u32(), tags=cloud.tags_u8(),
                lines=cloud.lines_u8(), flags=cloud.flags_u32(),
            )
            out.seq = cloud.seq
            sink.append(out, ts=o.ts, pose=o.pose, tags=o.tags or None)
    with sqlite3.connect(arguments.recording) as connection:
        expected = connection.execute(f'SELECT count(*) FROM "{arguments.lidar}"').fetchone()[0]
    if rows + undecodable + before_odometry != expected or rows == 0:
        if sink is not None:
            with sqlite3.connect(arguments.recording) as connection:
                drop_stream(connection, temporary)
        sys.exit(f"read {rows} of {expected} rows of {arguments.lidar}: refusing to replace it (left unchanged)")
    print(f"{arguments.lidar}: {moved} of {rows} clouds moved from {odom_frame!r} into {arguments.body_frame!r}; {undecodable} undecodable and {before_odometry} from before the first odometry pose dropped")
    if arguments.dry_run:
        return
    store.close() if hasattr(store, "close") else None
    if not arguments.yes and input(f"replace {arguments.lidar}? [y/N] ").strip().lower() != "y":
        with sqlite3.connect(arguments.recording) as connection:
            drop_stream(connection, temporary)
        sys.exit("left unchanged")
    with sqlite3.connect(arguments.recording) as connection:
        drop_stream(connection, arguments.lidar)
        rename_stream(connection, temporary, arguments.lidar)
        connection.commit()
    with sqlite3.connect(arguments.recording) as connection:
        connection.execute("VACUUM")
    print(f"replaced {arguments.lidar}")


if __name__ == "__main__":
    main()
