"""data_tag_landmarks — turn a recording's grouped AprilTag visits into GSC landmark sightings, a `pgo-eval
--landmark-sightings` CSV, the way the live AprilTags module's `landmark_factor` would.

    data_tag_landmarks <recording.db> [--out FILE.csv] [--stream april_tags] [--body-frame base_link]
                       [--position-sd 0.05] [--rotation-sd -1] [--exclude ID ...]

Each row of the tag stream (a PoseStamped of the tag in the camera frame its header names, tags {marker_id}) is one
sighting at its own ts, landmark id = marker id. Its pose moves into the body frame through the static mount chain in
the recording's tf (body <- camera), so no odometry is used. Covariance is the module's: diag(rotation sd² x3,
position sd² x3), [rotation, position] order as pgo-eval reads it. A rotation sd <= 0 (the module's default) leaves the
rotation unknown, so a row is the 14-value point form (time, id, xyz, 3x3); otherwise the 44-value form (time, id, xyz,
rotation vector, 6x6)."""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R


def tf_edges(store):
    """Every edge in the tf streams: {(parent, child): [(rotation, translation), ...]} over all its samples."""
    edges = {}
    for name in [n for n in store.list_streams() if n == "tf" or n.startswith("tf_")]:
        for message in store.stream(name).order_by("ts"):
            # a tf_* stream of another type (e.g. jnav's tf_deformation) has no transforms
            if not hasattr(message.data, "transforms"):
                break
            for transform in message.data.transforms:
                parent, child = transform.frame_id.lstrip("/"), transform.child_frame_id.lstrip("/")
                t, q = transform.translation, transform.rotation
                edges.setdefault((parent, child), []).append((R.from_quat([q.x, q.y, q.z, q.w]), np.array([t.x, t.y, t.z])))
    return edges


def is_static(samples, tolerance=1e-6):
    """Every sample of an edge is the same transform."""
    rotation, translation = samples[0]
    return all(
        np.linalg.norm(t - translation) < tolerance and (r * rotation.inv()).magnitude() < tolerance for r, t in samples
    )


def static_chain(edges, source, target):
    """Pose of `target` in `source` (rotation, translation) through static edges only, None when there is no chain."""
    links = {}
    for (parent, child), samples in edges.items():
        if not is_static(samples):
            continue
        rotation, translation = samples[0]
        links[(parent, child)] = (rotation, translation)
        links[(child, parent)] = (rotation.inv(), -rotation.inv().apply(translation))
    paths = {source: (R.identity(), np.zeros(3))}
    frontier = [source]
    while frontier and target not in paths:
        frame = frontier.pop(0)
        for (parent, child), (rotation, translation) in links.items():
            if parent == frame and child not in paths:
                base_rotation, base_translation = paths[frame]
                paths[child] = (base_rotation * rotation, base_translation + base_rotation.apply(translation))
                frontier.append(child)
    return paths.get(target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("recording", type=Path)
    parser.add_argument("--out", type=Path, help="CSV to write (default: <recording>.tag_landmarks.csv beside it)")
    parser.add_argument("--stream", default="april_tags", help="grouped tag visits (PoseStamped, tags marker_id)")
    parser.add_argument("--body-frame", default="base_link", help="GSC's body frame (the odometry's)")
    parser.add_argument("--position-sd", type=float, default=0.05, help="per-axis position sd (m), AprilTagsConfig's")
    parser.add_argument("--rotation-sd", type=float, default=-1.0, help="per-axis rotation sd (rad); <= 0 = unknown")
    parser.add_argument("--exclude", type=int, nargs="*", default=[], help="marker ids not fixed in the world")
    arguments = parser.parse_args()

    try:
        from dimos.memory.store.sqlite import SqliteStore
    except ImportError:
        from dimos.memory2.store.sqlite import SqliteStore

    store = SqliteStore(path=str(arguments.recording))
    if arguments.stream not in store.list_streams():
        sys.exit(f"no {arguments.stream!r} stream in {arguments.recording}")
    edges = tf_edges(store)
    mounts = {}
    rows, counts, skipped = [], Counter(), Counter()
    for observation in store.stream(arguments.stream).order_by("ts"):
        marker_id = int(observation.tags["marker_id"])
        if marker_id in arguments.exclude:
            skipped["excluded"] += 1
            continue
        pose = observation.data
        camera = (pose.frame_id or "").lstrip("/")
        if camera not in mounts:
            mounts[camera] = static_chain(edges, arguments.body_frame, camera)
            if mounts[camera] is None:
                print(f"no static tf chain {arguments.body_frame} -> {camera!r}; its sightings are left out")
            else:
                print(f"mount {arguments.body_frame} <- {camera}: t={np.round(mounts[camera][1], 4).tolist()} "
                      f"q(xyzw)={np.round(mounts[camera][0].as_quat(), 4).tolist()}")
        if mounts[camera] is None:
            skipped["no mount"] += 1
            continue
        mount_rotation, mount_translation = mounts[camera]
        p, q = pose.position, pose.orientation
        position = mount_rotation.apply([p.x, p.y, p.z]) + mount_translation
        values = [observation.ts, marker_id, *position]
        position_variance = arguments.position_sd**2
        if arguments.rotation_sd > 0:
            rotation = mount_rotation * R.from_quat([q.x, q.y, q.z, q.w])
            covariance = np.diag([arguments.rotation_sd**2] * 3 + [position_variance] * 3)
            values += [*rotation.as_rotvec(), *covariance.ravel()]
        else:
            values += [*np.diag([position_variance] * 3).ravel()]
        rows.append(values)
        counts[marker_id] += 1

    out = arguments.out or arguments.recording.with_name(arguments.recording.name + ".tag_landmarks.csv")
    with open(out, "w") as file:
        form = "time, landmark id, body xyz, rotation vector, 6x6 covariance [rot, pos]" if arguments.rotation_sd > 0 \
            else "time, landmark id, body xyz, 3x3 position covariance"
        file.write(f"# {arguments.recording.name} {arguments.stream} in {arguments.body_frame}: {form}\n")
        for values in rows:
            file.write(",".join(repr(float(v)) if i != 1 else str(int(v)) for i, v in enumerate(values)) + "\n")
    print(f"{len(rows)} sightings of {len(counts)} markers -> {out}")
    for marker_id, count in sorted(counts.items()):
        print(f"  marker {marker_id}: {count}")
    for reason, count in skipped.items():
        print(f"  left out ({reason}): {count}")


if __name__ == "__main__":
    main()
