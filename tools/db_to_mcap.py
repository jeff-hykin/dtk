#!/usr/bin/env python3
"""Convert a dimos memory2 .db recording into a ROS2-compatible .mcap file."""

import argparse
import heapq
import json
import re
import sqlite3
import struct
import sys
import time
from pathlib import Path

import numpy as np
from mcap.writer import Writer
from rosbags.typesys import Stores, get_typestore

typestore = get_typestore(Stores.ROS2_HUMBLE)

Time = typestore.types["builtin_interfaces/msg/Time"]
Header = typestore.types["std_msgs/msg/Header"]
Vector3 = typestore.types["geometry_msgs/msg/Vector3"]
Point = typestore.types["geometry_msgs/msg/Point"]
Quaternion = typestore.types["geometry_msgs/msg/Quaternion"]
Pose = typestore.types["geometry_msgs/msg/Pose"]
PointStamped = typestore.types["geometry_msgs/msg/PointStamped"]
PoseStamped = typestore.types["geometry_msgs/msg/PoseStamped"]
PoseWithCovariance = typestore.types["geometry_msgs/msg/PoseWithCovariance"]
Twist = typestore.types["geometry_msgs/msg/Twist"]
TwistWithCovariance = typestore.types["geometry_msgs/msg/TwistWithCovariance"]
Transform = typestore.types["geometry_msgs/msg/Transform"]
TransformStamped = typestore.types["geometry_msgs/msg/TransformStamped"]
TFMessage = typestore.types["tf2_msgs/msg/TFMessage"]
Image = typestore.types["sensor_msgs/msg/Image"]
CompressedImage = typestore.types["sensor_msgs/msg/CompressedImage"]
CameraInfo = typestore.types["sensor_msgs/msg/CameraInfo"]
RegionOfInterest = typestore.types["sensor_msgs/msg/RegionOfInterest"]
Imu = typestore.types["sensor_msgs/msg/Imu"]
PointCloud2 = typestore.types["sensor_msgs/msg/PointCloud2"]
PointField = typestore.types["sensor_msgs/msg/PointField"]
Odometry = typestore.types["nav_msgs/msg/Odometry"]
NavPath = typestore.types["nav_msgs/msg/Path"]

# dimos ImageFormat name -> (ROS encoding, numpy dtype, channels)
IMAGE_ENCODINGS = {
    "RGB": ("rgb8", np.uint8, 3),
    "BGR": ("bgr8", np.uint8, 3),
    "RGBA": ("rgba8", np.uint8, 4),
    "BGRA": ("bgra8", np.uint8, 4),
    "GRAY": ("mono8", np.uint8, 1),
    "GRAY16": ("mono16", np.uint16, 1),
    "DEPTH16": ("16UC1", np.uint16, 1),
    "DEPTH": ("32FC1", np.float32, 1),
}


def ros_time(seconds):
    nanoseconds = int(round(seconds * 1e9))
    return Time(sec=nanoseconds // 1_000_000_000, nanosec=nanoseconds % 1_000_000_000)


def header(seconds, frame_id):
    return Header(stamp=ros_time(seconds), frame_id=frame_id or "")


def covariance36(source):
    if source is None:
        return np.zeros(36, dtype=np.float64)
    return np.asarray(source, dtype=np.float64).reshape(36)


def covariance9(source):
    if source is None:
        return np.zeros(9, dtype=np.float64)
    return np.asarray(source, dtype=np.float64).reshape(9)


def to_pose(dimos_pose):
    position = dimos_pose.position
    orientation = dimos_pose.orientation
    return Pose(
        position=Point(x=float(position.x), y=float(position.y), z=float(position.z)),
        orientation=Quaternion(
            x=float(orientation.x), y=float(orientation.y), z=float(orientation.z), w=float(orientation.w)
        ),
    )


def convert_point_stamped(message, seconds):
    return PointStamped(
        header=header(seconds, message.frame_id),
        point=Point(x=float(message.x), y=float(message.y), z=float(message.z)),
    )


def convert_pose_stamped(message, seconds):
    return PoseStamped(header=header(seconds, message.frame_id), pose=to_pose(message))


def convert_image(message, seconds):
    encoding, dtype, channels = IMAGE_ENCODINGS[message.format.name]
    pixels = np.ascontiguousarray(message.data, dtype=dtype)
    return Image(
        header=header(seconds, message.frame_id),
        height=int(message.height),
        width=int(message.width),
        encoding=encoding,
        is_bigendian=0,
        step=int(message.width) * channels * dtype().itemsize,
        data=pixels.reshape(-1).view(np.uint8),
    )


def convert_compressed_image(message, seconds):
    # the encoded bytes pass through untouched (jpeg/png/webp), so nothing is re-compressed
    return CompressedImage(
        header=header(seconds, message.frame_id),
        format=str(message.format),
        data=np.frombuffer(bytes(message.data), dtype=np.uint8),
    )


def convert_camera_info(message, seconds):
    return CameraInfo(
        header=header(seconds, message.frame_id),
        height=int(message.height),
        width=int(message.width),
        distortion_model=message.distortion_model or "plumb_bob",
        d=np.asarray(message.D, dtype=np.float64),
        k=np.asarray(message.K, dtype=np.float64).reshape(9),
        r=np.asarray(message.R, dtype=np.float64).reshape(9),
        p=np.asarray(message.P, dtype=np.float64).reshape(12),
        binning_x=int(message.binning_x),
        binning_y=int(message.binning_y),
        roi=RegionOfInterest(x_offset=0, y_offset=0, height=0, width=0, do_rectify=False),
    )


def convert_imu(message, seconds):
    orientation = message.orientation
    angular = message.angular_velocity
    linear = message.linear_acceleration
    return Imu(
        header=header(seconds, message.frame_id),
        orientation=Quaternion(
            x=float(orientation.x), y=float(orientation.y), z=float(orientation.z), w=float(orientation.w)
        ),
        orientation_covariance=covariance9(message.orientation_covariance),
        angular_velocity=Vector3(x=float(angular.x), y=float(angular.y), z=float(angular.z)),
        angular_velocity_covariance=covariance9(getattr(message, "angular_velocity_covariance", None)),
        linear_acceleration=Vector3(x=float(linear.x), y=float(linear.y), z=float(linear.z)),
        linear_acceleration_covariance=covariance9(getattr(message, "linear_acceleration_covariance", None)),
    )


POINT_FIELDS = [
    PointField(name="x", offset=0, datatype=7, count=1),
    PointField(name="y", offset=4, datatype=7, count=1),
    PointField(name="z", offset=8, datatype=7, count=1),
    PointField(name="intensity", offset=12, datatype=7, count=1),
]


def convert_pointcloud(message, seconds):
    points = message.points_f32()
    intensities = message.intensities_f32()
    count = points.shape[0]
    packed = np.zeros((count, 4), dtype=np.float32)
    packed[:, :3] = points
    if intensities is not None and intensities.shape[0] == count:
        packed[:, 3] = intensities
    return PointCloud2(
        header=header(seconds, message.frame_id),
        height=1,
        width=count,
        fields=POINT_FIELDS,
        is_bigendian=False,
        point_step=16,
        row_step=16 * count,
        data=packed.reshape(-1).view(np.uint8),
        is_dense=True,
    )


def convert_odometry(message, seconds):
    linear = message.twist.linear
    angular = message.twist.angular
    return Odometry(
        header=header(seconds, message.frame_id),
        child_frame_id=message.child_frame_id or "",
        pose=PoseWithCovariance(pose=to_pose(message.pose), covariance=covariance36(message.pose.covariance)),
        twist=TwistWithCovariance(
            twist=Twist(
                linear=Vector3(x=float(linear.x), y=float(linear.y), z=float(linear.z)),
                angular=Vector3(x=float(angular.x), y=float(angular.y), z=float(angular.z)),
            ),
            covariance=covariance36(message.twist.covariance),
        ),
    )


def convert_path(message, seconds):
    poses = [convert_pose_stamped(pose, pose.ts or seconds) for pose in message.poses]
    return NavPath(header=header(seconds, message.frame_id), poses=poses)


def convert_tf(message, seconds):
    transforms = []
    for entry in message.transforms:
        translation = entry.translation
        rotation = entry.rotation
        transforms.append(
            TransformStamped(
                header=header(entry.ts or seconds, entry.frame_id),
                child_frame_id=entry.child_frame_id or "",
                transform=Transform(
                    translation=Vector3(
                        x=float(translation.x), y=float(translation.y), z=float(translation.z)
                    ),
                    rotation=Quaternion(
                        x=float(rotation.x), y=float(rotation.y), z=float(rotation.z), w=float(rotation.w)
                    ),
                ),
            )
        )
    return TFMessage(transforms=transforms)


CONVERTERS = {
    "Image": ("sensor_msgs/msg/Image", convert_image),
    "CompressedImage": ("sensor_msgs/msg/CompressedImage", convert_compressed_image),
    "CameraInfo": ("sensor_msgs/msg/CameraInfo", convert_camera_info),
    "Imu": ("sensor_msgs/msg/Imu", convert_imu),
    "PointCloud2": ("sensor_msgs/msg/PointCloud2", convert_pointcloud),
    "Odometry": ("nav_msgs/msg/Odometry", convert_odometry),
    "PointStamped": ("geometry_msgs/msg/PointStamped", convert_point_stamped),
    "PoseStamped": ("geometry_msgs/msg/PoseStamped", convert_pose_stamped),
    "Path": ("nav_msgs/msg/Path", convert_path),
    "TFMessage": ("tf2_msgs/msg/TFMessage", convert_tf),
}


# A stream dimos stores under the "jpeg" codec holds a jpeg in each row; reading it
# through the store would decode every frame to pixels and write it out raw, many
# times larger. So those rows are read straight from sqlite and the jpeg bytes are
# written as a CompressedImage, untouched.
class StoredJpeg:
    def __init__(self, frame_id, data):
        self.frame_id = frame_id
        self.data = data


def convert_stored_jpeg(message, seconds):
    return CompressedImage(
        header=header(seconds, message.frame_id),
        format="jpeg",
        data=np.frombuffer(message.data, dtype=np.uint8),
    )


def jpeg_streams(database_path):
    connection = sqlite3.connect(str(database_path))
    try:
        rows = connection.execute("SELECT name, config FROM _streams").fetchall()
    finally:
        connection.close()
    return {
        name
        for name, config in rows
        if json.loads(config).get("codec_id") == "jpeg" and json.loads(config).get("payload_module", "").endswith(".Image")
    }


def stored_jpeg_events(database_path, stream_name, limit):
    from dimos_lcm.sensor_msgs.Image import Image as LCMImage

    connection = sqlite3.connect(str(database_path))
    try:
        query = (
            f'SELECT s.ts, b.data FROM "{stream_name}" s JOIN "{stream_name}_blob" b ON b.id = s.id ORDER BY s.ts'
            + (f" LIMIT {int(limit)}" if limit else "")
        )
        for seconds, blob in connection.execute(query):
            message = LCMImage.lcm_decode(bytes(blob))
            yield seconds, stream_name, type("Observation", (), {"data": StoredJpeg(message.header.frame_id, bytes(message.data))})
    finally:
        connection.close()


# Map Editor writes a named map into a .db as `map_<name>_<leaf>` (and into an .mcap as
# `map/<name>/<leaf>` with `message_encoding="lcm"` + `lcm_type` / `dimos.payload_type`
# metadata) and decodes those channels as raw LCM when reopening. Passing them through as
# LCM keeps saved maps, annotations, transforms, floor grids and places intact.
MAP_LEAVES = ("cloud", "voxels", "path", "annotations", "views", "slice", "pipeline", "named_locations")
LCM_STRING_FINGERPRINT = b"\x21\xbf\x37\x09\x9b\x9d\x5e\x15"


def is_map_name(name):
    return (
        1 <= len(name) <= 64
        and name[0].isascii()
        and name[0].isalpha()
        and all(ch.isascii() and (ch.isalnum() or ch == "_") for ch in name)
    )


def lcm_type_from_payload_module(payload_module):
    parts = payload_module.split(".")
    if parts[:2] == ["dimos", "msgs"] and len(parts) in (4, 5):
        return f"{parts[2]}.{parts[-1]}"
    return payload_module


def saved_map_target(stream_name, lcm_type):
    if stream_name == "named_locations" and lcm_type == "visualization_msgs.InteractiveMarkerUpdate":
        return "/named_locations", None
    if stream_name.startswith(("map_builder_", "map/")) or not stream_name.startswith("map_"):
        return None, None
    rest = stream_name[4:]
    leaf = next((candidate for candidate in MAP_LEAVES if rest.endswith("_" + candidate)), None)
    if leaf is None:
        floor_match = re.search(r"_(floor_\d+)$", rest)
        if floor_match:
            leaf = floor_match.group(1)
    if leaf is None:
        return None, None
    map_name = rest[: -(len(leaf) + 1)]
    if not is_map_name(map_name):
        return None, None
    return f"map/{map_name}/{leaf}", (map_name if leaf == "annotations" else None)


def rewrite_annotations_floors(blob, map_name):
    if len(blob) < 13 or blob[:8] != LCM_STRING_FINGERPRINT or blob[-1] != 0:
        return blob
    (length,) = struct.unpack_from(">I", blob, 8)
    if len(blob) != 12 + length:
        return blob
    try:
        state = json.loads(blob[12:-1].decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return blob
    floors = state.get("floorStreams") if isinstance(state, dict) else None
    if not isinstance(floors, list) or not floors:
        return blob
    pattern = re.compile(rf"^map_{re.escape(map_name)}_(floor_\d+)$")
    rewritten = [
        f"map/{map_name}/{match.group(1)}" if isinstance(entry, str) and (match := pattern.match(entry)) else entry
        for entry in floors
    ]
    if rewritten == floors:
        return blob
    state["floorStreams"] = rewritten
    encoded = json.dumps(state, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return LCM_STRING_FINGERPRINT + struct.pack(">I", len(encoded) + 1) + encoded + b"\x00"


def saved_lcm_streams(database_path):
    connection = sqlite3.connect(str(database_path))
    try:
        rows = connection.execute("SELECT name, config FROM _streams").fetchall()
        blob_tables = {
            row[0]
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
        }
        result = {}
        for name, config_json in rows:
            config = json.loads(config_json)
            codec_id = config.get("codec_id", "lcm")
            payload_module = config.get("payload_module", "")
            lcm_type = lcm_type_from_payload_module(payload_module)
            if codec_id not in ("lcm", "lz4+lcm") or not re.fullmatch(r"\w+\.\w+", lcm_type):
                continue
            default_topic, annotations_map = saved_map_target(name, lcm_type)
            if default_topic is None:
                continue
            quoted = '"' + name.replace('"', '""') + '"'
            blob_name = f"{name}_blob"
            quoted_blob = '"' + blob_name.replace('"', '""') + '"'
            has_rows = blob_name in blob_tables and bool(
                connection.execute(
                    f"SELECT EXISTS (SELECT 1 FROM {quoted} s JOIN {quoted_blob} b ON b.id = s.id)"
                ).fetchone()[0]
            )
            result[name] = (default_topic, lcm_type, payload_module, codec_id, annotations_map, has_rows)
        return result
    finally:
        connection.close()


def stored_lcm_events(database_path, stream_name, limit):
    quoted = '"' + stream_name.replace('"', '""') + '"'
    quoted_blob = '"' + f"{stream_name}_blob".replace('"', '""') + '"'
    connection = sqlite3.connect(str(database_path))
    try:
        query = (
            f"SELECT s.ts, b.data FROM {quoted} s JOIN {quoted_blob} b ON b.id = s.id ORDER BY s.ts, s.id"
            + (f" LIMIT {int(limit)}" if limit else "")
        )
        for seconds, blob in connection.execute(query):
            yield seconds, stream_name, bytes(blob)
    finally:
        connection.close()


def make_lcm_passthrough(codec_id, annotations_map):
    def convert(blob, _seconds):
        if codec_id == "lz4+lcm":
            import lz4.frame

            blob = lz4.frame.decompress(blob)
        if annotations_map is not None:
            blob = rewrite_annotations_floors(blob, annotations_map)
        return blob

    return convert


def stream_events(store, stream_name, limit):
    for index, observation in enumerate(store.streams[stream_name]):
        if limit and index >= limit:
            return
        yield observation.ts, stream_name, observation


def main(argv=None):
    parser = argparse.ArgumentParser(description="Convert a dimos memory2 .db recording to a ROS2 .mcap file")
    parser.add_argument("database", help="input recording .db")
    parser.add_argument("-o", "--out", help="output .mcap (default: <input>.mcap)")
    parser.add_argument("--limit", type=int, default=0, help="only convert the first N messages per stream")
    parser.add_argument("--streams", help="comma-separated subset of stream names")
    parser.add_argument(
        "--topics",
        help="json {stream: topic} naming the mcap topic of a stream (default: /<stream>)",
    )
    arguments = parser.parse_args(argv)

    database_path = Path(arguments.database).expanduser()
    output_path = Path(arguments.out).expanduser() if arguments.out else database_path.with_suffix(".mcap")

    # Imported here, not at module scope, so other scripts can reuse the converters below
    # against dimos checkouts that have no memory2.
    try:
        from dimos.memory2.store.sqlite import SqliteStore
    except ImportError:
        # checkouts where memory2 has been renamed to memory
        from dimos.memory.store.sqlite import SqliteStore

    store = SqliteStore(path=str(database_path), must_exist=True)
    topics = json.loads(arguments.topics) if arguments.topics else {}
    stream_names = arguments.streams.split(",") if arguments.streams else store.list_streams()
    stored_jpeg = jpeg_streams(database_path)
    saved_lcm = saved_lcm_streams(database_path)

    with open(output_path, "wb") as output_file:
        writer = Writer(output_file)
        writer.start(profile="ros2", library="db_to_mcap")

        channels = {}
        skipped = []
        for stream_name in stream_names:
            if stream_name in saved_lcm:
                default_topic, lcm_type, payload_module, codec_id, annotations_map, has_rows = saved_lcm[stream_name]
                if not has_rows:
                    skipped.append(f"{stream_name} (empty)")
                    continue
                topic = topics.get(stream_name, default_topic)
                channel_id = writer.register_channel(
                    topic=topic,
                    message_encoding="lcm",
                    schema_id=0,
                    metadata={"lcm_type": lcm_type, "dimos.payload_type": payload_module},
                )
                channels[stream_name] = (channel_id, make_lcm_passthrough(codec_id, annotations_map), None)
                print(f"  {stream_name:34s} -> {topic:34s} {lcm_type} (lcm)", flush=True)
                continue
            if stream_name in stored_jpeg:
                ros_type, converter = "sensor_msgs/msg/CompressedImage", convert_stored_jpeg
            else:
                try:
                    first = next(iter(store.streams[stream_name]), None)
                except ImportError as error:
                    # a payload type this dimos checkout does not have (another branch's message)
                    skipped.append(f"{stream_name} ({error.name or error})")
                    continue
                if first is None:
                    skipped.append(f"{stream_name} (empty)")
                    continue
                payload_type = type(first.data).__name__
                if payload_type not in CONVERTERS:
                    skipped.append(f"{stream_name} ({payload_type})")
                    continue
                ros_type, converter = CONVERTERS[payload_type]
            definition, _ = typestore.generate_msgdef(ros_type)
            schema_id = writer.register_schema(name=ros_type, encoding="ros2msg", data=definition.encode())
            topic = topics.get(stream_name, "/" + stream_name)
            channel_id = writer.register_channel(topic=topic, message_encoding="cdr", schema_id=schema_id)
            channels[stream_name] = (channel_id, converter, ros_type)
            print(f"  {stream_name:34s} -> {topic:34s} {ros_type}", flush=True)

        for entry in skipped:
            print(f"  SKIPPED (no ROS mapping): {entry}", file=sys.stderr, flush=True)

        merged = heapq.merge(
            *(
                stored_lcm_events(database_path, name, arguments.limit)
                if name in saved_lcm
                else stored_jpeg_events(database_path, name, arguments.limit)
                if name in stored_jpeg
                else stream_events(store, name, arguments.limit)
                for name in channels
            ),
            key=lambda event: event[0],
        )

        written = 0
        failed = 0
        started_at = time.monotonic()
        for seconds, stream_name, observation in merged:
            channel_id, converter, ros_type = channels[stream_name]
            try:
                if ros_type is None:
                    payload = converter(observation, seconds)
                else:
                    ros_message = converter(observation.data, seconds)
                    payload = typestore.serialize_cdr(ros_message, ros_type)
            except Exception as error:
                failed += 1
                if failed <= 5:
                    print(f"  ! {stream_name} @ {seconds}: {error}", file=sys.stderr, flush=True)
                continue
            nanoseconds = int(round(seconds * 1e9))
            writer.add_message(
                channel_id=channel_id, log_time=nanoseconds, publish_time=nanoseconds, data=payload
            )
            written += 1
            if written % 1000 == 0:
                elapsed = time.monotonic() - started_at
                print(f"  {written} messages ({written / elapsed:.0f}/s)", flush=True)

        writer.finish()

    if callable(getattr(store, "close", None)):
        store.close()

    size_gb = output_path.stat().st_size / 1e9
    print(f"wrote {written} messages ({failed} failed) -> {output_path} [{size_gb:.2f} GB]")


if __name__ == "__main__":
    main()
