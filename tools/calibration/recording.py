"""Bounded MCAP sampling, using sensor timestamps and explicit frame transforms."""
from bisect import bisect_left
from collections import deque
import importlib

import cv2
import numpy as np
from mcap.reader import make_reader
from scipy.spatial.transform import Rotation, Slerp


KINDS = ("Image", "CompressedImage", "PointCloud2", "CameraInfo", "TFMessage", "CompressedVideo")


def kind(schema, channel):
    name = channel.metadata.get("dimos.payload_type", "") or (schema.name if schema else "")
    return next((k for k in KINDS if name.replace("/", ".").endswith("." + k)), None)


class Decoder:
    def __init__(self):
        self.cdr = None
        self.lcm = {}

    def decode(self, schema, channel, message):
        k = kind(schema, channel)
        if channel.message_encoding == "lcm" and k:
            if k not in self.lcm:
                package = "foxglove_msgs" if k == "CompressedVideo" else "tf2_msgs" if k == "TFMessage" else "sensor_msgs"
                module = importlib.import_module(f"dimos.msgs.raw.{package}.{k}")
                self.lcm[k] = getattr(module, k).lcm_decode
            return self.lcm[k](message.data)
        if channel.message_encoding == "cdr":
            if self.cdr is None:
                from mcap_ros2.decoder import DecoderFactory
                self.cdr = DecoderFactory()
            decode = self.cdr.decoder_for("cdr", schema)
            if decode:
                return decode(message.data)
        raise ValueError(f"Unsupported encoding {channel.message_encoding!r} on {channel.topic}")


def stamp(msg, logged, clock):
    if clock == "log":
        return logged / 1e9
    s = msg.timestamp if hasattr(msg, "timestamp") else msg.header.stamp
    t = float(s.sec) + float(getattr(s, "nanosec", getattr(s, "nsec", 0))) / 1e9
    if not np.isfinite(t) or t <= 0:
        raise ValueError("Missing/zero sensor timestamp; use --clock log only if log times are synchronized")
    return t


def image(msg):
    encoding = getattr(msg, "encoding", "compressed").lower()
    data = np.frombuffer(bytes(msg.data), np.uint8)
    if encoding in ("compressed", "jpeg", "jpg", "png"):
        result = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if result is None:
            raise ValueError("Cannot decode compressed camera frame")
        return result
    channels = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1}.get(encoding)
    if channels is None:
        raise ValueError(f"Unsupported image encoding: {encoding}")
    result = data.reshape(msg.height, msg.step)[:, :msg.width * channels].reshape(msg.height, msg.width, channels)
    conversions = {"rgb8": cv2.COLOR_RGB2BGR, "rgba8": cv2.COLOR_RGBA2BGR,
                   "bgra8": cv2.COLOR_BGRA2BGR, "mono8": cv2.COLOR_GRAY2BGR}
    return cv2.cvtColor(result, conversions[encoding]) if encoding in conversions else result.copy()


def points(msg, with_intensity=False, with_offsets=False):
    fields = {f.name: f for f in msg.fields}
    endian = ">" if msg.is_bigendian else "<"
    types = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f8"}
    columns = []
    names = ["x","y","z"] + (["intensity"] if with_intensity else []) + (["offset_time"] if with_offsets else [])
    for axis in names:
        f = fields.get(axis)
        if f is None or f.datatype not in types or f.count != 1:
            raise ValueError(f"PointCloud2 needs scalar field {axis}")
        if axis == "offset_time" and f.datatype != 6:
            raise ValueError("Expected Livox uint32 nanosecond offset_time")
        col = np.ndarray((msg.height, msg.width), dtype=endian + types[f.datatype],
                         buffer=bytes(msg.data), offset=f.offset,
                         strides=(msg.row_step, msg.point_step))
        columns.append(col.ravel())
    xyz = np.column_stack(columns[:3]).astype(float)
    valid = np.isfinite(xyz).all(axis=1) & (np.linalg.norm(xyz, axis=1) > 0.1)
    if with_intensity or with_offsets:
        return (xyz[valid], *(col[valid] for col in columns[3:]))
    return xyz[valid]


def tf_matrix(msg):
    t, q = msg.transform.translation, msg.transform.rotation
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    matrix[:3, 3] = [t.x, t.y, t.z]
    return matrix


def resolve_tf(edges, source, target):
    """TF parent<-child; return target<-source, only along constant edges."""
    graph = {}
    for (parent, child), matrices in edges.items():
        first = matrices[0]
        if any(not np.allclose(first, m, atol=1e-6) for m in matrices[1:]):
            continue
        graph.setdefault(child, []).append((parent, first))
        graph.setdefault(parent, []).append((child, np.linalg.inv(first)))
    queue = deque([(source, np.eye(4))])
    seen = set()
    while queue:
        frame, matrix = queue.popleft()
        if frame == target:
            return matrix
        if frame in seen:
            continue
        seen.add(frame)
        queue.extend((other, transform @ matrix) for other, transform in graph.get(frame, []))
    raise ValueError(f"No constant TF path {source!r} -> {target!r}. Supply --initial with T_camera_lidar "
                     "(camera optical axes: right, down, forward). World-frame clouds need motion compensation first.")


class PoseCoverageError(ValueError):
    """The recorded poses do not bracket a required timestamp."""


def interpolate_pose(history, timestamp, max_gap=.25):
    times = [item[0] for item in history]
    index = bisect_left(times, timestamp)
    if index < len(times) and times[index] == timestamp:
        return history[index][1].copy()
    if index == 0 or index == len(times):
        raise PoseCoverageError("Motion compensation would require pose extrapolation")
    ta, A = history[index-1]; tb, B = history[index]
    if tb-ta > max_gap or tb<=ta:
        raise PoseCoverageError("Motion compensation pose gap exceeds limit")
    fraction = (timestamp-ta)/(tb-ta)
    T = np.eye(4)
    T[:3,:3] = Slerp([ta,tb],Rotation.from_matrix(np.stack([A[:3,:3],B[:3,:3]])))([timestamp]).as_matrix()[0]
    T[:3,3] = (1-fraction)*A[:3,3]+fraction*B[:3,3]
    return T


def resolve_tf_at(edges, history, source, target, timestamp):
    """Evaluate a TF tree at a sensor time; dynamic edges require bounded interpolation."""
    graph = {}
    parents = {}
    for parent, child in edges:
        if child in parents and parents[child] != parent:
            raise ValueError(f"Ambiguous TF parents for {child!r}")
        parents[child] = parent
        graph.setdefault(child, []).append((parent, (parent, child), False))
        graph.setdefault(parent, []).append((child, (parent, child), True))
    queue = deque([(source, [])]); seen = set()
    while queue:
        frame, path = queue.popleft()
        if frame == target:
            result = np.eye(4)
            for key, inverse in path:
                values = edges[key]
                if len(values) == 1:
                    matrix = values[0]
                else:
                    unique = {}
                    for ts, value in history.get(key, []):
                        if ts in unique and not np.allclose(unique[ts], value, atol=1e-6):
                            raise ValueError(f"Conflicting TF poses at timestamp {ts} on {key}")
                        unique[ts] = value
                    matrix = interpolate_pose(sorted(unique.items()), timestamp)
                result = (np.linalg.inv(matrix) if inverse else matrix) @ result
            return result
        if frame in seen:
            continue
        seen.add(frame)
        queue.extend((other, path+[(key, inverse)]) for other, key, inverse in graph.get(frame, [])
                     if other not in seen)
    raise ValueError(f"No TF path {source!r} -> {target!r}")


def read_recording(path, camera, lidar=None, *, frames=20, seconds=60, start=0, tolerance=0.04, clock="sensor", motion_compensate=False, map_body_frame=None, with_intensity=False, articulated_reference=None, deskew=False, scan_latency=None, optical_frame=None, info_topic=None):
    if scan_latency is not None and (not deskew or not np.isfinite(scan_latency) or scan_latency < 0):
        raise ValueError("Scan arrival latency must be nonnegative and requires Livox deskew")
    if deskew and (not articulated_reference or clock != "sensor" or with_intensity):
        raise ValueError("Livox deskew needs sensor-clock scan-start stamps and an articulated reference")
    if articulated_reference and (map_body_frame or motion_compensate):
        raise ValueError("Articulated TF alignment requires a live scan and replaces rigid compensation")
    if map_body_frame and with_intensity:
        raise ValueError("Intensity sampling requires live scans")
    if map_body_frame and motion_compensate:
        raise ValueError("Static-map alignment and scan motion compensation are separate modes")
    decoder = Decoder()
    with open(path, "rb") as file:
        reader = make_reader(file)
        summary = reader.get_summary()
        if summary is None or summary.statistics is None:
            raise ValueError("MCAP needs a summary/index; recover or reindex it first")
        channels = summary.channels
        kinds = {c.topic: kind(summary.schemas.get(c.schema_id), c) for c in channels.values()}
        def topic(name):
            matches = [t for t in kinds if t.lstrip("/") == name.lstrip("/")]
            if len(matches) != 1:
                raise ValueError(f"Ambiguous/missing stream {name!r}; available: {list(kinds)}")
            return matches[0]
        camera = topic(camera)
        candidates = [t for t, k in kinds.items() if k == "PointCloud2"]
        if lidar is None:
            if len(candidates) != 1:
                raise ValueError(f"Select --lidar from {candidates}")
            lidar = candidates[0]
        else:
            lidar = topic(lidar)
        if kinds[camera] not in ("Image", "CompressedImage", "CompressedVideo") or kinds[lidar] != "PointCloud2":
            raise ValueError("Expected an image stream and a PointCloud2 stream")
        if map_body_frame:
            count = sum(summary.statistics.channel_message_counts.get(c.id, 0)
                        for c in channels.values() if c.topic == lidar)
            if count != 1:
                raise ValueError("Static-map mode requires exactly one map message in the recording")
        scan_ends = {}
        map_points = None
        t0 = summary.statistics.message_start_time + int(start * 1e9)
        end = min(t0 + int(seconds * 1e9), summary.statistics.message_end_time + 1)
        if end <= t0:
            raise ValueError("Requested window is outside recording")
        step = (end - t0) / frames
        next_frame = t0
        video = None
        video_started = False
        video_meta = {}
        cameras, clouds, edges, infos = [], [], {}, []
        tf_history = {}
        topics = [camera, lidar] + [t for t, k in kinds.items() if k in ("TFMessage", "CameraInfo")]
        # Include earlier TF and CameraInfo, which may only be published once.
        # A pose bracketing the last in-window sample can arrive just after end.
        pose_end = end + int(1e9) if motion_compensate or map_body_frame or articulated_reference else end
        for schema, channel, message in reader.iter_messages(topics=topics, end_time=pose_end):
            k = kinds[channel.topic]
            if message.log_time >= end and k != "TFMessage":
                continue
            if k in ("Image", "CompressedImage", "PointCloud2") and message.log_time < t0 and not (map_body_frame and channel.topic == lidar):
                continue
            if channel.topic == camera and k != "CompressedVideo" and message.log_time < next_frame:
                continue
            obj = decoder.decode(schema, channel, message)
            if channel.topic == camera and k == "CompressedVideo":
                import av
                from fractions import Fraction
                if video is None:
                    video = av.CodecContext.create({"h265": "hevc"}.get(obj.format, obj.format), "r")
                packet = av.Packet(bytes(obj.data))
                packet.pts = packet.dts = message.log_time
                packet.time_base = Fraction(1, 10**9)
                video_meta[message.log_time] = (stamp(obj, message.log_time, clock), obj.frame_id)
                try:
                    decoded_frames = video.decode(packet)
                except av.error.InvalidDataError:
                    if video_started:
                        raise
                    video_meta.pop(message.log_time, None)
                    continue
                for decoded_frame in decoded_frames:
                    video_started = True
                    logged = decoded_frame.pts
                    if logged is None or logged not in video_meta:
                        raise ValueError("Video decoder did not preserve packet timestamps")
                    ts, frame_id = video_meta.pop(logged)
                    if logged >= next_frame:
                        cameras.append((ts, logged, decoded_frame.to_ndarray(format="bgr24"), frame_id))
                        next_frame = logged + step
                continue
            if channel.topic == camera:
                cameras.append((stamp(obj, message.log_time, clock), message.log_time, image(obj), obj.header.frame_id))
                next_frame = message.log_time + step
            elif channel.topic == lidar:
                scan_start = stamp(obj, message.log_time, clock) if scan_latency is None else message.log_time/1e9-scan_latency
                if deskew:
                    # Obtain scan extent from the declared field, including padded rows.
                    _, offsets = points(obj, with_offsets=True)
                    if len(offsets):
                        duration = float(offsets.max())*1e-9
                        if scan_latency is not None:
                            scan_start -= duration
                        scan_ends[message.log_time] = scan_start + duration
                clouds.append((scan_start, message.log_time, obj.header.frame_id))
                if map_body_frame:
                    map_points = points(obj)
                    # Fixed metric voxel sampling bounds memory without choosing geometry by a seed.
                    _, ids = np.unique(np.floor(map_points / .05).astype(np.int64), axis=0, return_index=True)
                    map_points = map_points[ids]
            elif k == "TFMessage":
                for transform in obj.transforms:
                    key = (transform.header.frame_id, transform.child_frame_id)
                    matrix = tf_matrix(transform)
                    if message.log_time >= t0-int(1e9):
                        tf_history.setdefault(key, []).append((stamp(transform, message.log_time, clock), matrix))
                    values = edges.setdefault(key, [])
                    # Store first plus one differing matrix: enough to reject a moving edge.
                    if not values or (len(values) == 1 and not np.allclose(values[0], matrix, atol=1e-6)):
                        values.append(matrix)
            elif k == "CameraInfo":
                if info_topic is None or channel.topic.strip("/") == info_topic.strip("/"):
                    infos.append(obj)
        if not cameras or not clouds:
            raise ValueError("No camera/LiDAR messages in selected window")
        if map_body_frame:
            paired = []
            for ts, logged, bgr, frame in cameras:
                matrix = resolve_tf_at(edges, tf_history, clouds[0][2], map_body_frame, ts)
                xyz = map_points @ matrix[:3, :3].T + matrix[:3, 3]
                distance = np.linalg.norm(xyz, axis=1)
                xyz = xyz[(distance > .5) & (distance < 40)]
                if len(xyz) < 80:
                    raise ValueError("Too few map points near the camera pose; check localization/frame semantics")
                paired.append(dict(ts=ts, recording_seconds=(logged-summary.statistics.message_start_time)*1e-9,
                                   image=bgr, camera_frame=frame, lidar_frame=map_body_frame,
                                   points=xyz, dt=0., motion_estimates=[], motion_compensated=False,
                                   map_aligned=True, map_source_frame=clouds[0][2],
                                   T_body_map=matrix.tolist()))
            if len(paired) < 6:
                raise ValueError("Need >=6 decoded camera frames for static-map calibration")
            if len({(p["image"].shape, p["camera_frame"]) for p in paired}) != 1:
                raise ValueError("Camera resolution or frame changes within window")
            # Require a constant mounting transform independently of map localization.
            resolve_tf(edges, map_body_frame, paired[0]["camera_frame"])
            matching = [i for i in infos if info_topic is not None or i.header.frame_id == paired[0]["camera_frame"]]
            return paired, edges, matching[-1] if matching else None, camera, lidar
        clouds.sort()
        times = [c[0] for c in clouds]
        paired = []
        for ts, logged, bgr, frame in cameras:
            if deskew:
                nearby = [c for c in clouds if c[0] <= ts+tolerance and scan_ends.get(c[1], -np.inf) >= ts-tolerance]
                if nearby:
                    if len({c[2] for c in nearby}) != 1:
                        raise ValueError("LiDAR frame changes inside an exposure window")
                    paired.append(dict(ts=ts, recording_seconds=(logged-summary.statistics.message_start_time)*1e-9,
                                       image=bgr, camera_frame=frame, lidar_frame=nearby[0][2],
                                       scans=nearby, dt=0.))
                continue
            i = bisect_left(times, ts)
            options = [j for j in (i-1, i) if 0 <= j < len(clouds)]
            j = min(options, key=lambda x: abs(times[x] - ts))
            if abs(times[j] - ts) <= tolerance:
                paired.append(dict(ts=ts, recording_seconds=(logged-summary.statistics.message_start_time)*1e-9,
                                   image=bgr, camera_frame=frame, lidar_frame=clouds[j][2],
                                   cloud_log=clouds[j][1], dt=times[j]-ts))
        if len(paired) < 6:
            raise ValueError(f"Only {len(paired)} synchronized pairs (need >=6). Check sensor clocks, window and --max-dt.")
        wanted = ({c[1] for p in paired for c in p["scans"]} if deskew else {p["cloud_log"] for p in paired})
        decoded = {}
        file.seek(0)
        for schema, channel, msg in make_reader(file).iter_messages(topics=[lidar], start_time=t0, end_time=end):
            if msg.log_time in wanted:
                decoded[msg.log_time] = points(decoder.decode(schema, channel, msg), with_intensity, deskew)
        for p in paired:
            if deskew:
                try:
                    source = p["lidar_frame"]
                    at_image = resolve_tf_at(edges, tf_history, articulated_reference, optical_frame or p["camera_frame"], p["ts"])
                    lidar_at_image = resolve_tf_at(edges, tf_history, source, articulated_reference, p["ts"])
                    aligned = []
                    max_dt = 0.
                    for scan_ts, logged, _ in p.pop("scans"):
                        xyz, offsets = decoded[logged]
                        dt = (scan_ts-p["ts"]) + offsets.astype(float)*1e-9
                        keep = np.abs(dt) <= tolerance
                        xyz, dt = xyz[keep], dt[keep]
                        bins = np.floor(dt/.002).astype(int)
                        for slot in np.unique(bins):
                            mask = bins == slot
                            relative_times = dt[mask]
                            mid = (relative_times.min()+relative_times.max())*.5
                            pose = resolve_tf_at(edges, tf_history, source, articulated_reference, p["ts"]+mid)
                            transform = at_image @ pose
                            aligned.append(xyz[mask] @ transform[:3,:3].T + transform[:3,3])
                            max_dt = max(max_dt, np.abs(relative_times).max())
                    if not aligned:
                        continue
                    p["points"] = np.concatenate(aligned)
                    mount = at_image @ lidar_at_image
                    p.update(scan_points=(p["points"]-mount[:3,3]) @ mount[:3,:3], scan_to_camera=mount.tolist(),
                             source_frame=source, lidar_frame=optical_frame or p["camera_frame"], dt=max_dt,
                             motion_compensated=True, motion_estimates=[], deskewed=True)
                except PoseCoverageError:
                    continue
                continue
            cloud = decoded[p.pop("cloud_log")]
            if with_intensity:
                p["points"], p["intensity"] = cloud
            else:
                p["points"] = cloud
            if articulated_reference:
                source = p["lidar_frame"]
                scan_pose = resolve_tf_at(edges, tf_history, source, articulated_reference, p["ts"]+p["dt"])
                camera_pose = resolve_tf_at(edges, tf_history, articulated_reference, optical_frame or p["camera_frame"], p["ts"])
                alignment = camera_pose @ scan_pose
                p["scan_points"] = p["points"]
                p["points"] = p["points"] @ alignment[:3,:3].T + alignment[:3,3]
                p.update(lidar_frame=optical_frame or p["camera_frame"], source_frame=source,
                         scan_to_camera=alignment.tolist(), motion_compensated=True, motion_estimates=[])
                continue
            motion = []
            corrections = []
            for key, history in tf_history.items():
                if len(edges[key]) < 2:
                    continue
                try:
                    offset = resolve_tf(edges, p["lidar_frame"], key[1])
                except ValueError:
                    continue
                ordered = sorted(history, key=lambda item: item[0])
                if motion_compensate:
                    at_image = interpolate_pose(ordered,p["ts"]) @ offset
                    at_cloud = interpolate_pose(ordered,p["ts"]+p["dt"]) @ offset
                    p["T_body_reference"] = np.linalg.inv(at_image)
                    corrections.append(np.linalg.inv(at_image) @ at_cloud)
                ts_values = [item[0] for item in ordered]
                idx = bisect_left(ts_values, p["ts"])
                if idx == 0 or idx >= len(ordered):
                    continue
                ta, A = ordered[idx-1]; tb, B = ordered[idx]
                if tb-ta <= 0 or tb-ta > .25:
                    continue
                omega = np.linalg.norm(Rotation.from_matrix(A[:3,:3].T @ B[:3,:3]).as_rotvec())/(tb-ta)
                velocity = np.linalg.norm(B[:3,3]-A[:3,3])/(tb-ta) + omega*np.linalg.norm(offset[:3,3])
                motion.append(dict(edge=list(key),translation_mps=float(velocity),rotation_radps=float(omega)))
            p["motion_estimates"] = motion
            p["motion_compensated"] = False
            if motion_compensate:
                if len(corrections) != 1:
                    raise ValueError("Motion compensation requires exactly one moving TF ancestor with complete time coverage")
                correction = corrections[0]
                # Carry the cloud-frame origin through translation. Angular range
                # discontinuities are defined at acquisition, before synchronization.
                p["scan_origin"] = correction[:3, 3].copy()
                p["points"] = p["points"] @ correction[:3,:3].T + correction[:3,3]
                p["motion_compensated"] = True
        if deskew:
            paired = [p for p in paired if p.get("deskewed")]
            if len(paired)<6:
                raise ValueError("Too few exposures with timed Livox returns")
        if len({p["image"].shape for p in paired}) != 1:
            raise ValueError("Camera resolution changes within window")
        if len({(p["camera_frame"], p["lidar_frame"]) for p in paired}) != 1:
            raise ValueError("Sensor frame IDs change within window")
        matching = [i for i in infos if info_topic is not None or i.header.frame_id == paired[0]["camera_frame"]]
        return paired, edges, matching[-1] if matching else None, camera, lidar
