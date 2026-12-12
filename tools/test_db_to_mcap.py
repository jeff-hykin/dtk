import json
import sqlite3
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from mcap.reader import make_reader
from rosbags.typesys import Stores, get_typestore

SCRIPT = Path(__file__).with_name("db_to_mcap.py")
LCM_STRING_FINGERPRINT = b"\x21\xbf\x37\x09\x9b\x9d\x5e\x15"
OCCUPANCY_GRID_FINGERPRINT = b"\xe7\xdf\xd1\x79\xcd\xfc\x3b\x65"
INTERACTIVE_MARKER_UPDATE_FINGERPRINT = b"\xe4\x98\x19\x0e\x02\x76\xd9\x3d"
TYPESTORE = get_typestore(Stores.ROS2_HUMBLE)


def pack_lcm_str(text):
    raw = text.encode("utf-8")
    return struct.pack(">I", len(raw) + 1) + raw + b"\x00"


def encode_lcm_string(text):
    return LCM_STRING_FINGERPRINT + pack_lcm_str(text)


def decode_lcm_string(blob):
    assert blob[:8] == LCM_STRING_FINGERPRINT and blob[-1] == 0
    (length,) = struct.unpack_from(">I", blob, 8)
    assert len(blob) == 12 + length
    return blob[12:-1].decode("utf-8")


def encode_lcm_header(sec, nsec, frame_id):
    return struct.pack(">Iii", 0, sec, nsec) + pack_lcm_str(frame_id)


def encode_lcm_occupancy_grid(frame_id):
    header = encode_lcm_header(20, 0, frame_id)
    origin = struct.pack(">7d", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    cells = bytes([0, 100, 0, 0])
    return (
        OCCUPANCY_GRID_FINGERPRINT
        + struct.pack(">i", len(cells))
        + header
        + struct.pack(">iifii", 20, 0, 0.05, 2, 2)
        + origin
        + cells
    )


def encode_lcm_named_locations(frame_id, name, pos):
    header = encode_lcm_header(20, 0, frame_id)
    pose = struct.pack(">7d", pos[0], pos[1], pos[2], 0.0, 0.0, 0.0, 1.0)
    return (
        INTERACTIVE_MARKER_UPDATE_FINGERPRINT
        + struct.pack(">iii", 0, 1, 0)
        + pack_lcm_str("map_builder")
        + struct.pack(">qB", 0, 1)
        + header
        + pose
        + pack_lcm_str(name)
    )


def write_raw_lcm_stream(connection, name, kind, rows):
    package, cls = kind.split(".")
    config = {
        "payload_module": f"dimos.msgs.{package}.{cls}.{cls}",
        "codec_id": "lcm",
        "eager_blobs": False,
        "page_size": 256,
        "blob_store": {"class": "dimos.memory2.blobstore.sqlite.SqliteBlobStore", "config": {"path": None}},
        "vector_store": {"class": "dimos.memory2.vectorstore.sqlite.SqliteVectorStore", "config": {"path": None}},
        "notifier": {"class": "dimos.memory2.notifier.subject.SubjectNotifier", "config": {}},
    }
    quoted = '"' + name.replace('"', '""') + '"'
    quoted_blob = '"' + f"{name}_blob".replace('"', '""') + '"'
    quoted_rtree = '"' + f"{name}_rtree".replace('"', '""') + '"'
    connection.execute("CREATE TABLE IF NOT EXISTS _streams (name TEXT PRIMARY KEY, config TEXT NOT NULL)")
    connection.execute("INSERT OR REPLACE INTO _streams (name, config) VALUES (?, ?)", (name, json.dumps(config)))
    connection.execute(
        f"CREATE TABLE {quoted} (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, value NUMERIC, "
        "pose_x REAL, pose_y REAL, pose_z REAL, pose_qx REAL, pose_qy REAL, pose_qz REAL, pose_qw REAL, "
        "tags BLOB DEFAULT (jsonb('{}')))"
    )
    connection.execute(f"CREATE TABLE {quoted_blob} (id INTEGER PRIMARY KEY, data BLOB NOT NULL)")
    connection.execute(f"CREATE VIRTUAL TABLE {quoted_rtree} USING rtree(id, x_min, x_max, y_min, y_max, z_min, z_max)")
    for ts, payload in rows:
        cursor = connection.execute(f"INSERT INTO {quoted} (ts) VALUES (?)", (ts,))
        connection.execute(f"INSERT INTO {quoted_blob} (id, data) VALUES (?, ?)", (cursor.lastrowid, payload))


class DbToMcapSavedMapTest(unittest.TestCase):
    def test_saved_map_streams_preserve_map_editor_lcm_schema_alongside_cdr(self):
        try:
            from dimos.memory2.store.sqlite import SqliteStore
        except ImportError:
            from dimos.memory.store.sqlite import SqliteStore
        from dimos.msgs.geometry_msgs.PoseStamped import PoseStamped
        from dimos.msgs.nav_msgs.Path import Path as DimosPath
        from dimos.msgs.sensor_msgs.PointCloud2 import PointCloud2

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "recording.db"
            mcap_path = Path(tmp) / "recording.mcap"

            with SqliteStore(path=str(db_path)) as store:
                pose = PoseStamped(
                    ts=10.25, frame_id="odom", position=[1.5, -2.0, 0.25], orientation=[0.0, 0.0, 0.0, 1.0]
                )
                store.stream("odom", PoseStamped).append(pose, ts=10.25)
                nav_path = DimosPath(ts=10.5, frame_id="world", poses=[pose])
                store.stream("planned_path", DimosPath).append(nav_path, ts=10.5)
                cloud_msg = PointCloud2.from_numpy(
                    np.array([[0.025, 1.975, 0.025], [1.025, 0.475, 0.525]], dtype=np.float32),
                    frame_id="map/v1",
                )
                map_path_msg = DimosPath(
                    ts=20.0,
                    frame_id="map/v1",
                    poses=[PoseStamped(ts=20.0, frame_id="map/v1", position=[0.0, 0.0, 0.0], orientation=[0.0, 0.0, 0.0, 1.0])],
                )
                raw_cloud = cloud_msg.lcm_encode()
                raw_path = map_path_msg.lcm_encode()

            v1_state = {
                "schema": "dimos.map_builder.v1",
                "savedAt": 20.0,
                "frame": "map/v1",
                "worldFrame": "world",
                "transform": {"translation": [1.0, 2.0, 0.0], "rotation": [0.0, 0.0, 0.70710678, 0.70710678]},
                "annotations": {
                    "points": [{"id": "point-1", "label": "Survey wall reference", "position": [0.025, 1.975, 0.025]}],
                    "boxes": [],
                    "planes": [],
                    "polygons": [],
                    "floors": [{"z": 0.0}],
                    "namedLocations": [],
                    "areas": [],
                    "views": [],
                },
                "voxelSize": 0.05,
                "floorStreams": ["map_v1_floor_0"],
                "build": None,
            }
            survey_state = {
                "schema": "dimos.map_builder.v1",
                "savedAt": 21.0,
                "frame": "map/survey_2",
                "worldFrame": "world",
                "transform": {"translation": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 0.0, 1.0]},
                "voxelSize": 0.05,
                "annotations": {"points": [], "boxes": [], "planes": [], "polygons": [], "floors": [], "views": []},
                "floorStreams": [],
                "build": None,
            }
            survey_blob = encode_lcm_string(json.dumps(survey_state))
            raw_grid = encode_lcm_occupancy_grid("map/v1")
            raw_places = encode_lcm_named_locations("map/v1", "dock", [3.0, 1.0, 0.0])

            connection = sqlite3.connect(str(db_path))
            try:
                write_raw_lcm_stream(connection, "map_v1_cloud", "sensor_msgs.PointCloud2", [(20.0, raw_cloud)])
                write_raw_lcm_stream(connection, "map_v1_voxels", "sensor_msgs.PointCloud2", [(20.0, raw_cloud)])
                write_raw_lcm_stream(connection, "map_v1_path", "nav_msgs.Path", [(20.0, raw_path)])
                write_raw_lcm_stream(
                    connection, "map_v1_annotations", "std_msgs.String", [(20.0, encode_lcm_string(json.dumps(v1_state)))]
                )
                write_raw_lcm_stream(connection, "map_v1_views", "std_msgs.String", [(20.0, encode_lcm_string("[]"))])
                write_raw_lcm_stream(connection, "map_v1_slice", "std_msgs.String", [(20.0, encode_lcm_string("null"))])
                write_raw_lcm_stream(connection, "map_v1_pipeline", "std_msgs.String", [(20.0, encode_lcm_string("{}"))])
                write_raw_lcm_stream(
                    connection, "map_v1_named_locations", "visualization_msgs.InteractiveMarkerUpdate", [(20.0, raw_places)]
                )
                write_raw_lcm_stream(connection, "map_v1_floor_0", "nav_msgs.OccupancyGrid", [(20.0, raw_grid)])
                write_raw_lcm_stream(connection, "map_v1_floor_1", "nav_msgs.OccupancyGrid", [])
                write_raw_lcm_stream(connection, "map_survey_2_annotations", "std_msgs.String", [(21.0, survey_blob)])
                write_raw_lcm_stream(
                    connection, "named_locations", "visualization_msgs.InteractiveMarkerUpdate", [(9.0, raw_places)]
                )
                connection.commit()
            finally:
                connection.close()

            proc = subprocess.run(
                [sys.executable, str(SCRIPT), str(db_path), "-o", str(mcap_path)],
                capture_output=True,
                text=True,
                check=True,
            )

            with mcap_path.open("rb") as handle:
                reader = make_reader(handle, validate_crcs=True)
                summary = reader.get_summary()
                by_topic = {ch.topic: ch for ch in summary.channels.values()}
                messages = {ch.topic: msg for _, ch, msg in reader.iter_messages()}

            self.assertIn("SKIPPED (no ROS mapping): map_v1_floor_1 (empty)", proc.stderr)
            self.assertNotIn("map_v1_annotations", proc.stderr)
            self.assertNotIn("map/v1/floor_1", by_topic)

            self.assertEqual(by_topic["/odom"].message_encoding, "cdr")
            self.assertEqual(summary.schemas[by_topic["/odom"].schema_id].name, "geometry_msgs/msg/PoseStamped")
            decoded_odom = TYPESTORE.deserialize_cdr(messages["/odom"].data, "geometry_msgs/msg/PoseStamped")
            self.assertEqual((decoded_odom.pose.position.x, decoded_odom.pose.position.y), (1.5, -2.0))

            self.assertEqual(by_topic["/planned_path"].message_encoding, "cdr")
            self.assertEqual(summary.schemas[by_topic["/planned_path"].schema_id].name, "nav_msgs/msg/Path")

            expected_lcm = {
                "map/v1/cloud": ("sensor_msgs.PointCloud2", raw_cloud),
                "map/v1/voxels": ("sensor_msgs.PointCloud2", raw_cloud),
                "map/v1/path": ("nav_msgs.Path", raw_path),
                "map/v1/views": ("std_msgs.String", encode_lcm_string("[]")),
                "map/v1/slice": ("std_msgs.String", encode_lcm_string("null")),
                "map/v1/pipeline": ("std_msgs.String", encode_lcm_string("{}")),
                "map/v1/named_locations": ("visualization_msgs.InteractiveMarkerUpdate", raw_places),
                "map/v1/floor_0": ("nav_msgs.OccupancyGrid", raw_grid),
                "map/survey_2/annotations": ("std_msgs.String", survey_blob),
                "/named_locations": ("visualization_msgs.InteractiveMarkerUpdate", raw_places),
            }
            for topic, (lcm_type, raw_bytes) in expected_lcm.items():
                self.assertIn(topic, by_topic, topic)
                channel = by_topic[topic]
                pkg, cls = lcm_type.split(".")
                self.assertEqual(channel.schema_id, 0)
                self.assertEqual(channel.message_encoding, "lcm")
                self.assertEqual(
                    channel.metadata,
                    {"lcm_type": lcm_type, "dimos.payload_type": f"dimos.msgs.{pkg}.{cls}.{cls}"},
                )
                self.assertEqual(messages[topic].data, raw_bytes)

            ann_ch = by_topic["map/v1/annotations"]
            self.assertEqual(ann_ch.schema_id, 0)
            self.assertEqual(ann_ch.message_encoding, "lcm")
            restored_v1 = json.loads(decode_lcm_string(messages["map/v1/annotations"].data))
            self.assertEqual(restored_v1["floorStreams"], ["map/v1/floor_0"])
            self.assertEqual(restored_v1["transform"], v1_state["transform"])
            self.assertEqual(restored_v1["annotations"]["points"], v1_state["annotations"]["points"])


if __name__ == "__main__":
    unittest.main()
