#!/usr/bin/env python3
"""Rename or delete topics in an .mcap without copying it.

A recording that is tens of gigabytes cannot be fixed by writing a corrected copy
next to it -- there is no room, and the copy costs an hour. But an mcap is a list
of self-contained chunks plus a summary at the end that says where they are, and
nothing in the data section refers to an offset after itself. So a topic can be
renamed or removed by rewriting only the chunks that mention it, putting the
rewritten chunks where the old summary was, blanking the space the originals
occupied, and writing a fresh summary that points at the new locations.

The blanked space is filled with one record carrying a private opcode (0x80).
Readers must skip opcodes they do not recognise, so a linear walk steps straight
over it; an indexed reader never looks there at all. `--reclaim` then punches a
hole through it so the filesystem gives the blocks back -- without that the file
keeps its original size and the space is simply dead.

Renaming touches only the chunks holding a channel record for the topic, though
finding them reads every chunk the topic has messages in. Deleting has to rewrite every chunk the
topic appears in, and those chunks come back smaller by whatever the topic was
costing.

Nothing here trusts that the result is right: a verification pass reads every
chunk back, checks the message count per channel against the new statistics, and
refuses to leave a file whose summary disagrees with its data.
"""

import argparse
import copy
import json
import fcntl
import os
import struct
import sys
import time
from pathlib import Path

MAGIC = b"\x89MCAP0\r\n"

OP_HEADER = 0x01
OP_FOOTER = 0x02
OP_SCHEMA = 0x03
OP_CHANNEL = 0x04
OP_MESSAGE = 0x05
OP_CHUNK = 0x06
OP_MESSAGE_INDEX = 0x07
OP_CHUNK_INDEX = 0x08
OP_ATTACHMENT = 0x09
OP_ATTACHMENT_INDEX = 0x0A
OP_STATISTICS = 0x0B
OP_METADATA = 0x0C
OP_METADATA_INDEX = 0x0D
OP_SUMMARY_OFFSET = 0x0E
OP_DATA_END = 0x0F
OP_FILLER = 0x80  # private range; readers skip what they do not know

# A record is an opcode and a length before anything else, so nothing shorter
# than this can be written into a gap.
RECORD_OVERHEAD = 9

# macOS and Linux spell hole punching differently; both are optional.
F_PUNCHHOLE = 99


class Reader:
    """Little-endian cursor over one record body."""

    def __init__(self, data, at=0):
        self.data = data
        self.at = at

    def u8(self):
        value = self.data[self.at]
        self.at += 1
        return value

    def u16(self):
        value = struct.unpack_from("<H", self.data, self.at)[0]
        self.at += 2
        return value

    def u32(self):
        value = struct.unpack_from("<I", self.data, self.at)[0]
        self.at += 4
        return value

    def u64(self):
        value = struct.unpack_from("<Q", self.data, self.at)[0]
        self.at += 8
        return value

    def text(self):
        length = self.u32()
        value = self.data[self.at:self.at + length].decode("utf-8")
        self.at += length
        return value

    def blob(self):
        length = self.u32()
        value = bytes(self.data[self.at:self.at + length])
        self.at += length
        return value


def put_text(out, value):
    raw = value.encode("utf-8")
    out.extend(struct.pack("<I", len(raw)))
    out.extend(raw)


def record(opcode, body):
    return struct.pack("<BQ", opcode, len(body)) + bytes(body)


def filler(length):
    """A skippable record that occupies exactly `length` bytes."""
    if length == 0:
        return b""
    if length < RECORD_OVERHEAD:
        raise ValueError(f"cannot fill {length} bytes; a record needs {RECORD_OVERHEAD}")
    return struct.pack("<BQ", OP_FILLER, length - RECORD_OVERHEAD) + b"\0" * (length - RECORD_OVERHEAD)


# ---------------------------------------------------------------- codecs

def decompress(compression, data, uncompressed_size):
    if compression == "":
        return data
    if compression == "zstd":
        import zstandard
        return zstandard.ZstdDecompressor().decompress(data, max_output_size=uncompressed_size)
    if compression == "lz4":
        import lz4.frame
        return lz4.frame.decompress(data)
    raise SystemExit(f"unsupported chunk compression {compression!r}")


def compress(compression, data):
    if compression == "":
        return data
    if compression == "zstd":
        import zstandard
        return zstandard.ZstdCompressor(level=3).compress(data)
    if compression == "lz4":
        import lz4.frame
        return lz4.frame.compress(data)
    raise SystemExit(f"unsupported chunk compression {compression!r}")


# ---------------------------------------------------------------- records

class Channel:
    __slots__ = ("id", "schema_id", "topic", "message_encoding", "metadata")

    def __init__(self, id, schema_id, topic, message_encoding, metadata):
        self.id = id
        self.schema_id = schema_id
        self.topic = topic
        self.message_encoding = message_encoding
        self.metadata = metadata

    @staticmethod
    def parse(body):
        r = Reader(body)
        id, schema_id = r.u16(), r.u16()
        topic, encoding = r.text(), r.text()
        pairs_length = r.u32()
        stop = r.at + pairs_length
        metadata = []
        while r.at < stop:
            metadata.append((r.text(), r.text()))
        return Channel(id, schema_id, topic, encoding, metadata)

    def encode(self):
        out = bytearray(struct.pack("<HH", self.id, self.schema_id))
        put_text(out, self.topic)
        put_text(out, self.message_encoding)
        pairs = bytearray()
        for key, value in self.metadata:
            put_text(pairs, key)
            put_text(pairs, value)
        out.extend(struct.pack("<I", len(pairs)))
        out.extend(pairs)
        return record(OP_CHANNEL, out)


def parse_chunk(body):
    r = Reader(body)
    start, end, uncompressed_size = r.u64(), r.u64(), r.u64()
    crc = r.u32()
    compression = r.text()
    records_length = r.u64()
    payload = body[r.at:r.at + records_length]
    return start, end, uncompressed_size, crc, compression, payload


def encode_chunk(start, end, uncompressed, compression):
    import zlib
    payload = compress(compression, uncompressed)
    out = bytearray(struct.pack("<QQQI", start, end, len(uncompressed), zlib.crc32(uncompressed)))
    put_text(out, compression)
    out.extend(struct.pack("<Q", len(payload)))
    out.extend(payload)
    return record(OP_CHUNK, out)


def parse_chunk_index(body):
    r = Reader(body)
    index = {
        "message_start_time": r.u64(),
        "message_end_time": r.u64(),
        "chunk_start_offset": r.u64(),
        "chunk_length": r.u64(),
    }
    offsets_length = r.u32()
    stop = r.at + offsets_length
    channels = []
    while r.at < stop:
        channels.append((r.u16(), r.u64()))
    index["message_index_offsets"] = channels
    index["message_index_length"] = r.u64()
    index["compression"] = r.text()
    index["compressed_size"] = r.u64()
    index["uncompressed_size"] = r.u64()
    return index


def encode_chunk_index(index):
    out = bytearray(struct.pack(
        "<QQQQ", index["message_start_time"], index["message_end_time"],
        index["chunk_start_offset"], index["chunk_length"]))
    offsets = bytearray()
    for channel_id, offset in index["message_index_offsets"]:
        offsets.extend(struct.pack("<HQ", channel_id, offset))
    out.extend(struct.pack("<I", len(offsets)))
    out.extend(offsets)
    out.extend(struct.pack("<Q", index["message_index_length"]))
    put_text(out, index["compression"])
    out.extend(struct.pack("<QQ", index["compressed_size"], index["uncompressed_size"]))
    return record(OP_CHUNK_INDEX, out)


def encode_message_index(channel_id, entries):
    body = bytearray(struct.pack("<H", channel_id))
    packed = bytearray()
    for log_time, offset in entries:
        packed.extend(struct.pack("<QQ", log_time, offset))
    body.extend(struct.pack("<I", len(packed)))
    body.extend(packed)
    return record(OP_MESSAGE_INDEX, body)


def parse_statistics(body):
    r = Reader(body)
    stats = {
        "message_count": r.u64(),
        "schema_count": r.u16(),
        "channel_count": r.u32(),
        "attachment_count": r.u32(),
        "metadata_count": r.u32(),
        "chunk_count": r.u32(),
        "message_start_time": r.u64(),
        "message_end_time": r.u64(),
    }
    counts_length = r.u32()
    stop = r.at + counts_length
    counts = {}
    while r.at < stop:
        channel_id, count = r.u16(), r.u64()
        counts[channel_id] = count
    stats["channel_message_counts"] = counts
    return stats


def encode_statistics(stats):
    out = bytearray(struct.pack(
        "<QHIIIIQQ", stats["message_count"], stats["schema_count"], stats["channel_count"],
        stats["attachment_count"], stats["metadata_count"], stats["chunk_count"],
        stats["message_start_time"], stats["message_end_time"]))
    counts = bytearray()
    for channel_id, count in sorted(stats["channel_message_counts"].items()):
        counts.extend(struct.pack("<HQ", channel_id, count))
    out.extend(struct.pack("<I", len(counts)))
    out.extend(counts)
    return record(OP_STATISTICS, out)


# ---------------------------------------------------------------- the file

class Mcap:
    """The parts of a finished mcap this tool needs: where every chunk sits and
    what the summary says about it. Read from the index, so opening a 60 GB file
    costs a few reads rather than a pass."""

    def __init__(self, path):
        self.path = path
        self.file = open(path, "r+b")
        self.size = self.file.seek(0, os.SEEK_END)
        if self.size < 8 + 29 + 8 or self.read_at(0, 8) != MAGIC:
            raise SystemExit(f"{path}: not an mcap")
        if self.read_at(self.size - 8, 8) != MAGIC:
            raise SystemExit(f"{path}: no closing magic -- run mcap_recover first")
        footer = self.read_at(self.size - 8 - 29, 29)
        if footer[0] != OP_FOOTER:
            raise SystemExit(f"{path}: footer is not where the spec puts it")
        self.summary_start, self.summary_offset_start, _ = struct.unpack("<QQI", footer[9:29])
        if self.summary_start == 0:
            raise SystemExit(f"{path}: has no summary section; nothing to edit against")
        # New chunks go where the data section ended, which means over the top of
        # its DataEnd record -- leaving that one in place would put records after
        # the marker that says there are none.
        self.data_end_offset = self.summary_start - (RECORD_OVERHEAD + 4)
        if self.read_at(self.data_end_offset, 1)[0] != OP_DATA_END:
            raise SystemExit(f"{path}: no DataEnd record before the summary")
        self.header = self.read_at(8, 9)
        header_length = struct.unpack("<Q", self.header[1:9])[0]
        self.header_record = self.read_at(8, 9 + header_length)
        self._read_summary()

    def read_at(self, offset, length):
        self.file.seek(offset)
        return self.file.read(length)

    def _read_summary(self):
        end = self.summary_offset_start or (self.size - 8 - 29)
        blob = self.read_at(self.summary_start, end - self.summary_start)
        self.schemas = {}
        self.schema_records = {}
        self.channels = {}
        self.chunk_indexes = []
        self.statistics = None
        self.other_summary = []
        at = 0
        while at + RECORD_OVERHEAD <= len(blob):
            opcode = blob[at]
            length = struct.unpack_from("<Q", blob, at + 1)[0]
            body = blob[at + RECORD_OVERHEAD:at + RECORD_OVERHEAD + length]
            if opcode == OP_SCHEMA:
                r = Reader(body)
                schema_id = r.u16()
                self.schemas[schema_id] = r.text()
                self.schema_records[schema_id] = record(OP_SCHEMA, body)
            elif opcode == OP_CHANNEL:
                channel = Channel.parse(body)
                self.channels[channel.id] = channel
            elif opcode == OP_CHUNK_INDEX:
                self.chunk_indexes.append(parse_chunk_index(body))
            elif opcode == OP_STATISTICS:
                self.statistics = parse_statistics(body)
            elif opcode in (OP_ATTACHMENT_INDEX, OP_METADATA_INDEX):
                self.other_summary.append(record(opcode, body))
            at += RECORD_OVERHEAD + length
        self.chunk_indexes.sort(key=lambda index: index["chunk_start_offset"])

    def chunk_span(self, index):
        """Bytes the chunk and the message indexes that belong to it occupy."""
        return index["chunk_length"] + index["message_index_length"]

    def read_chunk(self, index):
        raw = self.read_at(index["chunk_start_offset"], index["chunk_length"])
        opcode, length = struct.unpack_from("<BQ", raw, 0)
        if opcode != OP_CHUNK:
            raise SystemExit(f"chunk index points at a {hex(opcode)} record, not a chunk")
        start, end, uncompressed_size, _, compression, payload = parse_chunk(
            raw[RECORD_OVERHEAD:RECORD_OVERHEAD + length])
        return start, end, compression, decompress(compression, payload, uncompressed_size)


def walk_chunk(blob):
    """Yield (opcode, body) for every record inside a decompressed chunk."""
    at = 0
    while at + RECORD_OVERHEAD <= len(blob):
        opcode = blob[at]
        length = struct.unpack_from("<Q", blob, at + 1)[0]
        yield opcode, blob[at + RECORD_OVERHEAD:at + RECORD_OVERHEAD + length]
        at += RECORD_OVERHEAD + length


BLOCK = 4096


def other_readers(path):
    """Processes holding this file open, ourselves excluded. An edit here moves
    chunks and rebuilds the summary with no lock and no way for a reader to
    notice, so a viewer that is up while this runs can read a torn file."""
    import subprocess
    try:
        listing = subprocess.run(["lsof", "--", str(path)], capture_output=True, text=True,
                                 timeout=20).stdout.splitlines()
    except (OSError, subprocess.SubprocessError):
        return []
    mine = str(os.getpid())
    holders = []
    for line in listing[1:]:
        fields = line.split()
        if len(fields) >= 2 and fields[1] != mine:
            holders.append(f"{fields[0]} (pid {fields[1]})")
    return sorted(set(holders))


def punch_hole(file, offset, length):
    """Give the blocks back to the filesystem. Only whole blocks can be released,
    so the range is trimmed inwards to block boundaries and a region smaller than a
    block frees nothing. Best effort throughout: a filesystem that cannot do it
    leaves the bytes in place, which costs space and nothing else."""
    start = (offset + BLOCK - 1) // BLOCK * BLOCK
    stop = (offset + length) // BLOCK * BLOCK
    offset, length = start, stop - start
    if length <= 0:
        return 0
    try:
        if sys.platform == "darwin":
            # struct fpunchhole_t { uint32 flags; uint32 reserved; off_t offset; off_t length; }
            argument = struct.pack("<IIqq", 0, 0, offset, length)
            fcntl.fcntl(file.fileno(), F_PUNCHHOLE, argument)
            return length
        if hasattr(os, "posix_fallocate"):
            import ctypes
            libc = ctypes.CDLL("libc.so.6", use_errno=True)
            FALLOC_FL_PUNCH_HOLE, FALLOC_FL_KEEP_SIZE = 0x02, 0x01
            if libc.fallocate(file.fileno(), FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE,
                              ctypes.c_long(offset), ctypes.c_long(length)) == 0:
                return length
    except OSError:
        return 0
    return 0


# ------------------------------------------------- moving a pose to a new frame

def compose(left, right):
    """left * right, both (x, y, z, qx, qy, qz, qw)."""
    lx, ly, lz, a, b, c, d = left
    rx, ry, rz, e, f, g, h = right
    tx, ty, tz = rotate((a, b, c, d), (rx, ry, rz))
    return (lx + tx, ly + ty, lz + tz,
            d * e + a * h + b * g - c * f,
            d * f - a * g + b * h + c * e,
            d * g + a * f - b * e + c * h,
            d * h - a * e - b * f - c * g)


def rotate(quaternion, vector):
    a, b, c, d = quaternion
    x, y, z = vector
    return ((1 - 2 * (b * b + c * c)) * x + 2 * (a * b - c * d) * y + 2 * (a * c + b * d) * z,
            2 * (a * b + c * d) * x + (1 - 2 * (a * a + c * c)) * y + 2 * (b * c - a * d) * z,
            2 * (a * c - b * d) * x + 2 * (b * c + a * d) * y + (1 - 2 * (a * a + b * b)) * z)


def unrotate(quaternion, vector):
    a, b, c, d = quaternion
    return rotate((-a, -b, -c, d), vector)


class CdrCursor:
    """Walks a ROS 2 CDR body far enough to find the fields worth changing.
    Alignment is counted from the start of the body, after the 4-byte
    encapsulation header -- counting it from byte 0 makes every float past the
    first string decode as a denormal, which reads exactly like a corrupt writer."""

    def __init__(self, data):
        self.data = data
        self.at = 4

    def align(self, width):
        self.at += (-(self.at - 4)) % width

    def skip(self, count):
        self.at += count

    def text(self):
        self.align(4)
        length = struct.unpack_from("<I", self.data, self.at)[0]
        start = self.at + 4
        self.at = start + length
        return bytes(self.data[start:start + max(0, length - 1)]).decode("utf-8")

    def doubles(self, count):
        self.align(8)
        at = self.at
        self.at += 8 * count
        return at, struct.unpack_from("<" + "d" * count, self.data, at)

    def u32(self):
        self.align(4)
        value = struct.unpack_from("<I", self.data, self.at)[0]
        self.at += 4
        return value


def repose_tf_message(data, corrections):
    """Multiply named edges of a tf2_msgs/TFMessage. Same length out as in: only
    float64s change, so the message can go straight back where it came from.

    Each edge carries a list of (side, pose) applied in the order given. The side
    matters and is not a matter of taste: a mount that was measured wrong is an
    error on the CHILD side and composes on the right, while a world frame whose
    idea of up is wrong -- gravity-align picking the wrong initial attitude -- is
    an error on the PARENT side and composes on the left. Using one for the other
    lands the correction in the wrong place by the whole angle involved."""
    out = bytearray(data)
    cursor = CdrCursor(out)
    for _ in range(cursor.u32()):
        cursor.align(4)
        cursor.skip(8)  # stamp
        parent = cursor.text()
        child = cursor.text()
        at, values = cursor.doubles(7)
        for side, correction in corrections.get((parent, child), ()):
            values = compose(correction, values) if side == "pre" else compose(values, correction)
        struct.pack_into("<7d", out, at, *values)
    return bytes(out)


def drop_tf_edges(data, edges):
    """Remove named edges from a tf2_msgs/TFMessage, re-encoding what is left.

    This is how a frame with two parents gets down to one. Appending cannot
    remove, so a static edge published by the recorder and then superseded by a
    urdf leaves the file publishing both for ever, with nothing saying which is
    meant -- a consumer's tf tree then slerps between two answers.

    Unlike `repose_tf_message` this changes the message's length, which is fine:
    the chunk is rebuilt around it and every message index offset recomputed. A
    message left with no transforms at all is kept as an empty TFMessage rather
    than dropped, so the channel's message count -- which `verify` checks against
    the new summary -- does not move. The whole message is decoded and re-encoded
    rather than spliced, because CDR pads relative to the start of the body and
    removing one transform shifts the alignment of every later one."""
    kept = []
    removed = 0
    for stamp, parent, child, pose in read_tf_message(data):
        if (parent, child) in edges:
            removed += 1
        else:
            kept.append((stamp, parent, child, pose))
    if not removed:
        return bytes(data), 0
    return encode_tf_message(data[:4], kept), removed


def read_tf_message(data):
    """(stamp, parent, child, pose) for every transform in a tf2_msgs/TFMessage."""
    cursor = CdrCursor(data)
    transforms = []
    for _ in range(cursor.u32()):
        cursor.align(4)
        stamp = struct.unpack_from("<iI", cursor.data, cursor.at)
        cursor.skip(8)
        parent = cursor.text()
        child = cursor.text()
        _, pose = cursor.doubles(7)
        transforms.append((stamp, parent, child, pose))
    return transforms


def encode_tf_message(encapsulation, transforms):
    """Rebuild a tf2_msgs/TFMessage. CDR pads relative to the start of the body,
    so anything that changes a length has to re-encode from here rather than
    splice: one shorter frame name shifts the alignment of every later field."""
    out = bytearray(encapsulation)   # offsets align past the encapsulation header

    def align(width):
        while (len(out) - 4) % width:
            out.append(0)

    out.extend(struct.pack("<I", len(transforms)))
    for (sec, nsec), parent, child, pose in transforms:
        align(4)
        out.extend(struct.pack("<iI", sec, nsec))
        for text in (parent, child):
            raw = text.encode("utf-8") + b"\0"
            align(4)
            out.extend(struct.pack("<I", len(raw)))
            out.extend(raw)
        align(8)
        out.extend(struct.pack("<7d", *pose))
    return bytes(out)


STATIC_REPUBLISH_NS = 450_000_000


def add_tf_edges(data, log_time, plan, state):
    """Append edges to a tf2_msgs/TFMessage.

    A dynamic edge goes on every message, so it arrives at whatever rate the
    recording already publishes tf at rather than at one this invented. A static
    edge rides along about every 0.45 s, because dimos does not read tf_static
    yet and something has to keep it alive on /tf."""
    adding = list(plan["dynamic"])
    if plan["static"] and (log_time - state["last_static"]) >= STATIC_REPUBLISH_NS:
        adding.extend(plan["static"])
        state["last_static"] = log_time
    if not adding:
        return bytes(data), 0
    stamp = (log_time // 1_000_000_000, log_time % 1_000_000_000)
    transforms = read_tf_message(data)
    for edge in adding:
        transforms.append((stamp, edge["parent"], edge["child"], edge["pose"]))
    return encode_tf_message(data[:4], transforms), len(adding)


def tf_edges_from_json(text):
    """The json `dtk data tf add` passes through: one edge or a list of them."""
    parsed = json.loads(text)
    if isinstance(parsed, dict):
        parsed = [parsed]
    edges = []
    for each in parsed:
        if not each.get("parent") or not each.get("child"):
            sys.exit("every tf edge needs a parent and a child")

        def triple(value, fallback):
            if value is None:
                return list(fallback)
            if isinstance(value, dict):
                keys = ("x", "y", "z", "w")[:len(fallback)]
                return [float(value.get(key, fallback[at])) for at, key in enumerate(keys)]
            return [float(value[at]) if at < len(value) else fallback[at]
                    for at in range(len(fallback))]

        edges.append({
            "parent": str(each["parent"]),
            "child": str(each["child"]),
            "pose": tuple(triple(each.get("translation"), (0.0, 0.0, 0.0))
                          + triple(each.get("rotation"), (0.0, 0.0, 0.0, 1.0))),
            "static": each.get("static") is True,
        })
    return edges


def renamed_frame(name, plan):
    """One frame name under a rename plan: the explicit map first, then the
    namespace prefix unless this frame was excepted from it. A frame named by
    --rename-tf-frame is not also prefixed -- the new name is taken as final."""
    if name in plan["map"]:
        return plan["map"][name]
    if plan["prefix"] and name not in plan["skip"]:
        return plan["prefix"] + name
    return name


def rename_tf_frames(data, plan):
    """Rename frames on a tf2_msgs/TFMessage. The message is re-encoded because
    a name of a different length moves every field after it."""
    transforms = read_tf_message(data)
    renamed = []
    changed = 0
    for stamp, parent, child, pose in transforms:
        new_parent = renamed_frame(parent, plan)
        new_child = renamed_frame(child, plan)
        if new_parent != parent or new_child != child:
            changed += 1
        renamed.append((stamp, new_parent, new_child, pose))
    if not changed:
        return bytes(data), 0
    return encode_tf_message(data[:4], renamed), changed


def repose_odometry(data, corrections):
    """Multiply a nav_msgs/Odometry pose, each correction on the side it is given.

    The twist is expressed in the CHILD frame, which is why the two sides treat it
    differently: a right-multiplication moves that child frame and so rotates the
    velocities with it -- leaving them alone would put the rig's speed along the old
    axes -- while a left-multiplication rotates the parent (world) frame and leaves
    the child frame, and therefore the twist, exactly where it was."""
    out = bytearray(data)
    cursor = CdrCursor(out)
    cursor.skip(8)   # header.stamp
    cursor.text()    # header.frame_id
    cursor.text()    # child_frame_id
    at, pose = cursor.doubles(7)
    cursor.doubles(36)                      # pose covariance
    twist_at, twist = cursor.doubles(6)
    for side, correction in corrections:
        if side == "pre":
            pose = compose(correction, pose)
        else:
            pose = compose(pose, correction)
            turn = correction[3:]
            twist = (*unrotate(turn, twist[:3]), *unrotate(turn, twist[3:]))
    struct.pack_into("<7d", out, at, *pose)
    struct.pack_into("<6d", out, twist_at, *twist)
    return bytes(out)


# ---------------------------------------------------------------- the edit

def rewrite_chunk(blob, renames, deleted_ids, tf_corrections=None, odom_corrections=None,
                  tf_drops=None, tf_frame_renames=None, tf_additions=None,
                  tf_add_states=None, prepend_channels=()):
    """Return the chunk's records with deleted channels and their messages gone
    and renamed channels renamed, plus the per-channel message index entries the
    new layout needs, plus how many tf edges were dropped. Offsets in a message
    index are relative to the start of the decompressed chunk, so they have to be
    recomputed here, not adjusted."""
    out = bytearray()
    for channel in prepend_channels:
        out.extend(channel.encode())
    entries = {}
    dropped = 0
    for opcode, body in walk_chunk(blob):
        if opcode == OP_CHANNEL:
            channel = Channel.parse(body)
            if channel.id in deleted_ids:
                continue
            if channel.topic in renames:
                channel.topic = renames[channel.topic]
                out.extend(channel.encode())
                continue
        elif opcode == OP_MESSAGE:
            channel_id, _, log_time = struct.unpack_from("<HIQ", body, 0)
            if channel_id in deleted_ids:
                continue
            entries.setdefault(channel_id, []).append((log_time, len(out)))
            if tf_drops and channel_id in tf_drops:
                payload, gone = drop_tf_edges(body[22:], tf_drops[channel_id])
                body = body[:22] + payload
                dropped += gone
            if tf_frame_renames and channel_id in tf_frame_renames:
                payload, _ = rename_tf_frames(body[22:], tf_frame_renames[channel_id])
                body = body[:22] + payload
            if tf_additions and channel_id in tf_additions:
                payload, _ = add_tf_edges(body[22:], log_time, tf_additions[channel_id],
                                          tf_add_states[channel_id])
                body = body[:22] + payload
            if tf_corrections and channel_id in tf_corrections:
                body = body[:22] + repose_tf_message(body[22:], tf_corrections[channel_id])
            elif odom_corrections and channel_id in odom_corrections:
                body = body[:22] + repose_odometry(body[22:], odom_corrections[channel_id])
        out.extend(record(opcode, body))
    return out, entries, dropped


def pose_argument(text, what):
    head, numbers = text.rsplit(":", 1)
    values = tuple(float(v) for v in numbers.split(","))
    if len(values) != 7:
        sys.exit(f"--{what} wants 7 numbers (x,y,z,qx,qy,qz,qw), got {len(values)}")
    return head, values


def plan_edit(mcap, renames, deletes):
    by_topic = {channel.topic: channel for channel in mcap.channels.values()}
    # OLD gone but NEW present: an earlier run renamed the summary but left a chunk behind
    finishing = {old for old, new in renames.items() if old not in by_topic and new in by_topic}
    for old in renames:
        if old not in by_topic and old not in finishing:
            raise SystemExit(f"no topic named {old!r} in this file")
    for old, new in renames.items():
        if new in by_topic and by_topic[new].topic not in renames and old not in finishing:
            raise SystemExit(f"{new!r} is already a topic in this file")
    for topic in deletes:
        if topic not in by_topic:
            raise SystemExit(f"no topic named {topic!r} in this file")
    deleted_ids = {by_topic[topic].id for topic in deletes}
    renamed_ids = {by_topic[renames[topic] if topic in finishing else topic].id for topic in renames}

    # Deleting has to touch every chunk the topic has messages in; the chunk index
    # says which those are without reading a byte of payload.
    touched = {position for position, index in enumerate(mcap.chunk_indexes)
               if {channel_id for channel_id, _ in index["message_index_offsets"]} & deleted_ids}

    # every chunk with the channel is looked in: lite_record's appends declare it again
    looking_for = set(renamed_ids)
    for position, index in enumerate(mcap.chunk_indexes):
        present = {channel_id for channel_id, _ in index["message_index_offsets"]}
        if not present & renamed_ids:
            continue
        _, _, _, blob = mcap.read_chunk(index)
        declared = {Channel.parse(body).id for opcode, body in walk_chunk(blob)
                    if opcode == OP_CHANNEL}
        if declared & renamed_ids:
            touched.add(position)
            looking_for -= declared
    # Some writers (lite_record, and files cut from them) declare channels at the top
    # level, outside every chunk. Such a record cannot grow in place, so it is blanked
    # and the renamed record goes at the head of the first chunk with the channel's
    # messages, which is rewritten anyway.
    top_level = {}  # channel id -> (offset, length) of its record outside the chunks
    if looking_for:
        for start, length in free_regions(mcap):
            at, end = start, start + length
            while at < end:
                head = mcap.read_at(at, RECORD_OVERHEAD)
                if len(head) < RECORD_OVERHEAD:
                    break
                opcode, size = head[0], struct.unpack_from("<Q", head, 1)[0]
                if opcode == OP_CHANNEL:
                    channel = Channel.parse(mcap.read_at(at + RECORD_OVERHEAD, size))
                    if channel.id in looking_for:
                        top_level[channel.id] = (at, RECORD_OVERHEAD + size)
                at += RECORD_OVERHEAD + size
    prepend = {}  # chunk position -> channel ids whose record goes at its head
    for channel_id in list(looking_for):
        if channel_id not in top_level:
            continue
        first = next((position for position, index in enumerate(mcap.chunk_indexes)
                      if channel_id in {cid for cid, _ in index["message_index_offsets"]}), None)
        if first is None:
            continue
        prepend.setdefault(first, []).append(channel_id)
        touched.add(first)
        looking_for.discard(channel_id)
    if looking_for:
        names = ", ".join(sorted(mcap.channels[cid].topic for cid in looking_for))
        raise SystemExit(f"could not find the channel record for {names}; refusing to guess")
    blanks = [top_level[cid] for ids in prepend.values() for cid in ids]
    return deleted_ids, sorted(touched), prepend, blanks


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--rename", action="append", default=[], metavar="OLD=NEW",
                        help="rename a topic (repeatable)")
    parser.add_argument("--delete", action="append", default=[], metavar="TOPIC",
                        help="remove a topic and every message on it (repeatable)")
    parser.add_argument("--post-mul-tf-edge", action="append", default=[],
                        metavar="PARENT:CHILD:X,Y,Z,QX,QY,QZ,QW",
                        help="right-multiply this transform, wherever it appears on a "
                             "tf2_msgs/TFMessage (repeatable). This is how a moving edge follows a "
                             "corrected static one: a pose solved against a sensor stays true, but "
                             "the frame it is reported in has moved")
    parser.add_argument("--drop-tf-edge", action="append", default=[], metavar="PARENT:CHILD",
                        help="remove this edge wherever it is published on a tf2_msgs/TFMessage "
                             "(repeatable). Use it when a frame ended up with two parents: "
                             "appending cannot remove, so a recorder edge superseded by a urdf "
                             "keeps being published alongside the new one")
    parser.add_argument("--pre-mul-tf-edge", action="append", default=[],
                        metavar="PARENT:CHILD:X,Y,Z,QX,QY,QZ,QW",
                        help="LEFT-multiply this transform, wherever it appears on a "
                             "tf2_msgs/TFMessage (repeatable). This is the other side from "
                             "--post-mul-tf-edge, and the difference is which end is wrong: a "
                             "mis-measured mount is an error on the child and composes on the "
                             "right, while an odom frame whose idea of up is wrong -- Point-LIO's "
                             "gravity-align settling on the wrong initial attitude -- is an error "
                             "on the parent and composes on the left")
    parser.add_argument("--rename-tf-frame", action="append", default=[], metavar="OLD=NEW",
                        help="rename a tf frame wherever it appears on a tf2_msgs/TFMessage, on "
                             "either side of an edge (repeatable). This changes tf only: a topic "
                             "whose own header names the old frame is listed as a warning rather "
                             "than rewritten, because a frame name of a different length shifts "
                             "the CDR alignment of every field after it and that cannot be "
                             "re-encoded without knowing the message type")
    parser.add_argument("--namespace-tf", metavar="PREFIX",
                        help="prefix every tf frame name with this, except the ones named by "
                             "--except-tf-frame. Running it twice prefixes twice; there is no way "
                             "to tell an already-prefixed name from one that starts that way")
    parser.add_argument("--except-tf-frame", action="append", default=[], metavar="FRAME",
                        help="leave this frame alone when --namespace-tf prefixes the rest "
                             "(repeatable)")
    parser.add_argument("--post-mul-odom", action="append", default=[],
                        metavar="TOPIC:X,Y,Z,QX,QY,QZ,QW",
                        help="right-multiply the pose on a nav_msgs/Odometry topic by the same "
                             "correction, rotating its twist with it (repeatable)")
    parser.add_argument("--pre-mul-odom", action="append", default=[],
                        metavar="TOPIC:X,Y,Z,QX,QY,QZ,QW",
                        help="left-multiply the pose on a nav_msgs/Odometry topic (repeatable). "
                             "The twist is NOT rotated: it is expressed in the child frame, which "
                             "a parent-side correction does not move")
    parser.add_argument("--add-tf", metavar="JSON",
                        help="add tf edges, given as one json object or a list of them: "
                             "{parent, child, translation, rotation, static}. A dynamic edge is "
                             "appended to every tf message already in the file, so it arrives at "
                             "the rate tf is already published at. A static edge additionally "
                             "goes on /tf_static, and is republished on /tf about every 0.45 s "
                             "because dimos does not read tf_static yet")
    parser.add_argument("--copy-topic-from", metavar="OTHER.mcap:TOPIC", action="append", default=[],
                        help="append every message on this topic, from another mcap, into this "
                             "one. Nothing already here moves: the new chunks land where the old "
                             "summary started and a fresh summary is written past them, so it "
                             "costs the size of what is copied rather than the size of the file "
                             "it lands in. The channel and schema are renumbered on the way in. "
                             "Repeatable: several topics are copied one after another and the "
                             "file is verified once at the end. Runs on its own, after any other "
                             "change")
    parser.add_argument("--cut-at", type=float, metavar="SECONDS",
                        help="cut the recording in two at this many seconds past its first "
                             "message and write the pieces named by --head and --tail. The "
                             "source is not touched. Chunks are moved whole, so the cut lands on "
                             "the first chunk boundary at or after the time asked for, and a "
                             "channel whose only messages are on the other side (a camera_info, "
                             "published once at startup) has its last one carried over")
    parser.add_argument("--head", type=Path, metavar="PATH",
                        help="where to write everything before the cut")
    parser.add_argument("--tail", type=Path, metavar="PATH",
                        help="where to write everything from the cut onwards")
    parser.add_argument("--compact", action="store_true",
                        help="close the holes an earlier edit left: copy the live chunks into a "
                             "fresh dense file and rename it over this one. Nothing is decoded, "
                             "only relocated, but it is a full sequential copy and needs room "
                             "for both files. Runs on its own, after any other change")
    parser.add_argument("--reclaim", action="store_true",
                        help="punch a hole through the space the old chunks occupied so the "
                             "filesystem gives it back. Without this the file keeps its size")
    parser.add_argument("--dry-run", action="store_true",
                        help="say what would change and touch nothing")
    parser.add_argument("--force", action="store_true",
                        help="edit even though another process has the file open. It will read a "
                             "torn file while this runs")
    arguments = parser.parse_args()

    renames = {}
    for pair in arguments.rename:
        if "=" not in pair:
            sys.exit(f"--rename wants OLD=NEW, got {pair!r}")
        old, new = pair.split("=", 1)
        renames[old] = new
    deletes = set(arguments.delete)
    if arguments.cut_at is None and (arguments.head or arguments.tail):
        sys.exit("--head/--tail need --cut-at")
    if arguments.cut_at is not None:
        if not (arguments.head or arguments.tail):
            sys.exit("--cut-at needs --head, --tail, or both")
        if renames or deletes or arguments.post_mul_tf_edge or arguments.post_mul_odom \
                or arguments.pre_mul_tf_edge or arguments.pre_mul_odom \
                or arguments.drop_tf_edge or arguments.rename_tf_frame \
                or arguments.namespace_tf or arguments.add_tf or arguments.compact:
            sys.exit("--cut-at writes new files; run it on its own, then edit the pieces")
        mcap = Mcap(arguments.recording)
        split(mcap, arguments.recording, arguments.cut_at, arguments.head, arguments.tail)
        return
    if arguments.copy_topic_from:
        for each in arguments.copy_topic_from:
            if ":" not in each:
                sys.exit(f"--copy-topic-from wants OTHER.mcap:TOPIC, got {each!r}")
        holders = other_readers(arguments.recording)
        if holders and not arguments.force and not arguments.dry_run:
            sys.exit(f"{', '.join(holders)} has this file open; stop it, or pass --force")
        # Verifying reads every chunk of the file, which on tens of gigabytes costs far
        # more than the copy itself, so a batch is verified once, after its last copy.
        for number, each in enumerate(arguments.copy_topic_from, start=1):
            other, topic = each.rsplit(":", 1)
            mcap = Mcap(arguments.recording)
            print(f"{arguments.recording.name}: {mcap.size:,} bytes, {len(mcap.chunk_indexes)} chunks, "
                  f"{len(mcap.channels)} channels")
            last = number == len(arguments.copy_topic_from)
            copy_topic_in(mcap, other, topic, arguments.dry_run, verify_after=last)
        return

    if not (renames or deletes or arguments.post_mul_tf_edge or arguments.post_mul_odom
            or arguments.pre_mul_tf_edge or arguments.pre_mul_odom
            or arguments.drop_tf_edge or arguments.rename_tf_frame or arguments.namespace_tf
            or arguments.add_tf or arguments.compact):
        sys.exit("nothing to do: pass --rename, --delete, --drop-tf-edge, --rename-tf-frame, "
                 "--namespace-tf, --post-mul-tf-edge, --pre-mul-tf-edge, --post-mul-odom, "
                 "--pre-mul-odom, --add-tf, --copy-topic-from, --compact or --cut-at")
    if renames.keys() & deletes:
        sys.exit("a topic cannot be both renamed and deleted")

    mcap = Mcap(arguments.recording)

    # A tf correction applies to an edge wherever it is published, so it is keyed by
    # every TFMessage channel; an odometry correction names one topic.
    tf_corrections = {}
    for side, texts in (("post", arguments.post_mul_tf_edge), ("pre", arguments.pre_mul_tf_edge)):
        for text in texts:
            edge, pose = pose_argument(text, f"{side}-mul-tf-edge")
            if edge.count(":") != 1:
                sys.exit(f"--{side}-mul-tf-edge wants PARENT:CHILD:..., got {text!r}")
            parent, child = edge.split(":")
            for channel in mcap.channels.values():
                if mcap.schemas.get(channel.schema_id) == "tf2_msgs/msg/TFMessage":
                    per_edge = tf_corrections.setdefault(channel.id, {})
                    per_edge.setdefault((parent, child), []).append((side, pose))
    # Dropping an edge is keyed the same way a correction is: the edge is gone
    # wherever it is published, not just on one topic.
    tf_drops = {}
    for text in arguments.drop_tf_edge:
        if text.count(":") != 1:
            sys.exit(f"--drop-tf-edge wants PARENT:CHILD, got {text!r}")
        parent, child = text.split(":")
        for channel in mcap.channels.values():
            if mcap.schemas.get(channel.schema_id) == "tf2_msgs/msg/TFMessage":
                tf_drops.setdefault(channel.id, set()).add((parent, child))
    # Renaming a frame is keyed like a drop: the frame is renamed wherever it is
    # published, on either side of an edge, on every TFMessage topic there is.
    frame_map = {}
    for pair in arguments.rename_tf_frame:
        if "=" not in pair:
            sys.exit(f"--rename-tf-frame wants OLD=NEW, got {pair!r}")
        old_frame, new_frame = pair.split("=", 1)
        frame_map[old_frame] = new_frame
    tf_frame_renames = {}
    if frame_map or arguments.namespace_tf:
        plan = {"map": frame_map, "prefix": arguments.namespace_tf,
                "skip": set(arguments.except_tf_frame)}
        for channel in mcap.channels.values():
            if mcap.schemas.get(channel.schema_id) == "tf2_msgs/msg/TFMessage":
                tf_frame_renames[channel.id] = plan
        if not tf_frame_renames:
            sys.exit("no tf2_msgs/msg/TFMessage topic in this file")

    # Added edges are keyed per TFMessage channel, like a drop or a rename, and
    # carry a little state so the 0.45 s spacing survives crossing a chunk.
    tf_additions = {}
    tf_add_states = {}
    added_edges = []
    static_channel = None
    if arguments.add_tf:
        added_edges = tf_edges_from_json(arguments.add_tf)
        plan = {
            "dynamic": [each for each in added_edges if not each["static"]],
            "static": [each for each in added_edges if each["static"]],
        }
        for channel in mcap.channels.values():
            if mcap.schemas.get(channel.schema_id) != "tf2_msgs/msg/TFMessage":
                continue
            if channel.topic.endswith("_static"):
                static_channel = channel
                continue
            tf_additions[channel.id] = plan
            tf_add_states[channel.id] = {"last_static": -(1 << 62)}
        # Static edges only need somewhere to go: an existing /tf_static will do even
        # in a file with no dynamic tf (a camera-only recording has just the static tree).
        if not tf_additions and (plan["dynamic"] or static_channel is None):
            sys.exit("no dynamic tf2_msgs/msg/TFMessage topic in this file to add to")

    odom_corrections = {}
    for side, texts in (("post", arguments.post_mul_odom), ("pre", arguments.pre_mul_odom)):
        for text in texts:
            topic, pose = pose_argument(text, f"{side}-mul-odom")
            matches = [c for c in mcap.channels.values() if c.topic == topic]
            if not matches:
                sys.exit(f"no topic named {topic!r} in this file")
            odom_corrections.setdefault(matches[0].id, []).append((side, pose))

    if arguments.compact and not (renames or deletes or arguments.post_mul_tf_edge
                                  or arguments.post_mul_odom or arguments.pre_mul_tf_edge
                                  or arguments.pre_mul_odom or arguments.drop_tf_edge
                                  or arguments.rename_tf_frame or arguments.namespace_tf
                                  or arguments.add_tf):
        print(f"{arguments.recording.name}: {mcap.size:,} bytes, {len(mcap.chunk_indexes)} chunks, "
              f"{len(mcap.channels)} channels")
        free = free_regions(mcap)
        print(f"  {len(free)} gap(s), {sum(length for _, length in free):,} bytes, would be closed")
        if arguments.dry_run:
            print("dry run: nothing written")
            return
        holders = other_readers(arguments.recording)
        if holders and not arguments.force:
            sys.exit(f"{', '.join(holders)} has this file open; stop it, or pass --force")
        compact(mcap, arguments.recording)
        verify(arguments.recording)
        return

    deleted_ids, touched, prepend, blanks = plan_edit(mcap, renames, deletes)
    reposed = (set(tf_corrections) | set(odom_corrections) | set(tf_drops)
               | set(tf_frame_renames) | set(tf_additions))
    if reposed:
        touched = sorted(set(touched) | {
            position for position, index in enumerate(mcap.chunk_indexes)
            if {channel_id for channel_id, _ in index["message_index_offsets"]} & reposed})

    print(f"{arguments.recording.name}: {mcap.size:,} bytes, {len(mcap.chunk_indexes)} chunks, "
          f"{len(mcap.channels)} channels")
    for old, new in renames.items():
        print(f"  rename {old} -> {new}")
    for topic in sorted(deletes):
        channel = next(c for c in mcap.channels.values() if c.topic == topic)
        count = (mcap.statistics or {}).get("channel_message_counts", {}).get(channel.id, 0)
        print(f"  delete {topic} ({count:,} messages)")
    for text in arguments.drop_tf_edge:
        print(f"  drop tf edge {text}")
    for old_frame, new_frame in frame_map.items():
        print(f"  rename tf frame {old_frame} -> {new_frame}")
    if arguments.namespace_tf:
        skipped = ", ".join(sorted(arguments.except_tf_frame)) or "nothing"
        print(f"  prefix every tf frame with {arguments.namespace_tf!r}, except {skipped}")
    for edge in added_edges:
        kind = "static" if edge["static"] else "dynamic"
        print(f"  add {kind} tf edge {edge['parent']} -> {edge['child']}")
    for text in arguments.post_mul_tf_edge:
        print(f"  move tf edge {text.rsplit(':', 1)[0]} (right)")
    for text in arguments.pre_mul_tf_edge:
        print(f"  move tf edge {text.rsplit(':', 1)[0]} (left)")
    for text in arguments.post_mul_odom:
        print(f"  move odometry on {text.rsplit(':', 1)[0]} (right)")
    for text in arguments.pre_mul_odom:
        print(f"  move odometry on {text.rsplit(':', 1)[0]} (left)")
    print(f"  {len(touched)} of {len(mcap.chunk_indexes)} chunks have to be rewritten")
    if arguments.dry_run:
        print("dry run: nothing written")
        return
    holders = other_readers(arguments.recording)
    if holders and not arguments.force:
        sys.exit(f"{', '.join(holders)} has this file open. Chunks move and the summary is rebuilt "
                 f"with no lock, so that reader would see a torn file. Stop it, or pass --force")

    started = time.monotonic()
    write_at = mcap.data_end_offset  # the old DataEnd and summary are dead from here on
    new_indexes = {}
    freed = []
    rewritten_bytes = 0
    dropped_edges = 0
    for position in touched:
        index = mcap.chunk_indexes[position]
        start, end, compression, blob = mcap.read_chunk(index)
        heads = []
        for channel_id in prepend.get(position, []):
            channel = copy.copy(mcap.channels[channel_id])
            channel.topic = renames.get(channel.topic, channel.topic)
            heads.append(channel)
        records, entries, gone = rewrite_chunk(
            blob, renames, deleted_ids, tf_corrections, odom_corrections, tf_drops,
            tf_frame_renames, tf_additions, tf_add_states, prepend_channels=heads)
        dropped_edges += gone
        if not entries:
            # Every message in this chunk belonged to a deleted topic. Keeping the
            # empty chunk leaves a chunk index with no message indexes but the
            # original non-zero times, and @mcap/core -- Foxglove's own reader --
            # refuses the whole file on that ("Encountered a chunk index without
            # message indexes and non-zero start and end times"), while this
            # tool's own verifier still says the summary and data agree. So the
            # chunk goes rather than being written out holding nothing.
            new_indexes[position] = None
            freed.append((index["chunk_start_offset"], mcap.chunk_span(index)))
            print(f"  chunk {position}: {index['chunk_length']:,} -> dropped, it is now empty",
                  flush=True)
            continue
        chunk = encode_chunk(start, end, bytes(records), compression)
        message_indexes = bytearray()
        offsets = []
        for channel_id in sorted(entries):
            offsets.append((channel_id, len(message_indexes)))
            message_indexes.extend(encode_message_index(channel_id, entries[channel_id]))
        fresh = dict(index)
        fresh["chunk_start_offset"] = write_at
        fresh["chunk_length"] = len(chunk)
        fresh["message_index_offsets"] = [(cid, write_at + len(chunk) + at) for cid, at in offsets]
        fresh["message_index_length"] = len(message_indexes)
        fresh["uncompressed_size"] = len(records)
        # compressed_size is the chunk's payload length: past the two times, the
        # uncompressed size, the crc and the compression name.
        fresh["compressed_size"] = struct.unpack_from(
            "<Q", chunk, RECORD_OVERHEAD + 8 + 8 + 8 + 4 + 4 + len(compression))[0]
        # read_chunk moved the cursor to wherever the source chunk lives, so the
        # write position has to be re-established every time round.
        mcap.file.seek(write_at)
        mcap.file.write(chunk)
        mcap.file.write(message_indexes)
        write_at += len(chunk) + len(message_indexes)
        rewritten_bytes += len(chunk)
        new_indexes[position] = fresh
        freed.append((index["chunk_start_offset"], mcap.chunk_span(index)))
        print(f"  chunk {position}: {index['chunk_length']:,} -> {len(chunk):,} bytes", flush=True)

    indexes = [new_indexes.get(position, index) for position, index in enumerate(mcap.chunk_indexes)]
    indexes = [index for index in indexes if index is not None]
    static_edges = [each for each in added_edges if each["static"]]
    if static_edges:
        sibling = mcap.channels[next(iter(tf_additions))] if tf_additions else static_channel
        write_at = append_static_tf(mcap, write_at, indexes, static_edges, static_channel, sibling)
    _write_tail(mcap, write_at, indexes, renames, deleted_ids)

    # Only now that the summary points somewhere else is it safe to blank the old
    # chunks: until this moment the file was still readable through them.
    reclaimed = 0
    for offset, length in [*freed, *blanks]:
        mcap.file.seek(offset)
        mcap.file.write(filler(length))
        if arguments.reclaim:
            reclaimed += punch_hole(mcap.file, offset + RECORD_OVERHEAD, length - RECORD_OVERHEAD)
    mcap.file.flush()
    os.fsync(mcap.file.fileno())
    mcap.file.close()

    if arguments.drop_tf_edge:
        # Zero here means the edge was never published, which is worth saying
        # plainly: the file is unchanged and the name was probably a typo.
        print(f"dropped {dropped_edges:,} transform(s) naming "
              f"{', '.join(arguments.drop_tf_edge)}")
    if tf_frame_renames:
        print("note: only tf was renamed. A message whose own header names an old frame still "
              "names it, so check the tree afterwards")
    print(f"rewrote {len(touched)} chunk(s), {rewritten_bytes:,} bytes; "
          f"{'reclaimed {:,} bytes'.format(reclaimed) if arguments.reclaim else 'old chunks blanked (pass --reclaim to free the space)'}; "
          f"{time.monotonic() - started:.0f}s")
    verify(arguments.recording)
    if arguments.compact:
        compact(Mcap(arguments.recording), arguments.recording)
        verify(arguments.recording)


def compact(mcap, path):
    """Copy the live chunks into a fresh dense file and rename it over the old one.

    An edit leaves the space its old chunks occupied behind as filler, and
    `--reclaim` turns that filler into holes. Both are invisible to a reader, but
    the file keeps its original length, so `ls -l` reports more than `du` and a
    copy made by anything that does not understand holes (`cp`, `scp`) writes the
    zeros out for real. This closes them, at the cost of a full sequential copy.

    The chunks are moved byte for byte -- nothing is decompressed, re-encoded or
    re-indexed, only relocated -- so it is disk-speed, and the only thing that
    changes is where each chunk sits and the summary that says so."""
    gaps = free_regions(mcap)
    carried = carry_from_gaps(mcap, gaps, path)
    if not gaps:
        print("  nothing to compact: the data section is already dense")
        return

    temp = path.with_name(path.name + ".compacting")
    started = time.monotonic()
    with open(temp, "w+b") as out:
        out.write(MAGIC)
        out.write(mcap.header_record)
        # The schema and channel records that live in the data section ahead of the
        # chunks, kept in their original order. A summary-reading reader would find
        # them in the summary either way; a streaming one would not.
        for offset, length, opcode in carried:
            if opcode != OP_METADATA:
                copy_span(mcap.file, out, offset, length)
        indexes = []
        for index in sorted(mcap.chunk_indexes, key=lambda i: i["chunk_start_offset"]):
            fresh = dict(index)
            fresh["chunk_start_offset"] = out.tell()
            copy_span(mcap.file, out, index["chunk_start_offset"], index["chunk_length"])
            if index["message_index_length"]:
                # The message indexes sit after the chunk on every file seen so
                # far, but the offsets are the authority, so they are followed
                # rather than assumed.
                old_start = min(at for _, at in index["message_index_offsets"])
                new_start = out.tell()
                copy_span(mcap.file, out, old_start, index["message_index_length"])
                fresh["message_index_offsets"] = [
                    (cid, new_start + (at - old_start)) for cid, at in index["message_index_offsets"]]
            indexes.append(fresh)
        # Metadata after the chunks, in their original order, and the summary's
        # metadata index pointed at where each one now is.
        moved = {}
        for offset, length, opcode in carried:
            if opcode == OP_METADATA:
                moved[offset] = out.tell()
                copy_span(mcap.file, out, offset, length)
        mcap.other_summary = [repoint_metadata_index(raw, moved) for raw in mcap.other_summary]
        _write_tail(mcap, out.tell(), indexes, {}, set(), out=out)
        out.flush()
        os.fsync(out.fileno())
        written = out.tell()
    mcap.file.close()
    os.replace(temp, path)
    print(f"compacted {mcap.size:,} -> {written:,} bytes "
          f"({mcap.size - written:,} of holes and filler closed); {time.monotonic() - started:.0f}s")


def append_static_tf(mcap, write_at, indexes, edges, static_channel, sibling):
    """One /tf_static message carrying the static edges, as a new chunk.

    It reuses the dynamic tf channel's schema: /tf and /tf_static are the same
    message type, so there is nothing new to declare beyond the channel itself.
    CDR little-endian, which is what every ROS 2 writer emits."""
    channel = static_channel
    fresh_channel = channel is None
    if fresh_channel:
        channel = Channel(max(mcap.channels) + 1, sibling.schema_id, "/tf_static",
                          sibling.message_encoding, list(sibling.metadata))
        mcap.channels[channel.id] = channel

    log_time = (mcap.statistics or {}).get("message_start_time", 0)
    stamp = (log_time // 1_000_000_000, log_time % 1_000_000_000)
    payload = encode_tf_message(
        b"\x00\x01\x00\x00",
        [(stamp, edge["parent"], edge["child"], edge["pose"]) for edge in edges])

    records = bytearray()
    if fresh_channel:
        records.extend(channel.encode())
    offset = len(records)
    records.extend(record(OP_MESSAGE, struct.pack("<HIQQ", channel.id, 0, log_time, log_time)
                          + payload))

    compression = mcap.chunk_indexes[0]["compression"] if mcap.chunk_indexes else "zstd"
    chunk = encode_chunk(log_time, log_time, bytes(records), compression)
    index_bytes = encode_message_index(channel.id, [(log_time, offset)])
    indexes.append({
        "message_start_time": log_time,
        "message_end_time": log_time,
        "chunk_start_offset": write_at,
        "chunk_length": len(chunk),
        "message_index_offsets": [(channel.id, write_at + len(chunk))],
        "message_index_length": len(index_bytes),
        "compression": compression,
        "compressed_size": struct.unpack_from(
            "<Q", chunk, RECORD_OVERHEAD + 8 + 8 + 8 + 4 + 4 + len(compression))[0],
        "uncompressed_size": len(records),
    })
    mcap.file.seek(write_at)
    mcap.file.write(chunk)
    mcap.file.write(index_bytes)

    if mcap.statistics is not None:
        counts = mcap.statistics["channel_message_counts"]
        counts[channel.id] = counts.get(channel.id, 0) + 1
        mcap.statistics["chunk_count"] = mcap.statistics.get("chunk_count", 0) + 1
    print(f"  /tf_static: 1 message{' on a new channel' if fresh_channel else ''}")
    return write_at + len(chunk) + len(index_bytes)


# ---------------------------------------------------------------- copying a topic in

CHUNK_TARGET = 4 << 20


def copy_topic_in(mcap, source_path, topic, dry_run, verify_after=True):
    """Append every message on `topic` from another mcap into this one.

    Nothing already in the file moves. The new chunks go where the old summary
    started -- over the top of its DataEnd, exactly as an edit's rewritten chunks
    do -- and then a fresh summary is written past them, so the cost is the size
    of what is being copied rather than the size of the file it lands in.

    The channel and schema are renumbered on the way in: ids are per-file, and
    the source's are almost certainly already taken here."""
    source = Mcap(source_path)
    matches = [channel for channel in source.channels.values() if channel.topic == topic]
    if not matches:
        sys.exit(f"no topic named {topic!r} in {source_path}")
    origin = matches[0]
    if any(channel.topic == topic for channel in mcap.channels.values()):
        sys.exit(f"{topic!r} is already a topic in this file; --delete it first, then copy")

    count = (source.statistics or {}).get("channel_message_counts", {}).get(origin.id, 0)
    print(f"  copy {topic} from {Path(source_path).name} "
          f"({count:,} messages, {source.schemas.get(origin.schema_id, 'no schema')})")
    if dry_run:
        print("dry run: nothing written")
        return

    new_channel_id = max(mcap.channels, default=-1) + 1
    new_schema_id = 0
    if origin.schema_id:
        new_schema_id = max(mcap.schema_records, default=0) + 1
        body = source.schema_records[origin.schema_id][RECORD_OVERHEAD:]
        mcap.schema_records[new_schema_id] = record(
            OP_SCHEMA, struct.pack("<H", new_schema_id) + body[2:])
        mcap.schemas[new_schema_id] = source.schemas.get(origin.schema_id, "")
    channel = Channel(new_channel_id, new_schema_id, topic,
                      origin.message_encoding, list(origin.metadata))
    mcap.channels[new_channel_id] = channel

    # Whatever the file already uses, so one recording does not end up half zstd
    # and half uncompressed.
    compression = mcap.chunk_indexes[0]["compression"] if mcap.chunk_indexes else "zstd"

    write_at = mcap.data_end_offset
    indexes = list(mcap.chunk_indexes)
    # The schema and channel are declared once, at the head of the first new
    # chunk, which is where a reader walking the data section meets them.
    pending = bytearray()
    if new_schema_id:
        pending.extend(mcap.schema_records[new_schema_id])
    pending.extend(channel.encode())
    entries = []
    span = [None, None]
    copied = 0
    added_chunks = 0

    def flush():
        nonlocal write_at, pending, entries, span, added_chunks
        if not entries:
            return
        blob = bytes(pending)
        chunk = encode_chunk(span[0], span[1], blob, compression)
        index_bytes = encode_message_index(new_channel_id, entries)
        indexes.append({
            "message_start_time": span[0],
            "message_end_time": span[1],
            "chunk_start_offset": write_at,
            "chunk_length": len(chunk),
            "message_index_offsets": [(new_channel_id, write_at + len(chunk))],
            "message_index_length": len(index_bytes),
            "compression": compression,
            "compressed_size": struct.unpack_from(
                "<Q", chunk, RECORD_OVERHEAD + 8 + 8 + 8 + 4 + 4 + len(compression))[0],
            "uncompressed_size": len(blob),
        })
        mcap.file.seek(write_at)
        mcap.file.write(chunk)
        mcap.file.write(index_bytes)
        write_at += len(chunk) + len(index_bytes)
        added_chunks += 1
        pending = bytearray()
        entries = []
        span = [None, None]

    for index in source.chunk_indexes:
        if origin.id not in {channel_id for channel_id, _ in index["message_index_offsets"]}:
            continue
        _, _, _, blob = source.read_chunk(index)
        for opcode, body in walk_chunk(blob):
            if opcode != OP_MESSAGE:
                continue
            channel_id, _, log_time = struct.unpack_from("<HIQ", body, 0)
            if channel_id != origin.id:
                continue
            entries.append((log_time, len(pending)))
            pending.extend(record(OP_MESSAGE, struct.pack("<H", new_channel_id) + body[2:]))
            span[0] = log_time if span[0] is None else min(span[0], log_time)
            span[1] = log_time if span[1] is None else max(span[1], log_time)
            copied += 1
            if len(pending) >= CHUNK_TARGET:
                flush()
        if len(pending) >= CHUNK_TARGET:
            flush()
    flush()

    if copied == 0:
        sys.exit(f"{topic!r} has no messages in {source_path}; nothing copied")

    if mcap.statistics is not None:
        stats = mcap.statistics
        stats["channel_message_counts"][new_channel_id] = copied
        stats["chunk_count"] = stats.get("chunk_count", 0) + added_chunks
        earliest = min(each["message_start_time"] for each in indexes)
        latest = max(each["message_end_time"] for each in indexes)
        stats["message_start_time"] = earliest
        stats["message_end_time"] = latest

    _write_tail(mcap, write_at, indexes, {}, set())
    mcap.file.flush()
    os.fsync(mcap.file.fileno())
    mcap.file.close()
    print(f"copied {copied:,} message(s) into {added_chunks} new chunk(s)")
    if verify_after:
        verify(mcap.path)


# ---------------------------------------------------------------- cutting in two

def split_chunks(mcap, cut):
    """The chunks either side of a cut, by the time their first message carries.
    A chunk is never divided, so the cut lands on the first chunk boundary at or
    after the time asked for -- about a megabyte of slack on a file written at any
    normal rate. Every chunk ends up on exactly one side, so the two parts hold
    every message between them and none twice."""
    head, tail = [], []
    for index in sorted(mcap.chunk_indexes, key=lambda i: i["chunk_start_offset"]):
        (tail if index["message_start_time"] >= cut else head).append(index)
    return head, tail


def channels_in(indexes):
    return {channel_id for index in indexes for channel_id, _ in index["message_index_offsets"]}


def carried_over(mcap, keep, drop):
    """The last message before the window on every channel the window never
    mentions. A camera_info is published once, at startup, so a cut anywhere past
    the first second hands someone a tail file with no intrinsics in it -- which
    reads as a recorder bug rather than as the cut it is. The chunk index says
    which chunks carry a channel, so this decompresses one chunk per missing
    channel rather than scanning what was dropped."""
    missing = channels_in(drop) - channels_in(keep)
    carried = {}
    for channel_id in sorted(missing):
        holders = [index for index in drop
                   if channel_id in {cid for cid, _ in index["message_index_offsets"]}]
        last = max(holders, key=lambda index: index["message_end_time"])
        _, _, _, blob = mcap.read_chunk(last)
        latest = None
        for opcode, body in walk_chunk(blob):
            if opcode != OP_MESSAGE:
                continue
            found, _, stamp = struct.unpack_from("<HIQ", body, 0)
            if found == channel_id and (latest is None or stamp >= latest[0]):
                latest = (stamp, body)
        if latest is not None:
            carried[channel_id] = latest
    return carried


def write_prelude(out, carried, compression):
    """One chunk holding the carried-over messages, at the front of the new file.
    Their original log times are kept -- restamping them would put a lie in the
    file to make its start time tidier."""
    body = bytearray()
    entries = {}
    for channel_id, (stamp, message) in sorted(carried.items()):
        entries[channel_id] = [(stamp, len(body))]
        body.extend(record(OP_MESSAGE, message))
    stamps = [stamp for stamp, _ in carried.values()]
    chunk = encode_chunk(min(stamps), max(stamps), bytes(body), compression)
    chunk_at = out.tell()
    out.write(chunk)

    message_indexes = bytearray()
    offsets = []
    for channel_id in sorted(entries):
        offsets.append((channel_id, len(message_indexes)))
        message_indexes.extend(encode_message_index(channel_id, entries[channel_id]))
    index_at = out.tell()
    out.write(message_indexes)
    return {
        "message_start_time": min(stamps),
        "message_end_time": max(stamps),
        "chunk_start_offset": chunk_at,
        "chunk_length": len(chunk),
        "message_index_offsets": [(cid, index_at + at) for cid, at in offsets],
        "message_index_length": len(message_indexes),
        "compression": compression,
        "compressed_size": struct.unpack_from(
            "<Q", chunk, RECORD_OVERHEAD + 8 + 8 + 8 + 4 + 4 + len(compression))[0],
        "uncompressed_size": len(body),
    }


def count_message_index(blob):
    """Messages per channel, read out of the message index records that follow a
    chunk. Sixteen bytes per entry, so this is arithmetic rather than a scan of
    the chunk itself."""
    from collections import Counter
    counts = Counter()
    for opcode, body in walk_chunk(blob):
        if opcode == OP_MESSAGE_INDEX:
            channel_id, length = struct.unpack_from("<HI", body, 0)
            counts[channel_id] += length // 16
    return counts


def extract(mcap, keep, carried, path):
    """Write the kept chunks into a new file, byte for byte. Schemas and channels
    are repeated in the data section because the ones the source declared may sit
    inside a chunk that stayed behind, and a reader walking the file top to bottom
    would then meet a message on a channel it has never heard of."""
    from collections import Counter
    if mcap.other_summary:
        raise SystemExit("this file has attachments or metadata; their indexes would "
                         "point at the old offsets. Refusing to cut it")
    temp = path.with_name(path.name + ".writing")
    started = time.monotonic()
    with open(temp, "w+b") as out:
        out.write(MAGIC)
        out.write(mcap.header_record)
        for _, raw in sorted(mcap.schema_records.items()):
            out.write(raw)
        used = channels_in(keep) | set(carried)
        for channel_id, channel in sorted(mcap.channels.items()):
            if channel_id in used:
                out.write(channel.encode())

        indexes = []
        counts = Counter()
        if carried:
            compression = keep[0]["compression"] if keep else "zstd"
            indexes.append(write_prelude(out, carried, compression))
            counts.update({channel_id: 1 for channel_id in carried})
        for index in keep:
            fresh = dict(index)
            fresh["chunk_start_offset"] = out.tell()
            copy_span(mcap.file, out, index["chunk_start_offset"], index["chunk_length"])
            if index["message_index_length"]:
                old_start = min(at for _, at in index["message_index_offsets"])
                new_start = out.tell()
                blob = mcap.read_at(old_start, index["message_index_length"])
                counts.update(count_message_index(blob))
                out.write(blob)
                fresh["message_index_offsets"] = [
                    (cid, new_start + (at - old_start)) for cid, at in index["message_index_offsets"]]
            indexes.append(fresh)

        stats = dict(mcap.statistics or {"attachment_count": 0, "metadata_count": 0})
        stats["channel_message_counts"] = dict(counts)
        stats["chunk_count"] = len(indexes)
        stats["message_start_time"] = min(index["message_start_time"] for index in indexes)
        stats["message_end_time"] = max(index["message_end_time"] for index in indexes)
        _write_tail(mcap, out.tell(), indexes, {}, set(), out=out, statistics=stats)
        out.flush()
        os.fsync(out.fileno())
        written = out.tell()
    os.replace(temp, path)
    print(f"wrote {path.name}: {written:,} bytes, {len(indexes)} chunks, "
          f"{sum(counts.values()):,} messages; {time.monotonic() - started:.0f}s")
    return written, counts


def split(mcap, source, seconds, head_path, tail_path):
    """Cut the recording in two at `seconds` past its first message."""
    origin = min(index["message_start_time"] for index in mcap.chunk_indexes)
    finish = max(index["message_end_time"] for index in mcap.chunk_indexes)
    cut = origin + int(seconds * 1e9)
    head, tail = split_chunks(mcap, cut)
    if not head or not tail:
        sys.exit(f"a cut at {seconds}s leaves one side empty; the file spans "
                 f"{(finish - origin) / 1e9:.1f}s")
    landed = (tail[0]["message_start_time"] - origin) / 1e9
    head_bytes = sum(mcap.chunk_span(index) for index in head)
    tail_bytes = sum(mcap.chunk_span(index) for index in tail)
    print(f"{source.name}: {(finish - origin) / 1e9:.1f}s, cut at {seconds}s "
          f"(chunk boundary at {landed:.3f}s)")
    print(f"  head {len(head)} chunks, ~{head_bytes / 1e9:.2f} GB"
          f"{' -> ' + head_path.name if head_path else ' (not written)'}")
    print(f"  tail {len(tail)} chunks, ~{tail_bytes / 1e9:.2f} GB"
          f"{' -> ' + tail_path.name if tail_path else ' (not written)'}")
    for path, keep, drop in ((head_path, head, tail), (tail_path, tail, head)):
        if path is None:
            continue
        carried = carried_over(mcap, keep, drop)
        for channel_id in sorted(carried):
            print(f"  {path.name}: carrying over the last "
                  f"{mcap.channels[channel_id].topic} before the cut")
        extract(mcap, keep, carried, path)
        verify(path)


def free_regions(mcap):
    """The stretches of the data section no chunk index points at: filler left by
    an earlier edit, holes punched through it, or both."""
    spans = []
    for index in mcap.chunk_indexes:
        start = index["chunk_start_offset"]
        end = start + index["chunk_length"]
        for _, at in index["message_index_offsets"]:
            end = max(end, at)
        spans.append((start, max(end, start + mcap.chunk_span(index))))
    spans.sort()
    gaps = []
    at = 8 + len(mcap.header_record)
    for start, end in spans:
        if start > at:
            gaps.append((at, start - at))
        at = max(at, end)
    if mcap.data_end_offset > at:
        gaps.append((at, mcap.data_end_offset - at))
    return gaps


def carry_from_gaps(mcap, gaps, path):
    """The records inside the "free" regions that are NOT filler and must survive.

    `free_regions` calls every stretch no chunk index points at free, and that is
    not the same as unused: lite_record writes its schema and channel records at
    the top level, ahead of the first chunk. Normally the first chunk stays where
    it was and no gap ever reaches them -- but delete a topic that appears in every
    chunk and all of them are rewritten at the end of the file, which leaves the
    whole original data section, schemas included, looking free. `compact` copies
    only chunks and their message indexes, so without this it would drop them.

    Message indexes are skipped here because `compact` already re-copies each one
    beside its chunk. Metadata records are carried too -- dimos appends its stream
    registry as one -- and `compact` repoints their summary index at the new
    offsets; there can be several of one name, where the last one wins, so their
    order is kept. Anything else, an attachment, is refused rather than guessed at.

    Returns (offset, length, opcode) per record to carry, in file order.
    """
    carried = []
    for start, length in gaps:
        at, end = start, start + length
        while at < end:
            head = mcap.read_at(at, RECORD_OVERHEAD)
            if not head or len(head) < RECORD_OVERHEAD:
                raise SystemExit(f"{path.name}: the file ends inside the gap at {at:,}")
            opcode, size = head[0], struct.unpack_from("<Q", head, 1)[0]
            span = RECORD_OVERHEAD + size
            if at + span > end:
                raise SystemExit(
                    f"{path.name}: a {hex(opcode)} record at {at:,} runs past the gap it is in; "
                    f"refusing to guess")
            if opcode in (OP_SCHEMA, OP_CHANNEL, OP_METADATA):
                carried.append((at, span, opcode))
            elif opcode not in (OP_FILLER, OP_MESSAGE_INDEX):
                raise SystemExit(
                    f"{path.name}: {size:,} bytes at {at:,} are a {hex(opcode)} record, neither "
                    f"filler nor something compaction knows how to move; refusing to guess")
            at += span
    return carried


def repoint_metadata_index(raw, moved):
    """A MetadataIndex summary record with its offset moved; anything else unchanged."""
    if raw[0] != OP_METADATA_INDEX:
        return raw
    offset = struct.unpack_from("<Q", raw, RECORD_OVERHEAD)[0]
    if offset not in moved:
        raise SystemExit(f"a metadata index points at {offset:,}, where compaction found no metadata record")
    return raw[:RECORD_OVERHEAD] + struct.pack("<Q", moved[offset]) + raw[RECORD_OVERHEAD + 8:]


def copy_span(source, destination, offset, length, block=8 << 20):
    source.seek(offset)
    while length:
        chunk = source.read(min(block, length))
        if not chunk:
            raise SystemExit(f"the file ends inside a chunk at {offset:,}")
        destination.write(chunk)
        length -= len(chunk)


def _write_tail(mcap, write_at, indexes, renames, deleted_ids, out=None, statistics=None):
    """DataEnd, a fresh summary describing the new layout, the summary offsets and
    the footer. Written in one go at the end of the rewritten chunks.

    `statistics` replaces the source file's, for a file that holds a different set
    of messages than the one it was cut from."""
    target = out or mcap.file
    target.seek(write_at)
    target.write(record(OP_DATA_END, struct.pack("<I", 0)))
    summary_start = target.tell()

    groups = []
    blob = bytearray()

    at = summary_start
    schema_start = at
    kept_schemas = {channel.schema_id for channel in mcap.channels.values()
                    if channel.id not in deleted_ids and channel.schema_id}
    for schema_id, raw in sorted(mcap.schema_records.items()):
        if schema_id in kept_schemas:
            blob.extend(raw)
    if len(blob):
        groups.append((OP_SCHEMA, schema_start, len(blob)))

    channel_start = summary_start + len(blob)
    channel_bytes = bytearray()
    for channel_id, channel in sorted(mcap.channels.items()):
        if channel_id in deleted_ids:
            continue
        if channel.topic in renames:
            channel.topic = renames[channel.topic]
        channel_bytes.extend(channel.encode())
    blob.extend(channel_bytes)
    if len(channel_bytes):
        groups.append((OP_CHANNEL, channel_start, len(channel_bytes)))

    index_start = summary_start + len(blob)
    index_bytes = bytearray()
    for index in indexes:
        index_bytes.extend(encode_chunk_index(index))
    blob.extend(index_bytes)
    if len(index_bytes):
        groups.append((OP_CHUNK_INDEX, index_start, len(index_bytes)))

    for raw in mcap.other_summary:
        blob.extend(raw)

    base = mcap.statistics if statistics is None else statistics
    if base is not None:
        stats = dict(base)
        counts = {cid: n for cid, n in stats["channel_message_counts"].items()
                  if cid not in deleted_ids}
        stats["channel_message_counts"] = counts
        stats["message_count"] = sum(counts.values())
        stats["channel_count"] = len(counts)
        stats["schema_count"] = len(kept_schemas)
        stats_start = summary_start + len(blob)
        raw = encode_statistics(stats)
        blob.extend(raw)
        groups.append((OP_STATISTICS, stats_start, len(raw)))

    target.write(blob)
    summary_offset_start = target.tell()
    offsets = bytearray()
    for opcode, start, length in groups:
        offsets.extend(record(OP_SUMMARY_OFFSET, struct.pack("<BQQ", opcode, start, length)))
    target.write(offsets)
    target.write(record(OP_FOOTER, struct.pack("<QQI", summary_start, summary_offset_start, 0)))
    target.write(MAGIC)
    target.truncate()


def verify(path):
    """Read the file back the way a consumer would and check it agrees with itself."""
    from collections import Counter
    mcap = Mcap(path)
    seen = Counter()
    topics = {channel.id: channel.topic for channel in mcap.channels.values()}
    for index in mcap.chunk_indexes:
        _, _, _, blob = mcap.read_chunk(index)
        for opcode, body in walk_chunk(blob):
            if opcode == OP_MESSAGE:
                seen[struct.unpack_from("<H", body, 0)[0]] += 1
            elif opcode == OP_CHANNEL:
                channel = Channel.parse(body)
                if topics.get(channel.id) != channel.topic:
                    raise SystemExit(
                        f"VERIFY FAILED: chunk says channel {channel.id} is {channel.topic!r}, "
                        f"summary says {topics.get(channel.id)!r}")
    stated = (mcap.statistics or {}).get("channel_message_counts", {})
    for channel_id, count in seen.items():
        if channel_id not in topics:
            raise SystemExit(f"VERIFY FAILED: messages remain for deleted channel {channel_id}")
        if stated.get(channel_id) != count:
            raise SystemExit(
                f"VERIFY FAILED: {topics[channel_id]} has {count} messages, statistics say "
                f"{stated.get(channel_id)}")
    for channel_id, count in stated.items():
        # a channel registered with zero messages was already empty before any edit
        # (a stream declared but never written); only a nonzero count is left over
        if channel_id not in seen and count:
            raise SystemExit(f"VERIFY FAILED: statistics count a channel with no messages left")
    mcap.file.close()
    print(f"verified: {sum(seen.values()):,} messages across {len(seen)} topics, "
          f"summary and data agree")


if __name__ == "__main__":
    main()
