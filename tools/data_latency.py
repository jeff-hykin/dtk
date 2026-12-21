"""How stale each stream of a dimos mcap recording was when it was published: publish time (the recording's log time)
minus the message's own timestamp (its `ts`, the time it describes). Per stream: count, rate, latency p50/p90/p99/max,
and the longest gap between messages. With --at T --span S, the latency of every message in [T-S, T+S] (T in seconds
from the recording's start), to look at one moment (a collision) closely.

    dtk data latency recording.mcap
    dtk data latency recording.mcap --streams deskewed_cloud slam_odom cmd_vel
    dtk data latency recording.mcap --at 62 --span 3 --streams deskewed_cloud nav_cmd_vel
"""

import argparse
import importlib
from pathlib import Path
import sys

import numpy as np
from mcap.reader import make_reader


def decoder(payload_type: str):
    module, name = payload_type.rsplit(".", 1)
    return getattr(importlib.import_module(module), name).lcm_decode


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("recording", help="memory.mcap (or its folder)")
    p.add_argument("--streams", nargs="*", help="only these streams")
    p.add_argument("--at", type=float, help="seconds from the recording's start")
    p.add_argument("--span", type=float, default=2.0)
    a = p.parse_args()
    path = Path(a.recording)
    path = path / "memory.mcap" if path.is_dir() else path
    reader = make_reader(open(path, "rb"))
    summary = reader.get_summary()
    start = summary.statistics.message_start_time / 1e9
    channels = {c.id: c for c in summary.channels.values() if c.message_encoding == "lcm"}
    wanted = {cid for cid, c in channels.items() if not a.streams or c.topic in a.streams}
    decoders, rows = {}, {}
    for _, channel, message in reader.iter_messages(topics=[channels[c].topic for c in wanted]):
        if channel.id not in wanted:
            continue
        kind = channel.metadata.get("dimos.payload_type", "")
        try:
            decode = decoders.setdefault(kind, decoder(kind))
            ts = getattr(decode(message.data), "ts", None)
        except Exception:
            ts = None
        if ts is None:
            continue
        rows.setdefault(channel.topic, []).append((message.log_time / 1e9, float(ts)))
    if a.at is not None:
        t0 = start + a.at
        for topic, r in sorted(rows.items()):
            for logged, ts in r:
                if abs(logged - t0) <= a.span:
                    print(f"{logged - start:9.3f}  {topic:28s} latency {1000 * (logged - ts):8.1f} ms")
        return
    print(f"{'stream':32s} {'n':>6s} {'hz':>6s} {'p50':>8s} {'p90':>8s} {'p99':>8s} {'max':>8s} {'max gap':>8s}  (ms)")
    for topic, r in sorted(rows.items()):
        logged, ts = (np.array(x) for x in zip(*r))
        lat = 1000 * (logged - ts)
        gaps = 1000 * np.diff(logged) if len(logged) > 1 else np.array([0.0])
        hz = (len(logged) - 1) / (logged[-1] - logged[0]) if len(logged) > 1 and logged[-1] > logged[0] else 0
        q = np.percentile(lat, [50, 90, 99])
        print(f"{topic:32s} {len(lat):6d} {hz:6.1f} {q[0]:8.1f} {q[1]:8.1f} {q[2]:8.1f} {lat.max():8.1f} {gaps.max():8.1f}")


if __name__ == "__main__":
    sys.exit(main())
