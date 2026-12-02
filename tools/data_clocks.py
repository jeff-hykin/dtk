"""Find the streams of a memory2 .db that are on a different clock from the rest, and (with --fix) move them onto it.

A stream whose middle time is more than an hour from the recording's is on another clock (for example an offline
re-run stamped with a different time base). Its offset is measured, not guessed: the off-clock stream with the most
messages is matched against every on-clock stream, and the offset is the 1 ms bin where the most of its timestamps land
on another stream's timestamps. All off-clock streams that share a time base (start within an hour of each other) move
by that one offset. --fix rewrites the rows' ts and every `ts` inside each message, in place (no backup is kept).

    dtk data clocks recording.db          # report
    dtk data clocks recording.db --fix    # move the off-clock streams onto the recording's clock
"""

import argparse
import importlib
import json
import sqlite3
import sys

import numpy as np
from scipy.spatial.transform import Rotation

HOUR = 3600.0  # streams of one recording never sit an hour apart on one clock


def streams(db):
    rows = db.execute("SELECT name, config FROM _streams").fetchall()
    out = {}
    for name, config in rows:
        stats = db.execute(f'SELECT min(ts), max(ts), count(*) FROM "{name}" WHERE ts > 0').fetchone()
        if stats[2]:
            out[name] = {"start": stats[0], "end": stats[1], "count": stats[2], "config": json.loads(config)}
    return out


def split_clocks(info):
    """The recording's clock = the time base most messages share; the rest grouped by time base. Streams sit on one
    clock when their spans overlap or come within an hour of each other."""
    groups = []
    for name in sorted(info, key=lambda n: info[n]["start"]):
        start, end = info[name]["start"], info[name]["end"]
        for group in groups:
            if start <= group["end"] + HOUR and end >= group["start"] - HOUR:
                group["names"].append(name)
                group["start"], group["end"] = min(group["start"], start), max(group["end"], end)
                break
        else:
            groups.append({"names": [name], "start": start, "end": end})
    groups = [g["names"] for g in groups]
    groups.sort(key=lambda g: -sum(info[n]["count"] for n in g))
    return groups[0], groups[1:]


def yaw_rate(db, name, hz):
    """The stream's yaw rate on a regular grid, from the rows' pose columns (None if the stream has no poses)."""
    rows = np.array(db.execute(
        f'SELECT ts, pose_qx, pose_qy, pose_qz, pose_qw FROM "{name}" WHERE ts > 0 AND pose_qw IS NOT NULL ORDER BY ts'
    ).fetchall(), dtype=float)
    if len(rows) < 100:
        return None
    yaw = np.unwrap(Rotation.from_quat(rows[:, 1:5]).as_euler("zyx")[:, 0])
    grid = np.arange(rows[0, 0], rows[-1, 0], 1 / hz)
    return grid, np.gradient(np.interp(grid, rows[:, 0], yaw), 1 / hz)


def measure_offset(db, info, off_group, on_group, hz=50, window=120.0):
    """Offset (off - on, seconds) from motion: the lag where an off-clock stream's yaw rate best matches an on-clock one's.

    Message stamps of an offline re-run can be its processing time, so they are not matched directly. The lag is found
    per window over the whole drive; the result is their median, with their spread so a drifting clock is caught."""
    best = None
    # motion comes from odometry streams (the busiest one on each side)
    odometry = lambda group: sorted((n for n in group if info[n]["config"]["payload_module"].endswith(".Odometry")),
                                    key=lambda n: -info[n]["count"])
    for off in odometry(off_group)[:1]:
        t_off, w_off = yaw_rate(db, off, hz)
        for on in odometry(on_group)[:1]:
            t_on, w_on = yaw_rate(db, on, hz)
            coarse = t_off[0] - t_on[0]
            lags, scores = [], []
            for start in np.arange(t_off[0], t_off[-1] - window, window):
                a = w_off[(t_off >= start) & (t_off < start + window)]
                if a.std() == 0:
                    continue
                found = None
                for lag in np.arange(-window / 2, window / 2, 1 / hz):
                    i = int(round((start - coarse + lag - t_on[0]) * hz))
                    if i < 0 or i + len(a) > len(w_on) or w_on[i:i + len(a)].std() == 0:
                        continue
                    r = np.corrcoef(a, w_on[i:i + len(a)])[0, 1]
                    if found is None or r > found[1]:
                        found = (coarse - lag, r)
                if found:
                    lags.append(found[0])
                    scores.append(found[1])
            if len(lags) < 3:
                continue
            offset, spread, score = float(np.median(lags)), float(np.percentile(np.abs(np.array(lags) - np.median(lags)), 90)), float(np.median(scores))
            if best is None or score > best[4]:
                best = (off, on, offset, spread, score, len(lags))
    return best


def shift_payloads(db, name, config, offset):
    module, cls = config["payload_module"].rsplit(".", 1)
    try:
        payload = getattr(importlib.import_module(module), cls)
    except ImportError as error:
        # without the message type the stamps inside cannot be rewritten; fail before moving anything
        sys.exit(f"{name}: payload type {config['payload_module']} is not importable ({error}); "
                 "run from a dimos checkout that has it (PYTHONPATH=<checkout>)")
    rows = db.execute(f'SELECT id, data FROM "{name}_blob"').fetchall()
    for row_id, blob in rows:
        message = payload.lcm_decode(blob)
        shift_object(message, offset)
        db.execute(f'UPDATE "{name}_blob" SET data = ? WHERE id = ?', (message.lcm_encode(), row_id))
    return len(rows)


def shift_object(obj, offset, seen=None):
    """Every float `ts` on the message and the messages inside it (transforms, poses) moves by -offset."""
    seen = seen if seen is not None else set()
    if id(obj) in seen or isinstance(obj, (str, bytes, int, float, np.ndarray)) or obj is None:
        return
    seen.add(id(obj))
    if isinstance(obj, (list, tuple)):
        for each in obj:
            shift_object(each, offset, seen)
        return
    if isinstance(getattr(obj, "ts", None), float) and obj.ts > offset:
        obj.ts -= offset
    for key, value in list(getattr(obj, "__dict__", {}).items()):
        if key != "ts" and (isinstance(value, (list, tuple)) or hasattr(value, "__dict__")):
            shift_object(value, offset, seen)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recording")
    parser.add_argument("--fix", action="store_true", help="move the off-clock streams onto the recording's clock")
    args = parser.parse_args()
    db = sqlite3.connect(args.recording)
    if not db.execute("SELECT 1 FROM sqlite_master WHERE name = '_streams'").fetchone():
        print(f"{args.recording}: not a memory2 recording (no _streams table)")
        return 0
    info = streams(db)
    if not info:
        print(f"{args.recording}: no non-empty streams")
        return 0
    on_group, off_groups = split_clocks(info)
    if not off_groups:
        print(f"clocks ok: all {len(info)} non-empty streams share one clock")
        return 0
    status = 0
    for off_group in off_groups:
        best = measure_offset(db, info, off_group, on_group)
        # a constant shift: every window agrees within a tenth of a second; otherwise the clock drifts and is not fixed here
        if best is None or best[3] > 0.1:
            print(f"off clock: {', '.join(off_group)}; no constant offset found from motion (best {best}); not fixed")
            status = 1
            continue
        off, on, offset, spread, score, windows = best
        print(f"off clock by {offset:+.3f} s: {', '.join(off_group)} (motion of {off} vs {on}: {windows} windows agree within {spread:.3f} s, median r {score:.2f})")
        if not args.fix:
            status = 1
            continue
        for name in off_group:
            module, cls = info[name]["config"]["payload_module"].rsplit(".", 1)
            try:
                getattr(importlib.import_module(module), cls)
            except ImportError as error:
                sys.exit(f"{name}: payload type {module}.{cls} is not importable ({error}); nothing changed; "
                         "run from a dimos checkout that has it (PYTHONPATH=<checkout>)")
        for name in off_group:
            db.execute(f'UPDATE "{name}" SET ts = ts - ?', (offset,))
            n = shift_payloads(db, name, info[name]["config"], offset)
            db.commit()
            print(f"  fixed {name}: {n} rows")
    if status and not args.fix:
        print(f"fix with: dtk data clocks {args.recording} --fix")
    return status


if __name__ == "__main__":
    sys.exit(main())
