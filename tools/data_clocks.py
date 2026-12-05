"""Find the streams of a memory2 .db that are on a different clock from the rest, and (with --fix) move them onto it.

A stream whose middle time is more than an hour from the recording's is on another clock (for example an offline
re-run stamped with a different time base). Its offset is measured, not guessed: the off-clock stream with the most
messages is matched against every on-clock stream, and the offset is the 1 ms bin where the most of its timestamps land
on another stream's timestamps. All off-clock streams that share a time base (start within an hour of each other) move
by that one offset. --fix rewrites the rows' ts and every `ts` inside each message, in place (no backup is kept).

Streams on the recording's clock can still sit a fraction of a second apart (a sensor stamping on arrival). Each odometry
stream's heading rate, and with --clouds each point-cloud stream's (scan-to-scan ICP heading), is matched against the
busiest odometry's (or --reference's) in four two-minute windows spread across the recording; a stream is late when every window finds the same lag (within one message
period of either stream, the finest a lag can be measured) and that lag is more than one such period. --fix moves it
back by its median lag. A re-run that stamped straight through a pause in the recording (most streams silent) is a
step: its lag is measured apart on each side of the pause, searched past a second by the pause's length, and each side
moves by its own lag.

    dtk data clocks recording.db                  # report
    dtk data clocks recording.db --clouds         # also time the point clouds by their own motion (slower)
    dtk data clocks recording.db --fix [--clouds] # move off-clock and late streams onto the recording's clock
    dtk data clocks recording.db --fix --clouds --streams a b   # fix only the clock made of streams a and b
    dtk data clocks recording.db --fix --clouds --windows 12 --drift --streams a b   # a drifting clock: its lag at each time
"""

import argparse
import concurrent.futures
import importlib
import os
import json
import sqlite3
import sys

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

STAMPS = ("ts", "timestamp")  # the fields a message's own times are kept in
SUB_SECOND = 1.0  # by definition, a sub-second lag is under a second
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




def heading_grid(times, yaw, grid):
    return np.gradient(np.interp(grid, times, np.unwrap(yaw)), grid[1] - grid[0])


def pose_heading(db, name):
    """(times, heading) of a stream's pose columns: the yaw of its frame's x axis."""
    rows = np.array(db.execute(
        f'SELECT ts, pose_qx, pose_qy, pose_qz, pose_qw FROM "{name}" WHERE ts > 0 AND pose_qw IS NOT NULL ORDER BY ts'
    ).fetchall(), dtype=float)
    if len(rows) < 100:
        return None
    forward = Rotation.from_quat(rows[:, 1:5]).apply([1.0, 0.0, 0.0])
    return rows[:, 0], np.arctan2(forward[:, 1], forward[:, 0])


def scan_yaw(a, b, reach):
    """Yaw (rad) turning scan b onto scan a: 2-D point-to-point ICP of their points within the scan's own reach."""
    tree = cKDTree(a)
    theta, shift = 0.0, np.zeros(2)
    for _ in range(20):
        c, s = np.cos(theta), np.sin(theta)
        moved = b @ np.array([[c, s], [-s, c]]) + shift
        d, i = tree.query(moved, distance_upper_bound=reach / 10)
        ok = np.isfinite(d)
        if ok.sum() < 30:
            return np.nan
        p, q = b[ok], a[i[ok]]
        pm, qm = p.mean(0), q.mean(0)
        h = (p - pm).T @ (q - qm)
        theta = np.arctan2(h[0, 1] - h[1, 0], h[0, 0] + h[1, 1])
        rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        shift = qm - rotation @ pm
    return theta




def chunk_steps(job):
    """[(midpoint time, scan-to-scan ICP yaw)] of a run of consecutive scans, decoded in a pool worker."""
    module, cls, reach, rows, scan_points = job
    payload = getattr(importlib.import_module(module), cls)
    times, clouds = [], []
    for ts, blob in rows:
        points = np.asarray(payload.lcm_decode(blob).points_f32(), float)[:, :2]
        if len(points) > scan_points:
            points = points[np.random.default_rng(int(ts * 1e3) % 2**32).choice(len(points), scan_points, replace=False)]
        times.append(ts)
        clouds.append(points)
    if reach is None:
        reach = float(np.median([np.percentile(np.linalg.norm(c, axis=1), 95) for c in clouds if len(c)]))
    return [((ta + tb) / 2, scan_yaw(a, b, reach) if len(a) and len(b) else np.nan)
            for ta, a, tb, b in zip(times, clouds, times[1:], clouds[1:])]


def cloud_heading(db, name, module, cls, windows, scan_points):
    """(times, heading) of a body-frame cloud stream inside `windows`: its scan-to-scan ICP yaws summed, across the cores."""
    rows = []
    for start, end in windows:
        rows.append(db.execute(f'SELECT t.ts, b.data FROM "{name}" t JOIN "{name}_blob" b ON b.id = t.id WHERE t.ts BETWEEN ? AND ? ORDER BY t.ts', (start, end)).fetchall())
    rows = [r for r in rows if len(r) >= 10]
    if not rows:
        return None
    workers = os.cpu_count() or 1
    jobs = []
    for window in rows:
        size = max(2, -(-len(window) // workers))
        for k in range(0, len(window) - 1, size - 1):
            jobs.append((module, cls, None, window[k:k + size], scan_points))
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        steps = [step for part in pool.map(chunk_steps, jobs) for step in part]
    steps.sort()
    middles = np.array([t for t, _ in steps])
    if len(middles) < 100:
        return None
    return middles, np.cumsum([y if np.isfinite(y) else 0.0 for _, y in steps])




def first_message(db, info, name):
    module, cls = info[name]["config"]["payload_module"].rsplit(".", 1)
    row = db.execute(f'SELECT b.data FROM "{name}" t JOIN "{name}_blob" b ON b.id = t.id ORDER BY t.ts LIMIT 1').fetchone()
    return getattr(importlib.import_module(module), cls).lcm_decode(row[0]) if row else None


def fixed_frames(db, info, odometry):
    """The odometry streams' fixed frames (their header frame_id)."""
    out = []
    for n in odometry:
        try:
            message = first_message(db, info, n)
            out.append(getattr(message, "frame_id", None))
        except ImportError:
            pass
    return out


def tf_parents(db, info):
    """{child frame: parent frames} of every tf edge (the first message of each tf stream's every row is not needed:
    the distinct edges are read from a sample of its rows)."""
    parents = {}
    for name in tf_streams(info):
        module, cls = info[name]["config"]["payload_module"].rsplit(".", 1)
        try:
            payload = getattr(importlib.import_module(module), cls)
        except ImportError:
            continue
        count = info[name]["count"]
        step = max(1, count // 2000)
        for (blob,) in db.execute(f'SELECT data FROM "{name}_blob" WHERE id % ? = 0 OR id < 50', (step,)):
            message = payload.lcm_decode(blob)
            if not hasattr(message, "transforms"):
                break
            for transform in message.transforms:
                parents.setdefault(transform.child_frame_id, set()).add(transform.frame_id)
    return parents


def cloud_frame(db, info, name):
    try:
        message = first_message(db, info, name)
    except ImportError:
        return None
    return getattr(message, "frame_id", None) if message is not None else None


def late_streams(db, info, group, args):
    """Each stream's (name, median lag, spread, period, windows, median r, per-window lags) vs the busiest odometry; + = late."""
    odometry = sorted((n for n in group if info[n]["config"]["payload_module"].endswith(".Odometry")), key=lambda n: -info[n]["count"])
    if not odometry:
        return None, []
    if args.reference and args.reference not in odometry:
        sys.exit(f"--reference {args.reference}: not an odometry stream on the recording's clock ({', '.join(odometry)})")
    reference = args.reference or odometry[0]
    found = pose_heading(db, reference)
    if found is None:
        return reference, []
    t_ref, h_ref = found
    candidates = [(n, "pose") for n in odometry if n != reference]
    if args.clouds:
        # a cloud in an odometry's fixed frame (a re-registered map cloud) does not turn with the body: skip it
        fixed = set(fixed_frames(db, info, odometry))
        parents = tf_parents(db, info)
        frontier = list(fixed)
        while frontier:
            frame = frontier.pop()
            for parent in parents.get(frame, ()):
                if parent not in fixed:
                    fixed.add(parent)
                    frontier.append(parent)
        candidates += [(n, "cloud") for n in group if info[n]["config"]["payload_module"].endswith(".PointCloud2") and cloud_frame(db, info, n) not in fixed]
    # a message period from distinct stamps (a stream can repeat a stamp); 0 when it has fewer than two
    period = lambda times: float(np.median(np.diff(np.unique(times)))) if len(np.unique(times)) > 1 else 0.0  # noqa: E731
    if period(t_ref) == 0:
        print(f"skipped: reference {reference} has no message period")
        return reference, []
    stamps = {n: np.array([r[0] for r in db.execute(f'SELECT ts FROM "{n}" WHERE ts > 0 ORDER BY ts')]) for n in group if n not in tf_streams(info)}
    periods = {n: period(t) for n, t in stamps.items()}
    periods[reference] = period(t_ref)
    window_s = args.window_s
    out = []
    for name, kind in candidates:
        if periods[name] == 0:
            print(f"skipped: {name} has no message period")
            continue
        gaps = stamped_through(t_ref, name, reference, stamps, periods, max(periods[name], period(t_ref)))
        # a lag can step by each pause the stream stamped through, so its search (and each window's clear ends) widens by them
        reach_s = margin = SUB_SECOND + sum(b - a for a, b in gaps)
        start, end = max(info[name]["start"], t_ref[0]) + margin, min(info[name]["end"], t_ref[-1]) - margin
        if end - start < 2 * window_s:
            continue
        starts = [s for s in np.linspace(start, end - window_s, args.windows)
                  if not any(a < s + window_s + margin and b > s - margin for a, b in gaps)]
        windows = [(s - margin, s + window_s + margin) for s in starts]
        if kind == "pose":
            found = pose_heading(db, name)
        else:
            module, cls = info[name]["config"]["payload_module"].rsplit(".", 1)
            try:
                importlib.import_module(module)
                found = cloud_heading(db, name, module, cls, windows, args.scan_points)
            except ImportError:
                found = None
        if found is None:
            continue
        times, heading = found
        if period(times) == 0:
            continue
        # the grid the rates are compared on: twice as fine as the faster stream's messages
        hz = 2.0 / min(period(times), period(t_ref))
        lags = []
        reach = int(reach_s * hz)
        for s in starts:
            grid = np.arange(s - reach_s, s + window_s + reach_s, 1 / hz)
            inside = (times >= s - margin) & (times <= s + window_s + margin)
            if inside.sum() < 10:
                continue
            rate = heading_grid(times[inside], heading[inside], grid)
            rate_ref = heading_grid(t_ref, h_ref, grid)
            n = int(window_s * hz)
            a = rate_ref[reach:reach + n]
            if a.std() == 0:
                continue
            scores = [np.corrcoef(a, rate[reach + k:reach + k + n])[0, 1] for k in range(-reach, reach + 1)]
            peak = int(np.argmax(scores))
            # the peak between grid steps: the vertex of the parabola through it and its neighbours
            shift = 0.0
            if 0 < peak < len(scores) - 1:
                left, middle, right = scores[peak - 1], scores[peak], scores[peak + 1]
                curve = left - 2 * middle + right
                if curve < 0:
                    shift = 0.5 * (left - right) / curve
            lags.append((scores[peak], (peak - reach + shift) / hz, s + window_s / 2))
        if len(lags) < 2:
            continue
        values = np.array([lag for _, lag, _ in lags])
        if os.environ.get("DTK_CLOCKS_VERBOSE"):
            print(f"  {name}: per-window lag {[round(float(v), 3) for v in values]}, r {[round(float(r), 2) for r, _, _ in lags]}")
        resolution = max(period(times), period(t_ref))
        out.append((name, float(np.median(values)), float(np.max(np.abs(values - np.median(values)))), resolution, len(lags),
                    float(np.median([r for r, _, _ in lags])), [(centre, lag) for _, lag, centre in lags], gaps))
    return reference, out


def stamped_through(t_ref, name, reference, stamps, periods, tolerance):
    """Recording pauses (most fast streams silent, the reference's gap > its period + tolerance) that `name` stamped through."""
    inside = lambda t, a, b: int(np.searchsorted(t, b, "left") - np.searchsorted(t, a, "right"))  # noqa: E731
    out = []
    for i in np.flatnonzero(np.diff(t_ref) > periods[reference] + tolerance):
        a, b = float(t_ref[i]), float(t_ref[i + 1])
        if not inside(stamps[name], a, b):
            continue
        fast = [n for n in stamps if n not in (name, reference) and 0 < periods[n] < b - a]
        if sum(stamps[n][0] < a and stamps[n][-1] > b and inside(stamps[n], a, b) == 0 for n in fast) > len(fast) / 2:
            out.append((a, b))
    return out


def as_lag(offset):
    """A constant offset, or a lag(t) function, as a function of time."""
    return offset if callable(offset) else (lambda t: offset)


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
    """Every float `ts` (or `timestamp`, a pose graph edge's) on the message and the messages inside it (transforms, poses) moves by -offset."""
    seen = seen if seen is not None else set()
    if id(obj) in seen or isinstance(obj, (str, bytes, int, float, np.ndarray)) or obj is None:
        return
    seen.add(id(obj))
    if isinstance(obj, (list, tuple)):
        for each in obj:
            shift_object(each, offset, seen)
        return
    lag = as_lag(offset)
    for key in STAMPS:
        stamp = getattr(obj, key, None)
        if isinstance(stamp, float) and stamp > lag(stamp):
            setattr(obj, key, stamp - lag(stamp))
    for key, value in list(getattr(obj, "__dict__", {}).items()):
        if key not in STAMPS and (isinstance(value, (list, tuple)) or hasattr(value, "__dict__")):
            shift_object(value, offset, seen)


def tf_streams(info):
    return [n for n in info if info[n]["config"]["payload_module"].endswith("TFMessage")]


def edges_from(db, info, moved, unmoved):
    """{tf stream: edges} whose stamps match a moved stream's row times more than any unmoved one's (static mounts never)."""
    stamps_of = lambda names: {n: set(r[0] for r in db.execute(f'SELECT ts FROM "{n}"')) for n in names}  # noqa: E731
    moved_stamps, unmoved_stamps = stamps_of(moved), stamps_of([n for n in unmoved if n not in tf_streams(info)])
    out = {}
    for name in tf_streams(info):
        module, cls = info[name]["config"]["payload_module"].rsplit(".", 1)
        payload = getattr(importlib.import_module(module), cls)
        by_edge = {}
        for (blob,) in db.execute(f'SELECT data FROM "{name}_blob"'):
            message = payload.lcm_decode(blob)
            if not hasattr(message, "transforms"):
                break
            for transform in message.transforms:
                by_edge.setdefault((transform.frame_id, transform.child_frame_id), []).append(transform.ts)
        chosen = set()
        for edge, stamps in by_edge.items():
            if len(stamps) < 2:
                continue
            share = lambda table: max((sum(t in s for t in stamps) for s in table.values()), default=0)  # noqa: E731
            if share(moved_stamps) > share(unmoved_stamps):
                chosen.add(edge)
        if chosen:
            out[name] = chosen
    return out


def shift_tf_edges(db, name, config, edges, offset):
    """Move `edges`' transforms in tf stream `name` by -offset (a row only when all its transforms move); (transforms, rows)."""
    module, cls = config["payload_module"].rsplit(".", 1)
    payload = getattr(importlib.import_module(module), cls)
    moved = rows = 0
    for row_id, blob in db.execute(f'SELECT id, data FROM "{name}_blob"').fetchall():
        message = payload.lcm_decode(blob)
        hits = [t for t in message.transforms if (t.frame_id, t.child_frame_id) in edges]
        if not hits:
            continue
        lag = as_lag(offset)
        for transform in hits:
            transform.ts -= lag(transform.ts)
        moved += len(hits)
        db.execute(f'UPDATE "{name}_blob" SET data = ? WHERE id = ?', (message.lcm_encode(), row_id))
        if len(hits) == len(message.transforms):
            (ts,) = db.execute(f'SELECT ts FROM "{name}" WHERE id = ?', (row_id,)).fetchone()
            db.execute(f'UPDATE "{name}" SET ts = ? WHERE id = ?', (ts - lag(ts), row_id))
            rows += 1
    return moved, rows


def sub_second(db, args, info, on_group):
    """Report (and with --fix move) the streams on the recording's clock stamped a constant fraction of a second off.
    Off streams whose lags agree (within the slower one's message period) are one clock: they move together by their
    median lag, with the tf edges stamped from them; constant = every window of every member within the group's slowest
    message period of that median."""
    reference, timed = late_streams(db, info, on_group, args)
    status = 0
    off = []
    per_window, gaps_of = {}, {}
    for name, lag, spread, resolution, windows, r, measured, gaps in timed:
        per_window[name], gaps_of[name] = measured, gaps
        verdict = "on time" if abs(lag) <= resolution else "late" if lag > 0 else "early"
        print(f"{verdict}: {name} {lag:+.3f} s vs {reference} ({windows} windows within {spread:.3f} s, resolution {resolution:.3f} s, median r {r:.2f})")
        if abs(lag) > resolution:
            off.append((name, lag, spread, resolution))
    groups = []
    for item in sorted(off, key=lambda x: x[1]):
        for group in groups:
            if all(abs(item[1] - g[1]) <= max(item[3], g[3]) for g in group):
                group.append(item)
                break
        else:
            groups.append([item])
    for group in groups:
        names = [g[0] for g in group]
        lag = float(np.median([g[1] for g in group]))
        tolerance = max(g[3] for g in group)
        # the clock's lag is measured apart on each side of every pause it stamped through (each side keeps its windows)
        cuts = sorted(set(gap for name in names for gap in gaps_of[name]))
        side_of = lambda centre: sum(centre > b for _, b in cuts)  # noqa: E731
        while True:
            sides = [{n: [(c, v) for c, v in per_window[n] if side_of(c) == k] for n in names} for k in range(len(cuts) + 1)]
            empty = [k for k, side in enumerate(sides) if not any(side.values())]
            if not empty:
                break
            cuts.pop(min(empty[0], len(cuts) - 1))
        pieces, unfixable = [], []
        for number, side in enumerate(sides, 1):
            members = {n: m for n, m in side.items() if m}
            medians = {n: float(np.median([v for _, v in m])) for n, m in members.items()}
            side_lag = float(np.median(list(medians.values())))
            worst = max(abs(medians[n] - side_lag) + max(abs(v - medians[n]) for _, v in m) for n, m in members.items())
            if worst <= tolerance:
                pieces.append((side_lag, None))
                continue
            if not args.drift:
                unfixable.append(f"side {number}: windows disagree by up to {worst:.3f} s (> {tolerance:.3f} s)")
                continue
            # a drifting side: its lag piecewise linear through the members' per-window lags, flat past its end windows
            centres = np.array([c for c, _ in max(members.values(), key=len)])
            values = np.array([np.median([np.interp(c, [x for x, _ in m], [v for _, v in m]) for m in members.values()]) for c in centres])
            pieces.append((side_lag, (centres, values)))
        if unfixable:
            print(f"one clock off by {lag:+.3f} s: {', '.join(names)}; {'; '.join(unfixable)}: "
                  "not a constant offset, not fixed (--drift moves it by its lag at each time)")
            status = 1
            continue
        piece_lag = lambda piece, t: piece[0] if piece[1] is None else float(np.interp(t, *piece[1]))  # noqa: E731
        # a side starts, in the clock's own stamps, where the pause began plus the side before's lag there
        bounds = [a + piece_lag(pieces[k], a) for k, (a, _) in enumerate(cuts)]
        shift = lag if len(pieces) == 1 and pieces[0][1] is None else (
            lambda t, p=pieces, e=bounds: piece_lag(p[int(np.searchsorted(e, t, "right"))], t))
        for number, (piece, after) in enumerate(zip(pieces, [None] + cuts), 1):
            where = "" if not cuts else f"side {number} of {len(pieces)}{f' (pause {after[0]:.2f}..{after[1]:.2f})' if after else ''}: "
            if piece[1] is None:
                print(f"one clock {where}off by {piece[0]:+.3f} s: {', '.join(names)}")
            else:
                print(f"one clock {where}drifting from {piece[1][1].min():+.3f} to {piece[1][1].max():+.3f} s: {', '.join(names)} "
                      f"(per-window lag {[round(float(v), 3) for v in piece[1][1]]})")
        if args.streams and set(names) <= set(args.streams):
            # named streams motion cannot time (map-frame clouds, outputs stamped from this clock) move with it
            timed_names = {t[0] for t in timed} | {reference}
            names += [n for n in args.streams if n in info and n not in timed_names and n not in tf_streams(info)]
        edges = edges_from(db, info, names, [n for n in info if n not in names])
        described = "; ".join(f"{t}: {', '.join(f'{a}->{b}' for a, b in sorted(e))}" for t, e in edges.items())
        print(f"one clock off by {lag:+.3f} s (median): {', '.join(names)}" + (f" (and tf edges {described})" if edges else ""))
        if not args.fix:
            status = 1
            continue
        if args.streams and not set(names) <= set(args.streams):
            print(f"  not fixed: --streams names {', '.join(args.streams)}, this clock is {', '.join(names)}")
            status = 1
            continue
        moved_by = "by its lag at each time" if callable(shift) else f"by {-lag:+.3f} s"
        lag_of = as_lag(shift)
        for name in names:
            rows = db.execute(f'SELECT id, ts FROM "{name}"').fetchall()
            db.executemany(f'UPDATE "{name}" SET ts = ? WHERE id = ?', [(ts - lag_of(ts), row_id) for row_id, ts in rows])
            n = shift_payloads(db, name, info[name]["config"], shift)
            print(f"  fixed {name}: {n} rows moved {moved_by}")
        for name, chosen in edges.items():
            moved, rows = shift_tf_edges(db, name, info[name]["config"], chosen, shift)
            print(f"  fixed {name}: {moved} transforms ({rows} rows) moved {moved_by}")
        db.commit()
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recording")
    parser.add_argument("--fix", action="store_true", help="move the off-clock and late streams onto the recording's clock")
    parser.add_argument("--clouds", action="store_true", help="also time the point-cloud streams by their scan-to-scan motion")
    parser.add_argument("--windows", type=int, default=4, help="windows spread evenly over the recording that the sub-second lag is measured in")
    parser.add_argument("--window-s", type=float, default=120.0, help="each window's length (s)")
    parser.add_argument("--scan-points", type=int, default=800, help="points per scan its ICP heading uses (--clouds); the cost grows with them")
    parser.add_argument("--drift", action="store_true", help="with --fix: a clock whose lag drifts moves by its lag at each time (piecewise linear through the windows)")
    parser.add_argument("--reference", help="the odometry stream the sub-second lags are measured against (default: the busiest)")
    parser.add_argument("--streams", nargs="*", default=[], help="with --fix: fix only the clocks made of these streams (each clock moves whole, with its tf edges); named streams motion cannot time move with it")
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
        if args.streams and not set(off_group) <= set(args.streams):
            print(f"  not fixed: --streams names {', '.join(args.streams)}, this clock is {', '.join(off_group)}")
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
    # then sub-second, over every stream now on the recording's clock: an hour-scale fix found by coinciding stamps can
    # still be off by whole message periods, which motion settles
    if args.fix or not off_groups:
        info = streams(db)
        on_group, _ = split_clocks(info)
    status |= sub_second(db, args, info, on_group)
    if not off_groups:
        print(f"clocks ok to the hour: all {len(info)} non-empty streams share one time base")
    if status and not args.fix:
        print(f"fix with: dtk data clocks {args.recording} --fix{' --clouds' if args.clouds else ''}{' --reference ' + args.reference if args.reference else ''}")
    return status


if __name__ == "__main__":
    sys.exit(main())
