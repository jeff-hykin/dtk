"""Run a scene's traffic with a robot driving through it and count what went wrong: people off the sidewalks and
crosswalks, cars out of their lanes, parking accuracy, stuck agents, and every overlap (robot-person, robot-car,
person-person, car-car, person-car, person-obstacle, car-obstacle), with the closest each pair came, the cars through
each junction, and gridlocks (a ring of stopped cars each waiting for the next, held 10 s).

The robot is a 0.6 m circle on a scripted drive: along the walkway against the people for --walk s, then out into the
nearest lane, where it stands --block s (cars must stop for it), then back. Agents only see it as a body to keep clear
of (as TrafficSim gives them the robots), so an overlap is the traffic failing to keep clear.

usage: python traffic_check.py <scene.usda> <out.json> [--seconds 300] [--dt 0.1] [--seed 0] [--near X Y R]
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from dimos.packages.sim2.traffic.agents import CAR_LENGTH, CAR_WIDTH, Path as TPath, Traffic, _inside
from dimos.packages.sim2.traffic.map import TrafficMap

parser = argparse.ArgumentParser()
parser.add_argument("scene", type=Path)
parser.add_argument("out", type=Path)
parser.add_argument("--seconds", type=float, default=300.0)
parser.add_argument("--dt", type=float, default=0.1)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--near", type=float, nargs=3, metavar=("X", "Y", "R"))
parser.add_argument("--walk", type=float, default=90.0, help="s the robot drives along the walkway")
parser.add_argument("--block", type=float, default=40.0, help="s the robot stands in a lane")
parser.add_argument("--labels", type=Path, help="labels.npz (sidewalk/road/grass grid) to check where people walk")
args = parser.parse_args()

ROBOT_R = 0.6
tmap = TrafficMap.from_usd(args.scene)
center = tuple(args.near[:2]) if args.near else None
traffic = Traffic(tmap, args.seed, center=center, near=args.near[2] if args.near else None)
agents = traffic.agents
people = [a for a in agents if a.kind == "pedestrian"]
cars = [a for a in agents if a.kind == "car"]

# ---------------------------------------------------------------- the robot's drive
walk = traffic.walkways[tmap.walkways[0].name]
start_xy = np.array(center) if center is not None else walk.at(0.0)[0]
s0, _ = walk.project(start_xy)
lane_paths = list(traffic.lanes.values())


def robot_at(t: float) -> tuple[np.ndarray, np.ndarray]:
    """Position and velocity of the robot at t: along the walkway (against the walking direction of half the people),
    then to the nearest lane point and standing there, then back."""
    speed = 1.0
    if t < args.walk:
        xy, _, h = walk.at(s0 + speed * t)
        return xy, speed * np.array([math.cos(h), math.sin(h)])
    end, _, _ = walk.at(s0 + speed * args.walk)
    best = min(((np.linalg.norm(p.xyz[:, :2] - end, axis=1).min(), p) for p in lane_paths), key=lambda x: x[0])[1]
    k = int(np.argmin(np.linalg.norm(best.xyz[:, :2] - end, axis=1)))
    lane_pt = best.xyz[k, :2]
    go = np.linalg.norm(lane_pt - end) / speed
    t2 = t - args.walk
    if t2 < go:
        return end + (lane_pt - end) * t2 / go, (lane_pt - end) / go
    if t2 < go + args.block:
        return lane_pt, np.zeros(2)
    t3 = t2 - go - args.block
    if t3 < go:
        return lane_pt + (end - lane_pt) * t3 / go, (end - lane_pt) / go
    return end, np.zeros(2)


# ---------------------------------------------------------------- geometry
def car_corners(a) -> np.ndarray:
    c, s = math.cos(a.heading), math.sin(a.heading)
    half = np.array([[CAR_LENGTH / 2, CAR_WIDTH / 2], [-CAR_LENGTH / 2, CAR_WIDTH / 2], [-CAR_LENGTH / 2, -CAR_WIDTH / 2], [CAR_LENGTH / 2, -CAR_WIDTH / 2]])
    return half @ np.array([[c, s], [-s, c]]) + a.xy


def circle_box_gap(p: np.ndarray, r: float, a) -> float:
    """Distance from a circle's edge to a car's box (negative: overlapping)."""
    c, s = math.cos(a.heading), math.sin(a.heading)
    d = p - a.xy
    local = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])
    q = np.abs(local) - [CAR_LENGTH / 2, CAR_WIDTH / 2]
    outside = np.linalg.norm(np.maximum(q, 0))
    inside = min(max(q[0], q[1]), 0)
    return outside + inside - r


def boxes_overlap(a, b) -> bool:
    pa, pb = car_corners(a), car_corners(b)
    for poly in (pa, pb):
        for k in range(4):
            e = poly[(k + 1) % 4] - poly[k]
            n = np.array([-e[1], e[0]])
            if (pa @ n).max() < (pb @ n).min() or (pb @ n).max() < (pa @ n).min():
                return False
    return True


labels = None
if args.labels:
    lab = np.load(args.labels)
    labels = (lab["labels"], float(lab["cell"]), lab["origin_xy"])


def label_at(xy: np.ndarray) -> int:
    grid, cell, origin = labels
    i = int(np.clip((xy[0] - origin[0]) / cell, 0, grid.shape[0] - 1))
    j = int(np.clip((xy[1] - origin[1]) / cell, 0, grid.shape[1] - 1))
    return int(grid[i, j])


crosswalks = [c.outline[:, :2] for c in tmap.crosswalks]
obstacles = tmap.obstacles

# ---------------------------------------------------------------- run and count
pairs = ["robot-person", "robot-car", "person-person", "person-car", "car-car", "person-obstacle", "car-obstacle"]
closest = {k: math.inf for k in pairs}
overlaps = {k: 0 for k in pairs}  # agent-steps with an overlap deeper than 5 cm
overlap_pairs = {k: set() for k in pairs}
person_steps = off_walk = 0
car_steps = off_lane = 0
lane_offsets = []
history = {a.name: [] for a in agents}
context = {a.name: [] for a in agents}
modes = {}
rings: dict[frozenset, float] = {}  # rings of stopped cars each waiting for the next: since when
gridlocks = []
steps = int(args.seconds / args.dt)
for k in range(steps):
    t = k * args.dt
    rxy, rv = robot_at(t)
    traffic.step(args.dt, np.array([[*rxy, *rv, ROBOT_R]]))
    for a in agents:
        history[a.name].append((t + args.dt, a.xy.copy(), a.mode))
        if k % 50 == 0:
            near = sorted((round(float(np.linalg.norm(b.xy - a.xy)), 1), b.name, b.mode) for b in agents if b is not a and np.linalg.norm(b.xy - a.xy) < 3)[:3]
            obs = [[round(float(v), 1) for v in o] for o in obstacles[np.linalg.norm(obstacles[:, :2] - a.xy, axis=1) < 2.5]] if len(obstacles) else []
            context[a.name].append((round(t, 1), [round(float(v), 1) for v in a.xy], a.mode, round(float(np.linalg.norm(rxy - a.xy)), 1), near, obs))
        modes[a.mode] = modes.get(a.mode, 0) + 1
    # gridlock watchdog: follow each stopped car's wait to the car it waits for; a ring held 10 s is a gridlock
    if k % 10 == 0:
        waits = {i: a.blocked_by for i, a in enumerate(traffic.agents)
                 if a.kind == "car" and a.mode in ("drive", "approach") and a.v < 0.2 and a.blocked_by >= 0}
        now = set()
        for start in waits:
            seen, i = [], start
            while i in waits and i not in seen:
                seen.append(i)
                i = waits[i]
            if i in seen:
                now.add(frozenset(seen[seen.index(i):]))
        rings = {r: rings.get(r, t) for r in now}
        for r, since in rings.items():
            if t - since >= 10.0 and not any(g["agents"] == sorted(traffic.agents[i].name for i in r) for g in gridlocks):
                gridlocks.append({"t": round(since, 1), "agents": sorted(traffic.agents[i].name for i in r),
                                  "where": [round(float(v), 1) for v in np.mean([traffic.agents[i].xy for i in r], axis=0)]})
    # robot
    for p in people:
        g = np.linalg.norm(p.xy - rxy) - ROBOT_R - p.radius
        closest["robot-person"] = min(closest["robot-person"], g)
        if g < -0.05:
            overlaps["robot-person"] += 1
            overlap_pairs["robot-person"].add(p.name)
    for c in cars:
        g = circle_box_gap(rxy, ROBOT_R, c)
        closest["robot-car"] = min(closest["robot-car"], g)
        if g < -0.05:
            overlaps["robot-car"] += 1
            overlap_pairs["robot-car"].add(c.name)
    # people
    xy = np.array([p.xy for p in people]).reshape(-1, 2)
    if len(people) > 1:
        d = np.linalg.norm(xy[:, None] - xy[None], axis=2) + np.eye(len(people)) * 1e9 - 2 * 0.3
        closest["person-person"] = min(closest["person-person"], float(d.min()))
        for i, j in zip(*np.nonzero(np.triu(d < -0.05)), strict=True):
            overlaps["person-person"] += 1
            overlap_pairs["person-person"].add(f"{people[i].name}+{people[j].name}")
    for p in people:
        for c in cars:
            if np.linalg.norm(p.xy - c.xy) < 4:
                g = circle_box_gap(p.xy, p.radius, c)
                closest["person-car"] = min(closest["person-car"], g)
                if g < -0.05:
                    overlaps["person-car"] += 1
                    overlap_pairs["person-car"].add(f"{p.name}+{c.name}")
        if len(obstacles) and p.mode != "dwell":
            g = np.linalg.norm(obstacles[:, :2] - p.xy, axis=1) - obstacles[:, 2] - p.radius
            closest["person-obstacle"] = min(closest["person-obstacle"], float(g.min()))
            if g.min() < -0.05:
                overlaps["person-obstacle"] += 1
                overlap_pairs["person-obstacle"].add(p.name)
        if labels is not None:
            person_steps += 1
            if label_at(p.xy) not in (2, 3) and not any(_inside(p.xy, cw) for cw in crosswalks):
                off_walk += 1
    for i, a in enumerate(cars):
        for b in cars[i + 1 :]:
            if np.linalg.norm(a.xy - b.xy) < CAR_LENGTH + 0.5:
                gap = np.linalg.norm(a.xy - b.xy) - CAR_LENGTH
                closest["car-car"] = min(closest["car-car"], float(gap))
                if boxes_overlap(a, b):
                    overlaps["car-car"] += 1
                    overlap_pairs["car-car"].add(f"{a.name}+{b.name}")
        if len(obstacles):
            near = np.linalg.norm(obstacles[:, :2] - a.xy, axis=1) < 4
            for ox, oy, r in obstacles[near]:
                g = circle_box_gap(np.array([ox, oy]), r, a)
                closest["car-obstacle"] = min(closest["car-obstacle"], g)
                if g < -0.05:
                    overlaps["car-obstacle"] += 1
                    overlap_pairs["car-obstacle"].add(a.name)
        if a.mode in ("drive", "approach"):
            car_steps += 1
            path = traffic.lanes[a.path]
            s, off = path.project(a.xy, a.s)
            lane_offsets.append(off)
            if abs(off) > path.half_width(s) - CAR_WIDTH / 2 + 0.05:
                off_lane += 1

# ---------------------------------------------------------------- stuck: moving modes that went nowhere for 20 s
# (a car 60 s: a red light holds it up to one whole signal cycle)
stuck = {}
for name, h in history.items():
    window = int((60.0 if name.startswith("car") else 20.0) / args.dt)
    for k in range(window, len(h), window // 4):
        t1, xy1, mode1 = h[k]
        _, xy0, _ = h[k - window]
        modes_in = {m for _, _, m in h[k - window : k + 1]}
        walked = sum(np.linalg.norm(h[q][1] - h[q - 1][1]) for q in range(k - window + 1, k + 1))
        if modes_in <= {"walk", "jog", "drive", "approach"} and walked < 2.0:
            stuck.setdefault(name, []).append({"t": round(t1, 1), "context": [c for c in context[name] if t1 - 25 <= c[0] <= t1][-2:]})
            break

# ---------------------------------------------------------------- parking
parked = []
for a in cars:
    for t, xy, mode in history[a.name]:
        if mode == "parked":
            break
    else:
        continue
for a in cars:
    seq = history[a.name]
    for k in range(1, len(seq)):
        if seq[k][2] == "parked" and seq[k - 1][2] != "parked":
            spot_xy = None
            # the spot it parked in is the free spot nearest to where it stopped
            free = [s for s in tmap.spots if s.occupant is None]
            s = min(free, key=lambda s: np.linalg.norm(s.center[:2] - seq[k][1]))
            err = float(np.linalg.norm(s.center[:2] - seq[k][1]))
            parked.append({"car": a.name, "t": round(seq[k][0], 1), "position_error_m": round(err, 2)})

moved = {a.name: round(float(sum(np.linalg.norm(history[a.name][k][1] - history[a.name][k - 1][1]) for k in range(1, len(history[a.name])))), 1) for a in agents}
report = {
    "scene": str(args.scene), "seconds": args.seconds, "dt": args.dt, "seed": args.seed,
    "people": len(people), "cars": len(cars),
    "overlap_steps": overlaps, "overlapping": {k: sorted(v) for k, v in overlap_pairs.items()},
    "closest_m": {k: (round(v, 3) if v != math.inf else None) for k, v in closest.items()},
    "people_off_sidewalk_and_crosswalk_share": round(off_walk / person_steps, 4) if person_steps else None,
    "cars_outside_lane_share": round(off_lane / car_steps, 4) if car_steps else None,
    "car_lane_offset_m": {"std": round(float(np.std(lane_offsets)), 3), "max": round(float(np.max(np.abs(lane_offsets))), 3)} if lane_offsets else None,
    "parkings": parked,
    "stuck_count": {"people": sum(1 for n in stuck if not n.startswith("car")), "cars": sum(1 for n in stuck if n.startswith("car"))},
    "gridlocks": gridlocks,
    "junction_throughput": {jn.name: {"cars": traffic.passes[j], "per_minute": round(traffic.passes[j] * 60 / args.seconds, 1),
                                      "signalled": bool(jn.phases)} for j, jn in enumerate(tmap.junctions)},
    "stuck": stuck,
    "agent_steps_per_mode": modes,
    "distance_m": {"people_median": float(np.median([moved[p.name] for p in people])) if people else None,
                   "cars_median": float(np.median([moved[c.name] for c in cars])) if cars else None,
                   "least": min(moved.items(), key=lambda x: x[1]) if moved else None},
}
args.out.write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))
