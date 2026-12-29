"""The world exactly as a live traffic run composes and builds it, with no bus: the scene plus TrafficSim's agent bodies
(the scene's traffic map, the agents the blueprint places, its looks) mounted on spawns/traffic, built by sim2's
MuJoCo backend. Exits non-zero on any failure; scene_ws.py export runs it under a time limit, so a world that stalls
or fails to build never becomes a pinned export.

usage: live_compose_check.py <scene.usda> [--people 40 --cars 12 --center -2 -8 --near 30]
"""

import argparse
import time
from pathlib import Path

from dimos.packages.sim2.modules.traffic.module import TrafficSimConfig
from dimos.packages.sim2.protocols.scene import scene_usd
from dimos.packages.sim2.protocols.sim import SimulatedRobot, compose_usds
from dimos.packages.sim2_mujoco.modules.mujoco.backend import MujocoBackend
from dimos.packages.sim2_mujoco.modules.mujoco.module import MujocoSimConfig
from dimos.utils.usd_utils.assets import resolve_usd_assets
from dimos.utils.usd_utils.layers import usd_under_namespace

parser = argparse.ArgumentParser()
parser.add_argument("scene", type=Path)
# as the blueprint runs it (m20_sim_dimpi5_loop_traffic)
parser.add_argument("--near", type=float, default=30.0)
parser.add_argument("--center", type=float, nargs=2, default=(-2.0, -8.0))
parser.add_argument("--people", type=int, default=40)
parser.add_argument("--cars", type=int, default=12)
args = parser.parse_args()
from pxr import Sdf  # noqa: E402

SPOT = f"{Sdf.Layer.FindOrOpen(str(args.scene)).defaultPrim}/spawns/traffic"  # the traffic spawn point, as a blueprint mounts it
t0 = time.time()
config = TrafficSimConfig(scene=str(args.scene), people=args.people, cars=args.cars, center=tuple(args.center), near=args.near)
assert config.usd is not None
scene = scene_usd(args.scene)
world = compose_usds([(resolve_usd_assets(scene.usd, str(args.scene.parent)), None), (usd_under_namespace(config.usd.usd, SPOT), SPOT)])
pacing = {name: MujocoSimConfig.model_fields[name].default for name in ("speed", "max_burst_seconds", "resend_tolerance")}
backend = MujocoBackend(world, [SimulatedRobot(SPOT, config.usd, free=False)], **pacing)
backend.step()
print(f"{len(config.traffic().agents)} agents, {backend.model.ngeom} geoms, {time.time() - t0:.0f}s")
