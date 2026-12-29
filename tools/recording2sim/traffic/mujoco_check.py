"""The aic_loop1 traffic in MuJoCo on the real scene (no bus): TrafficSim's loop over a stepped MujocoBackend for N s; plots the bodies' trails as MuJoCo has them and checks they follow the runtime."""
import asyncio, math, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.path.insert(0, str(Path.home() / "repos/dimos_wt/sim2_recorded_env/dimos/packages/sim2/modules/traffic"))
import test_module as harness  # its _SteppedWorld
from dimos.packages.sim2.modules.traffic import module as traffic_module
from dimos.packages.sim2.modules.traffic.module import TrafficSim, TrafficSimConfig
from dimos.packages.sim2.protocols.sim import SimulatedRobot, compose_usds
from dimos.packages.sim2.protocols.scene import scene_usd
from dimos.packages.sim2.traffic.plot import plot_map
from dimos.packages.sim2.traffic.map import TrafficMap
from dimos.packages.sim2_mujoco.modules.mujoco.backend import MujocoBackend
from dimos.utils.usd_utils.layers import usd_under_namespace
from dimos.utils.usd_utils.assets import resolve_usd_assets

# usage: mujoco_check.py <seconds> <out.png> [scene.usda]
SCENE = Path(sys.argv[3]) if len(sys.argv) > 3 else Path.home() / "repos/dimos_wt/sim2_recorded_env/data/dimpi5_loop_traffic_local/scene.usda"
SPOT = "dimpi5_loop/spawns/traffic"
SECONDS = float(sys.argv[1]) if len(sys.argv) > 1 else 60.0
OUT = Path(sys.argv[2])
config = dict(scene=str(SCENE), center=(0.0, 0.0), near=60.0, seed=0)
t0 = time.time()
usd = TrafficSimConfig(**config).usd
scene = scene_usd(SCENE)
world_usd = compose_usds([(resolve_usd_assets(scene.usd, str(SCENE.parent)), None), (usd_under_namespace(usd.usd, SPOT), SPOT)])
backend = MujocoBackend(world_usd, [SimulatedRobot(SPOT, usd, free=False)], **harness.PACING)
print(f"world built in {time.time() - t0:.0f} s", flush=True)
sim = TrafficSim(instance_name=f"{SPOT}/trafficsim", attached_to="traffic", **config)
sim._tf = SimpleNamespace(publish=lambda *e: None, dispose=lambda: None)
traffic_module.world_action = lambda world, *commands: list(commands)
sim.world_actions.publish = lambda commands: backend.apply(commands)
world = harness._SteppedWorld(backend, SPOT, SECONDS)
sim._world = world
agents = sim._traffic.agents
trails = {a.name: [] for a in agents}
errors = []
orig_ticks = world.ticks
async def ticks(rate):
    async for t in orig_ticks(rate):
        for a in agents:
            p = backend.data.body(f"{SPOT}/{a.name}").xpos
            trails[a.name].append(p[:2].copy())
            errors.append(math.dist(p[:2], a.xy))
        yield t
world.ticks = ticks
t1 = time.time()
asyncio.run(sim._run())
print(f"{len(agents)} agents, {SECONDS:.0f} s of world time in {time.time() - t1:.0f} s wall; "
      f"body vs runtime: median {np.median(errors[len(agents)*40:]):.3f} m, 99% {np.percentile(errors[len(agents)*40:], 99):.3f} m", flush=True)
moved = [math.dist(t[0], t[-1]) for t in trails.values()]
print(f"moved: median {np.median(moved):.1f} m, modes {sorted({a.mode for a in agents})}")
kinds = {a.name: ("car" if a.kind == "car" else "group" if a.group >= 0 else "jogger" if a.mode == "jog" else "pedestrian") for a in agents}
plot_map(TrafficMap.from_usd(SCENE), OUT, trails={n: (kinds[n], np.array(t)) for n, t in trails.items()}, region=(-60, -60, 60, 60),
         title=f"MuJoCo: {len(agents)} agents' bodies over {SECONDS:.0f} s of world time (people pink/purple, cars green)")
sim.stop()
