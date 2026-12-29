"""World Builder's spline_builder (dimensionalOS/dim-world-builder, cooker/spline_builder): the generic spline core
(`core`), the road kind (`rk`) and the sidewalk kind (`sk`) recording2sim builds its streets with, imported from a
World Builder checkout rather than copied: $DIM_WORLD_BUILDER, else ~/repos/dim-world-builder, else the first
~/repos/dim-world-builder* checkout that has it.

    from world_builder import core, rk, sk
"""
from __future__ import annotations

import os
import sys
from pathlib import Path


def checkout():
    """The World Builder checkout whose cooker/ holds spline_builder."""
    repos = Path.home() / "repos"
    tries = [Path(os.environ["DIM_WORLD_BUILDER"])] if os.environ.get("DIM_WORLD_BUILDER") else []
    tries += [repos / "dim-world-builder"] + sorted(repos.glob("dim-world-builder*"))
    for t in tries:
        if (t / "cooker" / "spline_builder" / "spline_kit.py").exists():
            return t
    raise SystemExit("World Builder's spline_builder not found: clone dimensionalOS/dim-world-builder and set DIM_WORLD_BUILDER to it")


sys.path.insert(0, str(checkout() / "cooker"))
from spline_builder import road_kit as rk, sidewalk_kit as sk, spline_kit as core  # noqa: E402,F401
