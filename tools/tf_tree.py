#!/usr/bin/env python3
"""`tf_tree.py path.py[:name]`: the tf tree each blueprint declares (TfModule tf_edges, HardwareModule USD + mount, an adapter table for the rest), per combination of its choices, as json; nothing runs."""

from __future__ import annotations

import dataclasses
import json
import re
import sys
import typing
from collections import defaultdict
from pathlib import Path

# A file's choices multiply; past this many combinations the rest are left out (and the page says so).
MAX_COMBINATIONS = 64

# Parent roles that hold an estimate (where the robot is), not a fixed or measured offset.
ESTIMATE_ROLES = {"map", "odom", "world", "premap"}
# Classes whose tf is an estimate whatever their roles are called.
ESTIMATE_CLASSES = {"SimSlam", "OdomTf", "DimSlam", "PremapModule", "FastLio2", "PointLio"}


def _airy(config):
    parent = getattr(config, "mount_parent_frame_id", None)
    return [(parent, config.frame_id, "static")] if parent else []


def _yesense(config):
    return [(config.parent_frame_id, config.frame_id, "static")] if config.frame_id else []


def _rockchip_cameras(config):
    # rust/src/geometry.rs: base_link -> <name>_link -> <name>_optical, the names fixed in the driver
    return [
        edge
        for name in ("front_camera", "rear_camera")
        for edge in (("base_link", f"{name}_link", "static"), (f"{name}_link", f"{name}_optical", "static"))
    ]


def _dim_slam(config):
    return [(config.odom_frame_id, config.output_frame_id, "estimate")] if getattr(config, "publish_tf", True) else []


def _premap(config):
    # relocalization/module.py: world -> map frame, and world -> map too when the premap's frame is apart from it
    map_frame = config.map_frame or "map"
    edges = [(config.world_frame, map_frame, "estimate")]
    if "map" not in (config.world_frame, map_frame):
        edges.append((config.world_frame, "map", "estimate"))
    return edges


def _go2_connection(config):
    # go2/connection.py _odom_to_tf: odometry's frame -> base_link, then the camera, under frame_id_prefix
    if not getattr(config, "publish_tf", True):
        return []
    prefix = getattr(config, "frame_id_prefix", None)
    name = lambda frame: f"{prefix}/{frame}" if prefix else frame
    return [
        (config.odom_frame_id, name("base_link"), "estimate"),
        (name("base_link"), name("camera_link"), "static"),
        (name("camera_link"), name("camera_optical"), "static"),
    ]


# Modules that put tf out from plain config fields instead of declaring tf_edges: class name -> (config -> edges).
ADAPTERS = {
    "Airy": _airy,
    "YesenseImu": _yesense,
    "RockchipH264Cameras": _rockchip_cameras,
    "DimSlam": _dim_slam,
    "PremapModule": _premap,
    "GO2Connection": _go2_connection,
}


def short(value) -> str:
    text = re.sub(r" at 0x[0-9a-f]+", "", getattr(value, "__name__", None) or repr(value))
    return text if len(text) <= 120 else text[:117] + "..."


def config_class(module):
    try:
        return typing.get_type_hints(module).get("config")
    except Exception:
        return getattr(module, "__annotations__", {}).get("config")


def config_of(atom):
    """The module's config as it will be built (test_m20's way): its defaults filled, under its instance name."""
    cls = config_class(atom.module)
    if cls is None:
        return None
    return cls(**{**atom.kwargs, "instance_name": atom.name})


def adapter_config(atom):
    """The config an adapter reads fields from; one that needs the machine (a robot's ip, ...) is read unvalidated, defaults filled."""
    try:
        return config_of(atom)
    except Exception:
        return config_class(atom.module).model_construct(**{**atom.kwargs, "instance_name": atom.name})


def usd_label(usd) -> tuple[str, str]:
    """(file name, full path) of a hardware USD."""
    source = getattr(usd, "source_path", None)
    if source is not None:
        return source.name, str(source)
    match = re.search(r'defaultPrim = "([^"]+)"', getattr(usd, "usd", "") or "")
    name = f"{match[1] if match else 'inline'}.usda"
    root = getattr(usd, "asset_root", None)
    return name, str(root / name) if root else name


def tf_streams(atom, blueprint):
    remapping = getattr(blueprint, "remapping_map", {}) or {}
    return [
        {"name": stream.name, "direction": stream.direction, "topic": remapping.get((atom.name, stream.name), stream.name)}
        for stream in atom.streams
        if stream.name in ("tf", "tf_static") and stream.direction != "in"
    ]


def hardware_edges(atom, offered):
    from dimos.hardware.hardware_module import dynamic_tf_edges, hardware_usd

    module = atom.module
    config = config_class(module).model_validate(atom.kwargs)
    frames = module.frame_ids_of(atom)
    namespace = atom.name.rpartition("/")[0]
    usd_name, usd_path = usd_label(config.usd)
    usd = hardware_usd(config.usd, config.tf_frames_local, module.mounts)
    owned, _ = dynamic_tf_edges(usd, module.dynamic_tf_joint_names(config))
    moving = {(frames[parent], frames[child]) for parent, child in owned}
    edges = []
    for parent, child in sorted(module.edge_ids_of(atom)):
        edge = {"parent": parent, "child": child}
        # the mount: the namespace (the mount's frame) to its top frame, or to its odometry frame for a sim body
        if config.attached_to is not None and parent == namespace:
            holder = offered.get(namespace)
            edge.update(kind="mount", usd=usd_name, usd_path=usd_path, mount=config.attached_to)
            if holder:
                edge.update(mount_prim=holder["prim"], mount_usd=holder["usd"], mount_module=holder["module"])
        else:
            edge.update(kind="usd", usd=usd_name, usd_path=usd_path, moving=(parent, child) in moving)
        edges.append(edge)
    return edges


def tf_module_edges(atom):
    """A plain TfModule's declared edges as frame ids, through its own edge_ids_of (its config's defaults filled in)."""
    config = config_of(atom)
    filled = {**atom.kwargs, **{key: getattr(config, key) for key in ("tf_frames_local", "tf_frames_global", "tf_edges", "skip_tf_checks")}}
    try:
        filled_atom = dataclasses.replace(atom, kwargs=filled)
    except Exception:
        from types import SimpleNamespace
        filled_atom = SimpleNamespace(**{**vars(atom), "kwargs": filled, "name": atom.name})
    ids = atom.module.edge_ids_of(filled_atom)
    frames = atom.module.frame_ids_of(filled_atom)
    by_ids = {(frames[parent], frames[child]): (parent, child) for parent, child in config.tf_edges}
    edges = []
    for parent, child in sorted(ids):
        roles = by_ids.get((parent, child), ("", ""))
        estimate = (
            atom.module.__name__ in ESTIMATE_CLASSES
            or roles[0] in ESTIMATE_ROLES
            or roles[0] in config.tf_frames_global
        )
        edges.append({
            "parent": parent,
            "child": child,
            "kind": "estimate" if estimate else "static",
            "roles": list(roles),
            "skip_tf_checks": bool(config.skip_tf_checks),
        })
    return edges


def mounts_offered(atoms) -> dict:
    """Each mount frame on tf -> the HardwareModule offering it and the prim in its USD."""
    try:
        from dimos.hardware.hardware_module import HardwareModule
    except ImportError:
        return {}
    offered = {}
    for atom in atoms:
        if not issubclass(atom.module, HardwareModule):
            continue
        namespace = atom.name.rpartition("/")[0]
        try:
            usd_name = usd_label(config_class(atom.module).model_validate(atom.kwargs).usd)[0]
        except Exception:
            usd_name = "?"
        for name, prim in atom.module.mounts.roles().items():
            offered[f"{namespace}/{name}" if namespace else name] = {"prim": prim, "usd": usd_name, "module": atom.name}
    return offered


def tree(blueprint) -> dict:
    try:
        from dimos.core.tf_module import TfModule
    except ImportError:
        TfModule = None
    try:
        from dimos.hardware.hardware_module import HardwareModule
    except ImportError:
        HardwareModule = None

    atoms = list(getattr(blueprint, "active_blueprints", None) or getattr(blueprint, "blueprints", ()))
    offered = mounts_offered(atoms)
    edges, modules, undeclared, errors = [], [], [], []
    for atom in atoms:
        module = atom.module
        streams = tf_streams(atom, blueprint)
        entry = {"name": atom.name, "class": module.__name__, "path": f"{module.__module__}.{module.__qualname__}", "tf_streams": streams}
        found = None
        try:
            if HardwareModule and issubclass(module, HardwareModule):
                entry["declares"] = "usd"
                found = hardware_edges(atom, offered)
            elif TfModule and issubclass(module, TfModule):
                entry["declares"] = "tf_edges"
                found = tf_module_edges(atom)
            elif module.__name__ in ADAPTERS:
                entry["declares"] = "adapter"
                found = [
                    {"parent": parent, "child": child, "kind": kind}
                    for parent, child, kind in ADAPTERS[module.__name__](adapter_config(atom))
                ]
            elif streams:
                entry["declares"] = "nothing"
                undeclared.append({"module": atom.name, "class": module.__name__, "streams": streams})
        except Exception as error:
            entry["error"] = f"{type(error).__name__}: {' '.join(str(error).splitlines()[:3])}"
            errors.append({"module": atom.name, "class": module.__name__, "error": entry["error"]})
        if found is not None:
            for edge in found:
                edge.update(module=atom.name, module_class=module.__name__, declared_by=entry["declares"])
            edges.extend(found)
            entry["edges"] = len(found)
        if found is not None or streams or "error" in entry:
            modules.append(entry)
    return {
        "edges": edges,
        "modules": modules,
        "undeclared": undeclared,
        "errors": errors,
        "problems": problems(edges),
        "mounts": sorted(offered),
    }


def problems(edges) -> dict:
    parents = defaultdict(lambda: defaultdict(list))
    for edge in edges:
        parents[edge["child"]][edge["parent"]].append(edge["module"])
    # tf is fine while any two frames are joined by one path: an edge that joins two already-joined frames makes a second
    links = defaultdict(set)
    group = {}

    def find(frame):
        while group.setdefault(frame, frame) != frame:
            group[frame] = group[group[frame]]
            frame = group[frame]
        return frame

    def path(start, end):
        came = {start: None}
        queue = [start]
        while queue:
            frame = queue.pop(0)
            if frame == end:
                break
            for other in links[frame]:
                if other not in came:
                    came[other] = frame
                    queue.append(other)
        frames = [end]
        while came.get(frames[-1]) is not None:
            frames.append(came[frames[-1]])
        return frames[::-1]

    multiple_paths = []
    for parent, child in sorted({(edge["parent"], edge["child"]) for edge in edges}):
        if find(parent) == find(child):
            multiple_paths.append(
                {"edge": [parent, child], "modules": parents[child][parent], "other_path": path(parent, child)}
            )
        else:
            group[find(parent)] = find(child)
        links[parent].add(child)
        links[child].add(parent)
    shared = [
        {"parent": parent, "child": child, "modules": names}
        for child, by_parent in sorted(parents.items()) for parent, names in by_parent.items() if len(set(names)) > 1
    ]
    # roots: frames no edge hangs under; the one holding the most frames is the expected top
    frames = {edge["parent"] for edge in edges} | {edge["child"] for edge in edges}
    children = defaultdict(set)
    for edge in edges:
        children[edge["parent"]].add(edge["child"])

    def size(root, seen):
        stack, count = [root], 0
        while stack:
            frame = stack.pop()
            if frame in seen:
                continue
            seen.add(frame)
            count += 1
            stack.extend(children[frame])
        return count

    roots = sorted(frame for frame in frames if frame not in parents)
    sizes = {root: size(root, set()) for root in roots}
    top = max(roots, key=lambda root: sizes[root]) if roots else None
    reached = set()
    for root in roots:
        size(root, reached)
    return {
        "multiple_paths": multiple_paths,
        "shared_edges": shared,
        "top": top,
        "extra_roots": [{"frame": root, "frames": sizes[root]} for root in roots if root != top],
        # frames on a loop never reached from a root
        "cycle_frames": sorted(frames - reached),
    }


def combinations(blueprint) -> tuple[list[dict], dict, bool]:
    """Every combination of the active choices ({name: option}), the choices themselves, and whether the cap cut them."""
    try:
        from dimos.core.coordination.blueprints import ChoiceAtom, MetaBlueprint
    except ImportError:
        return [{}], {}, False
    choices = {}

    def active(part, picked, found):
        """The first unpicked active choice under picked, or None when every active one is picked."""
        if isinstance(part, MetaBlueprint):
            for child in part.blueprints:
                result = active(child, picked, found)
                if result is not None:
                    return result
            return None
        if isinstance(part, ChoiceAtom):
            choices[part.name] = {"options": list(part.choices), "default": part.default}
            if part.name not in picked:
                return part
            return active(part.choices[picked[part.name]], picked, found)
        return None

    done, pending, cut = [], [{}], False
    while pending:
        picked = pending.pop(0)
        choice = active(blueprint, picked, None)
        if choice is None:
            done.append(picked)
            continue
        if len(done) + len(pending) + len(choice.choices) > MAX_COMBINATIONS:
            cut = True
            # past the cap, only the default (or first) option is followed
            pending.append({**picked, choice.name: choice.default or next(iter(choice.choices))})
            continue
        pending.extend({**picked, choice.name: option} for option in choice.choices)
    return done, choices, cut


def blueprint_trees(name, blueprint) -> dict:
    from dimos.core.coordination.blueprints import autoconnect

    composed = autoconnect(blueprint)
    if not hasattr(composed, "solidify"):
        return {"blueprint": name, "choices": {}, "trees": [{"choices": {}, **tree(composed)}], "cut": False}
    combos, choices, cut = combinations(composed)
    trees = []
    for picked in combos:
        try:
            trees.append({"choices": picked, **tree(composed.solidify(choices=picked))})
        except Exception as error:
            trees.append({"choices": picked, "error": f"{type(error).__name__}: {error}", "edges": [], "modules": [], "undeclared": [], "errors": []})
    return {"blueprint": name, "choices": choices, "trees": trees, "cut": cut, "max_combinations": MAX_COMBINATIONS}


def from_file(target: str) -> dict:
    """`path.py` (every blueprint it defines) or `path.py:name` (one, underscore names included)."""
    import ast
    import importlib
    import importlib.util

    path, _, wanted = target.partition(".py:")
    path = Path(path if path.endswith(".py") else f"{path}.py").resolve()
    # imported as the package module it is, so its relative imports work; the repo root holds pyproject.toml
    root = next((parent for parent in path.parents if (parent / "pyproject.toml").exists()), Path.cwd().resolve())
    try:
        dotted = ".".join(path.relative_to(root).with_suffix("").parts)
        sys.path.insert(0, str(root))
        module = importlib.import_module(dotted)
    except ValueError:
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    defined = {
        each.id for node in ast.parse(path.read_text()).body if isinstance(node, (ast.Assign, ast.AnnAssign))
        for each in (node.targets if isinstance(node, ast.Assign) else [node.target]) if isinstance(each, ast.Name)
    }
    found = {
        name: value for name, value in vars(module).items()
        if name in defined and hasattr(value, "blueprints") and (hasattr(value, "solidify") or hasattr(value, "active_blueprints"))
    }
    if wanted:
        if wanted not in found:
            print(f"tf_tree: {path} has no blueprint named {wanted} (it has: {', '.join(found) or 'none'})", file=sys.stderr)
            return {"file": str(path), "blueprints": [], "unknown": True}
        found = {wanted: found[wanted]}
    blueprints = []
    for name, blueprint in found.items():
        try:
            blueprints.append(blueprint_trees(name, blueprint))
        except Exception as error:
            blueprints.append({"blueprint": name, "error": f"{type(error).__name__}: {error}", "choices": {}, "trees": []})
    return {"file": str(path), "blueprints": blueprints}


def main() -> None:
    if len(sys.argv) != 2 or ".py" not in sys.argv[1]:
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    import warnings
    warnings.simplefilter("ignore")
    print(json.dumps(from_file(sys.argv[1])))


if __name__ == "__main__":
    main()
