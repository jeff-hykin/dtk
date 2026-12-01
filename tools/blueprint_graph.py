#!/usr/bin/env python3
"""The module/topic graph of a blueprint, as json.

The constellation app normally asks a running dim desktop (`dimos-helm`) for this
over HTTP. Standalone there is no desktop, so the same picture is built straight
from the blueprint the way `dtk run` reads it: every module's `In[...]`/`Out[...]`
annotation, with the blueprint's remappings applied, which is exactly what
decides the topic a stream rides on.

    blueprint_graph.py <blueprint name>
"""

from __future__ import annotations

import argparse
import inspect
import json
import re
import sys


def atom_name(atom) -> str:
    """`.name` is a property on newer branches and absent on older ones."""
    name = getattr(atom, "name", None)
    if isinstance(name, str):
        return name
    instance = getattr(atom, "instance_name", None)
    if isinstance(instance, str):
        return instance
    module = getattr(atom, "module", None)
    return getattr(module, "name", None) or getattr(module, "__name__", "?")


def message_type(value) -> str:
    """`sensor_msgs.Imu`, the way Desktop's catalog names a message type."""
    name = type_name(value)
    parts = (getattr(value, "__module__", "") or "").split(".")
    package = parts[-2] if len(parts) > 1 and parts[-1] == name else parts[-1]
    return f"{package}.{name}" if package and package != "builtins" else name


def type_name(value) -> str:
    return getattr(value, "__name__", None) or str(value)


def source_of(module_class) -> dict:
    try:
        return {
            "file": inspect.getsourcefile(module_class),
            "line": inspect.getsourcelines(module_class)[1],
        }
    except (TypeError, OSError):
        return {}


def short(value) -> str:
    text = re.sub(r" at 0x[0-9a-f]+", "", getattr(value, "__name__", None) or repr(value))
    return text if len(text) <= 80 else text[:77] + "..."


def methods_marked(module_class, marker: str) -> list[str]:
    """The module's own marked methods, leaving out the ones every module inherits."""
    try:
        from dimos.core.module import Module
        inherited = set(dir(Module))
    except ImportError:
        inherited = set()
    return sorted(
        name for name in dir(module_class)
        if not name.startswith("_") and name not in inherited
        and getattr(getattr(module_class, name, None), marker, False)
    )


def resolved_refs(blueprint) -> list[dict]:
    """Which module each module's Spec/module reference lands on, the way the coordinator resolves it."""
    try:
        from dimos.core.coordination.module_coordinator import _resolve_single_ref
    except ImportError:
        return []
    remapping = getattr(blueprint, "remapping_map", {}) or {}
    disabled = set(getattr(blueprint, "disabled_modules_tuple", ()))
    refs = []
    for atom in getattr(blueprint, "active_blueprints", ()):
        for module_ref in getattr(atom, "module_refs", ()):
            spec = remapping.get((atom.name, module_ref.name), module_ref.spec)
            entry = {
                "module": atom.name,
                "ref": module_ref.name,
                "spec": short(module_ref.spec),
                "optional": bool(getattr(module_ref, "optional", False)),
            }
            try:
                target = _resolve_single_ref(atom, module_ref, spec, blueprint, disabled)
            except Exception as error:
                entry["error"] = str(error).split("\n")[0]
                refs.append(entry)
                continue
            if isinstance(target, str):
                entry["target"] = target
            elif target is not None:
                entry["outside"] = short(target)
            refs.append(entry)
    return refs


def build(blueprint, name: str) -> dict:
    modules: dict[str, dict] = {}
    edges: list[dict] = []
    seen: set[tuple] = set()

    atoms = getattr(blueprint, "active_blueprints", None) or getattr(blueprint, "blueprints", ())
    remapping = getattr(blueprint, "remapping_map", {}) or {}

    for atom in atoms:
        module_id = atom_name(atom)
        module_class = getattr(atom, "module", None)
        entry = {
            "id": module_id,
            "label": getattr(module_class, "__name__", module_id),
            "class": f"{getattr(module_class, '__module__', '')}.{getattr(module_class, '__qualname__', module_id)}",
            "doc": (getattr(module_class, "__doc__", "") or "").strip().split("\n")[0],
            "inputs": [],
            "outputs": [],
            # the shape dimos-react's BlueprintGraph takes (the gateway's catalog format)
            "streams": [],
            "rpcs": methods_marked(module_class, "__rpc__"),
            "skills": methods_marked(module_class, "__skill__"),
            "config": {key: short(value) for key, value in (getattr(atom, "kwargs", {}) or {}).items()},
            **source_of(module_class),
        }
        for stream in getattr(atom, "streams", ()):
            topic = remapping.get((module_id, stream.name), stream.name)
            if not isinstance(topic, str):
                continue
            # A renamed stream keeps its declared name and gains `wire`; the
            # frontend draws the pair on the edge so the rename is visible.
            described = {"name": stream.name, "type": type_name(stream.type)}
            if topic != stream.name:
                described["wire"] = topic
            entry["streams"].append({
                "name": stream.name,
                "type": message_type(stream.type),
                "direction": stream.direction,
                "wire": topic,
            })
            for direction, bucket in (("out", "outputs"), ("in", "inputs")):
                if stream.direction not in (direction, "inout"):
                    continue
                entry[bucket].append(described)
                key = (module_id, topic, direction)
                if key in seen:
                    continue
                seen.add(key)
                edges.append({
                    "module": module_id,
                    "topic": topic,
                    "type": type_name(stream.type),
                    "direction": direction,
                    "declared": stream.name if topic != stream.name else None,
                })
        modules[module_id] = entry

    overrides = getattr(blueprint, "global_config_overrides", {}) or {}
    return {
        "blueprint": name,
        "modules": modules,
        "edges": edges,
        "refs": resolved_refs(blueprint),
        "global_config": {key: short(value) for key, value in overrides.items()},
        "disabled": [short(each) for each in getattr(blueprint, "disabled_modules_tuple", ())],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("blueprint")
    arguments = parser.parse_args()

    from dimos.core.coordination.blueprints import autoconnect
    from dimos.robot.get_all_blueprints import get_by_name_or_exit

    try:
        blueprint = autoconnect(get_by_name_or_exit(arguments.blueprint))
        # newer dimos composes into a MetaBlueprint whose choices resolve to a plain Blueprint
        if hasattr(blueprint, "solidify"):
            blueprint = blueprint.solidify()
    except SystemExit:
        # get_by_name_or_exit already said why; report it as data rather than
        # letting the exit code be the only thing the caller sees.
        print(json.dumps({
            "blueprint": arguments.blueprint,
            "modules": {},
            "edges": [],
            "unknown": True,
        }))
        return
    except Exception as error:
        print(f"blueprint_graph: {error}", file=sys.stderr)
        print(json.dumps({
            "blueprint": arguments.blueprint,
            "modules": {},
            "edges": [],
            "unknown": True,
        }))
        return

    print(json.dumps(build(blueprint, arguments.blueprint)))


if __name__ == "__main__":
    main()
