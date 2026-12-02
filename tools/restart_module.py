"""Restart one module of the running dimos blueprint in place, with new config, without restarting the blueprint.

  dtk restart_module NAME [field=value ...] [--no-reload]

NAME is an instance name (e.g. go2connection, robot0/go2connection) or a class name (GO2Connection).
field=value pairs are merged over the module's config (values are parsed as JSON when they can be, else kept as text).
The module's source file is reloaded first, so code edits apply too; --no-reload skips that.
Native (Rust/C++) modules too: their binary is relaunched with the new config; pass auto_build=true when the
native source changed so it rebuilds. Docker-deployed modules can't be restarted in place.
"""

import json
import sys

from dimos.porcelain.dimos import Dimos


def main() -> None:
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help"):
        print(__doc__)
        return
    reload_source = "--no-reload" not in args
    args = [arg for arg in args if arg != "--no-reload"]
    target, pairs = args[0], args[1:]
    config = {}
    for pair in pairs:
        if "=" not in pair:
            sys.exit(f"restart_module: expected field=value, got {pair!r}")
        key, value = pair.split("=", 1)
        try:
            config[key] = json.loads(value)
        except json.JSONDecodeError:
            config[key] = value
    dimos = Dimos.connect()
    modules = dimos.list_modules()
    names = [module.instance_name or module.name for module in modules]
    matches = [name for name, module in zip(names, modules) if target in (name, module.class_name, module.name)]
    if len(matches) != 1:
        found = "no module" if not matches else f"{len(matches)} modules ({', '.join(matches)})"
        sys.exit(f"restart_module: {found} named {target!r} is running. Running: {', '.join(sorted(names))}")
    dimos.restart_instance(matches[0], reload_source=reload_source, config=config or None)
    print(f"restarted {matches[0]}" + (f" with {json.dumps(config)}" if config else ""))


if __name__ == "__main__":
    main()
