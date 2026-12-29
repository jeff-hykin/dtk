"""Run one recording2sim script: `dtk r2s <group>/<script> [args...]`, `dtk r2s --list`.

The scripts sit beside this file, one folder per group (core, label, model, sky, traffic, verify),
and import each other across those folders. This only finds the script and execs it under the same
python, so the script sees exactly what it would see run directly.
`--manifest` prints files.json (every file dtk must download), rerun it after adding or removing a file.
"""

import ast
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SKIP_DIRS = {"__pycache__", ".ruff_cache"}
SKIP_FILES = {"r2s.py", "files.json", "MUJOCO_LOG.TXT", ".DS_Store"}


def every_file():
    for path in sorted(HERE.rglob("*")):
        rel = path.relative_to(HERE)
        if path.is_file() and not (SKIP_DIRS & set(rel.parts)) and path.name not in SKIP_FILES and path.suffix != ".pyc":
            yield rel


def runnable():
    return [rel for rel in every_file() if len(rel.parts) >= 2 and rel.suffix in {".py", ".sh"}]


def name_of(rel):
    return str(rel.with_suffix(""))


def summary_of(rel):
    text = (HERE / rel).read_text(errors="replace")
    line = ""
    if rel.suffix == ".py":
        try:
            line = (ast.get_docstring(ast.parse(text)) or "").strip().split("\n")[0]
        except SyntaxError:
            line = ""
    else:
        comments = [each[1:].strip() for each in text.splitlines()[1:6] if each.startswith("#")]
        line = comments[0] if comments else ""
    return line[:110] + ("..." if len(line) > 110 else "")


def usage():
    print("usage: dtk r2s <group>/<script> [args...]   (e.g. dtk r2s verify/ground_crack_check --help)")
    print("       dtk r2s --python PY <group>/<script> [args...]   under another python (e.g. the YOLO venv)")
    print("       dtk r2s --list                      every script, with the first line of its docstring")


def main():
    args = sys.argv[1:]
    if not args or args[0] in {"-h", "--help"}:
        usage()
        return 0
    if args[0] == "--manifest":
        print(json.dumps([f"tools/recording2sim/{rel}" for rel in every_file()], indent=4))
        return 0
    if args[0] == "--list":
        scripts = runnable()
        width = max(len(name_of(rel)) for rel in scripts)
        for rel in scripts:
            print(f"{name_of(rel):<{width}}  {summary_of(rel)}")
        return 0
    python = sys.executable
    if args[0] == "--python" and len(args) >= 3:
        # a script that needs another environment (the YOLO venv for labelling): run it under that python instead
        python, args = args[1], args[2:]
    wanted, rest = args[0], args[1:]
    matches = [rel for rel in runnable() if name_of(rel) == wanted or str(rel) == wanted]
    if not matches:
        stem = Path(wanted).stem
        near = [name_of(rel) for rel in runnable() if len(stem) >= 3 and (stem in rel.stem or rel.stem in stem)]
        print(f"dtk r2s: no script {wanted!r}", file=sys.stderr)
        if near:
            print(f"     did you mean: {', '.join(near[:6])}", file=sys.stderr)
        print("     dtk r2s --list shows them all", file=sys.stderr)
        return 2
    script = HERE / matches[0]
    if script.suffix == ".sh":
        # the shell scripts take the python as $PY; give them this one
        os.execvpe("bash", ["bash", str(script), *rest], {**os.environ, "PY": python})
    os.execv(python, [python, str(script), *rest])


if __name__ == "__main__":
    sys.exit(main())
