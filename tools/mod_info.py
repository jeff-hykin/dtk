#!/usr/bin/env python3
"""Info on dimos modules from source (AST only, nothing imported), and a scan for streams that will not connect.

  dtk mod_info NAME [NAME ...]            module(s): file, inputs, outputs (name: Type; IO[T] counts as both), rpc + public
                                         methods, child processes, file reads and file writes (calls in its file, by AST)
  dtk mod_info --scan BLUEPRINT_FILE.py   every module the file references, with its .remappings() applied
  dtk mod_info --scan --modules A,B,C     those modules together
  dtk mod_info --scan --all               every module in the repo (noisy: shows each stream with no partner)
  dtk mod_info --json-all                 every module's file, inputs and outputs as JSON
  options: --repo PATH (default: the git repo of the cwd, else ~/repos/dimos)

Streams connect by (name after remapping, type) (module_coordinator._connect_streams). The scan reports:
  TYPE MISMATCH  an input and an output share a name but not a type: they will not connect
  NO PRODUCER    an input no module in the set outputs (same name and type): it never receives anything
  NO CONSUMER    an output no module in the set takes (info: fine for outputs meant for recording/viz)
"""

import ast
import json
import re
import subprocess
import sys
from pathlib import Path

STREAM_KINDS = {"In": "inputs", "Out": "outputs"}
BASES = ("Module", "NativeModule", "ModuleBase")


def source_roots(root: Path) -> list[Path]:
    """The folders holding a `dimos` package: the repo itself, or each packages/<name>/python of the split layout."""
    return [root] + sorted(path.parent for path in root.glob("packages/*/python/dimos") if path.is_dir())


def repo_root(arg: str | None) -> Path:
    if arg:
        return Path(arg).expanduser().resolve()
    try:
        top = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=True).stdout.strip()
        if any((source / "dimos" / "core").is_dir() for source in source_roots(Path(top))):
            return Path(top)
    except Exception:
        pass
    return Path.home() / "repos" / "dimos"


def type_text(node: ast.AST) -> str:
    return ast.unparse(node)


def stream_of(annotation: ast.AST) -> tuple[str, str] | None:
    """('inputs'|'outputs', type) for an In[T] / Out[T] annotation (also dimos.core.In[T] and 'In[T]' strings)."""
    if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
        try:
            annotation = ast.parse(annotation.value, mode="eval").body
        except SyntaxError:
            return None
    if not isinstance(annotation, ast.Subscript):
        return None
    head = annotation.value
    name = head.attr if isinstance(head, ast.Attribute) else head.id if isinstance(head, ast.Name) else None
    if name in STREAM_KINDS:
        return STREAM_KINDS[name], type_text(annotation.slice)
    if name == "IO":
        return "both", type_text(annotation.slice)
    return None


def is_test_file(path: Path) -> bool:
    return bool(re.search(r"(^|/)(test_[^/]*|[^/]*_test)\.py$|(^|/)tests?/", path.as_posix()))


def has_decorator(fn: ast.FunctionDef | ast.AsyncFunctionDef, name: str) -> bool:
    for d in fn.decorator_list:
        d = d.func if isinstance(d, ast.Call) else d
        if (isinstance(d, ast.Name) and d.id == name) or (isinstance(d, ast.Attribute) and d.attr == name):
            return True
    return False


class Index:
    """Every class in the repo's dimos/ tree: name -> [(file, ClassDef)], a module's own top-level class first."""

    def __init__(self, root: Path):
        self.root = root
        self.classes: dict[str, list[tuple[Path, ast.ClassDef]]] = {}
        self.imports: dict[Path, dict[str, tuple[str, str]]] = {}
        top_level = set()
        self.sources = source_roots(root)
        for path in (path for source in self.sources for path in (source / "dimos").rglob("*.py")):
            if "node_modules" in path.parts or ".venv" in path.parts:
                continue
            try:
                tree = ast.parse(path.read_text(errors="replace"))
            except SyntaxError:
                continue
            top_level.update(id(node) for node in tree.body if isinstance(node, ast.ClassDef))
            # local name -> (module, name there), so a base resolves to the class its file imports
            self.imports[path] = {(alias.asname or alias.name): (node.module, alias.name)
                                  for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module
                                  for alias in node.names}
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef):
                    self.classes.setdefault(node.name, []).append((path, node))
        # a name's own class: a top-level class outside tests, not a test's stub of the same name
        for entries in self.classes.values():
            entries.sort(key=lambda entry: (id(entry[1]) not in top_level, is_test_file(entry[0].relative_to(root))))

    def bases(self, cls: ast.ClassDef) -> list[str]:
        return [b.attr if isinstance(b, ast.Attribute) else b.id if isinstance(b, ast.Name) else type_text(b) for b in cls.bases]

    def resolve(self, path: Path, name: str) -> tuple[Path, ast.ClassDef] | None:
        """The class `name` means inside file `path`: defined there, else imported from that module, else the name's own class."""
        entries = self.classes.get(name, [])
        here = [entry for entry in entries if entry[0] == path]
        if here:
            return here[0]
        module, original = self.imports.get(path, {}).get(name, (None, name))
        if module:
            module_paths = [source / module.replace(".", "/") for source in self.sources]
            candidates = {path for module_path in module_paths for path in (module_path.with_suffix(".py"), module_path / "__init__.py")}
            source = [entry for entry in self.classes.get(original, []) if entry[0] in candidates]
            if source:
                return source[0]
            if module.split(".")[0] != "dimos":
                return None
        entries = self.classes.get(original, [])
        return entries[0] if entries else None

    def is_module_class(self, path: Path, cls: ast.ClassDef, seen=None) -> bool:
        """Subclasses Module / NativeModule / ModuleBase, directly or through classes in the repo."""
        seen = seen or set()
        if id(cls) in seen:
            return False
        seen.add(id(cls))
        for base in self.bases(cls):
            if base in BASES:
                return True
            parent = self.resolve(path, base)
            if parent and self.is_module_class(*parent, seen):
                return True
        return False

    def is_module(self, name: str) -> bool:
        return name in BASES or (name in self.classes and self.is_module_class(*self.classes[name][0]))

    def info(self, name: str) -> dict | None:
        return self.class_info(*self.classes[name][0]) if name in self.classes else None

    def class_info(self, path: Path, cls: ast.ClassDef) -> dict:
        """Streams and methods of a module class, with those inherited from module classes in the repo."""
        out = {"name": cls.name, "file": f"{path.relative_to(self.root)}:{cls.lineno}", "bases": self.bases(cls),
               "inputs": {}, "outputs": {}, "rpc": [], "methods": [], "inherited_from": []}
        for base in self.bases(cls):
            parent = None if base in BASES else self.resolve(path, base)
            if parent and self.is_module_class(*parent):
                out["inherited_from"].append(base)
                parent_info = self.class_info(*parent)
                for k in ("inputs", "outputs"):
                    out[k].update(parent_info[k])
        for node in cls.body:
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                s = stream_of(node.annotation)
                if s:
                    # IO[T] is both an input and an output of type T
                    for kind in (("inputs", "outputs") if s[0] == "both" else (s[0],)):
                        out[kind][node.target.id] = s[1]
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = [a.arg for a in node.args.args if a.arg != "self"]
                sig = f"{node.name}({', '.join(args)})"
                if has_decorator(node, "rpc"):
                    out["rpc"].append(sig)
                elif not node.name.startswith("_"):
                    out["methods"].append(sig)
        out["effects"] = effects(path, cls, self)
        out["launches"] = native_launch(cls, self)
        return out


NATIVE_BOILERPLATE = {"executable", "build_command", "source_dir", "extra_args", "extra_env", "cwd", "session",
                      "shutdown_timeout", "log_format", "auto_build", "stdin_config", "cli_exclude", "cli_name_override"}
PROCESS = {"subprocess.run", "subprocess.Popen", "subprocess.call", "subprocess.check_call", "subprocess.check_output",
           "subprocess.getoutput", "subprocess.getstatusoutput", "os.system", "os.popen", "os.fork", "os.forkpty",
           "multiprocessing.Process", "mp.Process", "asyncio.create_subprocess_exec", "asyncio.create_subprocess_shell",
           "pexpect.spawn", "pty.spawn"}
PROCESS_PREFIX = ("os.exec", "os.spawn", "os.posix_spawn")
READ = {"json.load", "pickle.load", "yaml.safe_load", "yaml.load", "np.load", "np.fromfile", "np.loadtxt", "numpy.load",
        "cv2.imread", "Image.open", "torch.load", "os.listdir", "os.scandir", "os.walk", "glob.glob", "tomllib.load",
        "pd.read_csv", "open3d.io.read_point_cloud", "o3d.io.read_point_cloud", "trimesh.load"}
READ_METHODS = {"read_text", "read_bytes", "iterdir", "glob", "rglob"}
WRITE = {"json.dump", "pickle.dump", "yaml.dump", "yaml.safe_dump", "np.save", "np.savez", "np.savetxt", "numpy.save",
         "cv2.imwrite", "torch.save", "os.makedirs", "os.mkdir", "os.remove", "os.unlink", "os.rename", "os.replace",
         "os.rmdir", "shutil.copy", "shutil.copy2", "shutil.copyfile", "shutil.copytree", "shutil.move", "shutil.rmtree",
         "o3d.io.write_point_cloud", "open3d.io.write_point_cloud"}
# not "replace": str.replace is everywhere and Path.replace is rare
WRITE_METHODS = {"write_text", "write_bytes", "mkdir", "touch", "unlink", "rename", "tofile", "rmdir"}
BOTH = {"sqlite3.connect", "SqliteStore", "shelve.open", "h5py.File", "zarr.open", "tempfile.NamedTemporaryFile",
        "tempfile.mkdtemp", "tempfile.TemporaryDirectory"}


def dotted(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        inner = dotted(node.value)
        return f"{inner}.{node.attr}" if inner else node.attr
    return ""


def open_kind(call: ast.Call) -> str:
    """'read', 'write' or 'read/write' from open()'s mode (positional 2nd or mode=); unknown modes count as both."""
    mode = call.args[1] if len(call.args) > 1 else next((k.value for k in call.keywords if k.arg == "mode"), None)
    if mode is None:
        return "read"
    if not (isinstance(mode, ast.Constant) and isinstance(mode.value, str)):
        return "read/write"
    m = mode.value
    writes = any(c in m for c in "wax")
    return "read/write" if writes and ("+" in m or "r" in m) else "write" if writes else "read/write" if "+" in m else "read"


def effects(path: Path, cls: ast.ClassDef, index: "Index") -> list[tuple[str, str]]:
    """(kind, 'file:line  code  [where]') for every child process, file read and file write call in the module's file."""
    root = index.root
    tree = ast.parse(path.read_text(errors="replace"))
    lines = path.read_text(errors="replace").splitlines()
    inside = {id(n) for n in ast.walk(cls)}
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = dotted(node.func)
        method = node.func.attr if isinstance(node.func, ast.Attribute) else ""
        kind = None
        if name in PROCESS or name.startswith(PROCESS_PREFIX):
            kind = "child process"
        elif name in ("open", "io.open", "os.open", "builtins.open"):
            kind = "file " + open_kind(node)
        elif method == "open" and name not in ("Image.open", "webbrowser.open"):
            kind = "file " + open_kind(node)  # Path(...).open(...)
        elif name in READ or (method in READ_METHODS and name not in WRITE):
            kind = "file read"
        elif name in WRITE or method in WRITE_METHODS:
            kind = "file write"
        elif name in BOTH or name.split(".")[-1] in {"SqliteStore"}:
            kind = "file read/write"
        if kind:
            where = "in the class" if id(node) in inside else "elsewhere in its file"
            code = lines[node.lineno - 1].strip()[:110] if node.lineno <= len(lines) else ""
            found.append((kind, f"{path.relative_to(root)}:{node.lineno}  {code}  [{where}]"))
    return found


def native_launch(cls: ast.ClassDef, index: "Index") -> list[str]:
    """A NativeModule's config fields that name paths (its binary's own file I/O), minus NativeModuleConfig's boilerplate."""
    if not index.is_module(cls.name) or "NativeModule" not in str(index.bases(cls)) and not any(
        "NativeModule" in str(index.bases(c)) for b in index.bases(cls) for _, c in index.classes.get(b, [])
    ):
        return []
    config_names = [type_text(n.annotation) for n in cls.body
                    if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and n.target.id == "config"]
    out = []
    # the binary's own file I/O is not in Python: its config fields that name paths are where it reads or writes
    for cname in config_names:
        for _, c in index.classes.get(cname, []):
            for n in c.body:
                # NativeModuleConfig's own fields (executable, build_command, source_dir, ...) are boilerplate: skipped
                if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and n.target.id not in NATIVE_BOILERPLATE \
                        and re.search(r"(^|_)(dir|path|file|db|dump)(_|s?$)", n.target.id):
                    default = type_text(n.value) if n.value is not None else "(no default)"
                    out.append(f"binary file I/O via config {n.target.id} = {default}  ({cname}; the binary's own reads/writes are not scanned)")
    return out


def print_info(info: dict) -> None:
    print(f"## {info['name']}  ({info['file']})  bases: {', '.join(info['bases'])}")
    if info["inherited_from"]:
        print(f"   streams include those of: {', '.join(info['inherited_from'])}")
    for k in ("inputs", "outputs"):
        print(f"{k}:" + ("" if info[k] else " none"))
        for n, t in sorted(info[k].items()):
            print(f"  {n}: {t}")
    print("rpc: " + (", ".join(info["rpc"]) or "none"))
    print("public methods: " + (", ".join(info["methods"]) or "none"))
    for kind in ("child process", "file read", "file write", "file read/write"):
        rows = [r for k, r in info.get("effects", []) if k == kind]
        if kind == "child process":
            rows = [r for r in info.get("launches", []) if not r.startswith("binary file I/O")] + rows
        print(f"{kind}es:" if kind == "child process" else f"{kind}s:", "none" if not rows else "")
        for r in rows:
            print(f"  {r}")
    native_io = [r.removeprefix("binary file I/O via config ") for r in info.get("launches", []) if r.startswith("binary file I/O")]
    if native_io:
        print("native binary file I/O (config paths; the binary itself is not scanned):")
        for r in native_io:
            print(f"  {r.replace('; the binary' + chr(39) + 's own reads/writes are not scanned', '')}")
    print()


def blueprint_modules(path: Path, index: Index) -> tuple[list[str], dict[tuple[str, str], str]]:
    """Module classes a blueprint file names, and its remappings {(module, stream): new name}."""
    tree = ast.parse(path.read_text())
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id not in BASES and node.id in index.classes and index.is_module(node.id) and node.id not in names:
            names.append(node.id)
    remaps = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "remappings" and node.args:
            items = node.args[0].elts if isinstance(node.args[0], (ast.List, ast.Tuple)) else []
            for t in items:
                if isinstance(t, ast.Tuple) and len(t.elts) == 3:
                    old, new = t.elts[1], t.elts[2]
                    if isinstance(old, ast.Constant) and isinstance(new, ast.Constant):
                        remaps[(type_text(t.elts[0]).split(".")[-1], old.value)] = new.value
    return names, remaps


def scan(modules: list[str], index: Index, remaps: dict, show_unconsumed: bool) -> int:
    infos = [i for i in (index.info(m) for m in modules) if i]
    missing = [m for m in modules if not index.info(m)]
    if missing:
        print(f"not found as classes: {', '.join(missing)}")
    produced, consumed = {}, {}
    for i in infos:
        for k, table in (("outputs", produced), ("inputs", consumed)):
            for n, t in i[k].items():
                table.setdefault(remaps.get((i["name"], n), n), []).append((i["name"], n, t))
    problems = 0
    print(f"scanned {len(infos)} modules: {', '.join(i['name'] for i in infos)}")
    silent = [i["name"] for i in infos if not i["inputs"] and not i["outputs"]]
    if silent:
        print(f"no declared In/Out streams (made at runtime? check by hand): {', '.join(silent)}")
    if remaps:
        print("remappings: " + ", ".join(f"{m}.{s} -> {n}" for (m, s), n in remaps.items()))
    print()
    for name, ins in sorted(consumed.items()):
        for mod, orig, t in ins:
            label = f"{mod}.{orig}" + (f" (as {name})" if orig != name else "")
            outs = produced.get(name, [])
            if any(ot == t for _, _, ot in outs):
                continue
            problems += 1
            if outs:
                print(f"TYPE MISMATCH  {label}: In[{t}] but " + ", ".join(f"{om}.{on}: Out[{ot}]" for om, on, ot in outs))
            else:
                print(f"NO PRODUCER    {label}: In[{t}]")
    if show_unconsumed:
        for name, outs in sorted(produced.items()):
            for mod, orig, t in outs:
                if not any(it == t for _, _, it in consumed.get(name, [])):
                    print(f"NO CONSUMER    {mod}.{orig}" + (f" (as {name})" if orig != name else "") + f": Out[{t}]")
    if not problems:
        print("every input has an output of the same name and type")
    return problems


def main() -> None:
    args = sys.argv[1:]
    repo = None
    if "--repo" in args:
        i = args.index("--repo"); repo = args[i + 1]; del args[i:i + 2]
    index = Index(repo_root(repo))
    if not args or args[0] in ("-h", "--help"):
        print(__doc__); return
    if args[0] == "--json-all":
        # every module in the repo: name -> file, inputs, outputs (for diffing two checkouts)
        mods = sorted(n for n in index.classes if n not in BASES and index.is_module(n))
        out = {}
        for name in mods:
            info = index.info(name)
            if info:
                _, cls = index.classes[name][0]
                out[name] = {"file": info["file"], "end": cls.end_lineno, "inputs": info["inputs"], "outputs": info["outputs"]}
        print(json.dumps(out))
        return
    if args[0] == "--scan":
        rest = args[1:]
        if rest[:1] == ["--all"]:
            mods = sorted(n for n in index.classes if n not in BASES and index.is_module(n))
            sys.exit(1 if scan(mods, index, {}, False) else 0)
        if rest[:1] == ["--modules"]:
            sys.exit(1 if scan(rest[1].split(","), index, {}, True) else 0)
        path = Path(rest[0]).expanduser()
        mods, remaps = blueprint_modules(path, index)
        print(f"blueprint file: {path}  (modules found by class name; factories like vis_module(...) are not expanded)")
        sys.exit(1 if scan(mods, index, remaps, True) else 0)
    for name in args:
        matches = [name] if name in index.classes else sorted(n for n in index.classes if name.lower() in n.lower() and index.is_module(n))
        if not matches:
            print(f"no module class matching {name!r}")
        for m in matches[:10]:
            info = index.info(m)
            if info:
                print_info(info)
        if len(matches) > 10:
            print(f"... {len(matches) - 10} more matching {name!r}: {', '.join(matches[10:])}")


if __name__ == "__main__":
    main()
