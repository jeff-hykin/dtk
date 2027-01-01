"""One shared, live scene that every agent upgrades in place: no clone-then-merge.

The scene is a USD layer stack. Each concern is its own layer with one owner at a time; the root only sublayers them:

    sim_live/                    a sim_build (stage A inputs, model/ sources) the generators read
      live/scene.usda            the root: subLayers only, written by `init`, never hand-edited
      live/layers/base.usda      root prim, scopes, PhysicsScene
      live/layers/{layout,dock,sky,look,traffic,spawns}.usda    owner layers (lease layer:<name>)
      live/layers/zones/<Z>.usda       the objects defined in zone Z (lease zone:<Z> to add or remove)
      live/layers/placement/<Z>.usda   placement overs for zone Z's objects (no lease: a short per-layer lock)
      live/layers/looks/<owner>.usda   the fidelity level's materials for that owner's prims (scene_looks.py)
      live/objects/  live/library/  live/layout.vN/  live/dock.vN/  live/traffic.vN/   what the layers reference
      live/ws/  zones.json, leases/, locks/, changelog.jsonl, version, renders/

Rules the tool enforces: a lease is an atomic create (a hard link of a complete file, which fails if it exists),
held until it expires or is released (an expired one is broken by the next taker); every write goes to a temp file
renamed over the layer, under that layer's lock, and gets the next version in changelog.jsonl (who, what, which
layer). Renders record the versions they read. Everything composes from one stage, so agents see each other's work on
their next render; `status --since V` lists what changed.
After every layout, dock, street or objects publish (and in `validate`) walkable_check.py reports the stairs and
doors you cannot walk, on the colliders and on what the coarsest lod draws; it never blocks a publish.

usage (PY = the dimos venv's python; SCENE_WS_AGENT or --agent names you):
  scene_ws.py WS init --inputs SIM_BUILD --clones C1 C2 ... --layout-clone L --layout-scene S --dock-clone D
                     --dock-scene S --sky-scene S [--zone-size 50]
  scene_ws.py WS lease zone:B3 [--ttl 3600] | release NAME | leases | heartbeat
  scene_ws.py WS place obj0190 --by 0.2 0 | --xy X Y [--z Z]      rotate obj0190 --by 5 | --yaw 90
  scene_ws.py WS apply-fit fit.usda   (the overs unclip_objects.py writes, composed onto each object's placement)
  scene_ws.py WS set-variant obj0190 --lod low | --asset car_suv_2     set-color obj0190 [--part body] R G B
  scene_ws.py WS add B3 --asset hydrant --at X Y [--yaw D] [--color R G B] | --usda obj.usda      remove obj0190
  scene_ws.py WS put sky my_sky.usda [--asset sky.hdr]    (owner layers made elsewhere)
  scene_ws.py WS gen objects --zone B3[,C5,...] | gen layout | gen dock | gen settle   (the generators, writing only their layer/zone)
  scene_ws.py WS decide obj0190 '{"build": "car", ...}' [--file placement] [--merge]
  scene_ws.py WS model-sync ASSET   (after editing ~/.cache/recording2sim/assets/ASSET, lease model:ASSET)
  scene_ws.py WS looks OWNER        status [--since V]   log [-n 20]   watch --since V
  scene_ws.py WS render --only vf20 vf21 [--out DIR]    validate [--no-mujoco] [--no-mesh] [--points]    compact    zone-of X Y | obj0190
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import socket
import subprocess
import sys
import time

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
VERIFY = SCRIPTS.parent / "verify"
ASSETS = Path.home() / ".cache" / "recording2sim" / "assets"
ROOT = "dimpi5_loop"
# previous versions of each layer file kept in layers/history (WS.keep_previous): a few regenerations back, ~3 MB each
KEEP_LAYER_VERSIONS = 5

OWNER_LAYERS = ["look", "sky", "traffic", "dock", "settle", "buildings", "decals", "markings", "facade_detail", "street", "layout", "spawns"]  # strongest first, below placement and looks
INPUT_FILES = ["camera.json", "traj.npz", "ground.npz", "map_points.npz", "colored_voxels.npz", "keyframes.json",
               "notes.md", "overview.png", "keyframes", "detect"]
SKIP_MODEL = ("objects", "library", "layout", "dock", "traffic", "facade_detail")  # build outputs: they live in live/, linked back
HOST = socket.gethostname()
sys.path.insert(0, str(SCRIPTS))
from object_names import oid_of, prim_name  # noqa: E402


def now() -> float:
    return time.time()


def iso(t: float | None = None) -> str:
    return datetime.datetime.fromtimestamp(t or now(), datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def safe(name: str) -> str:
    return name.replace(":", "__").replace("/", "_")


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def write_atomic(path: Path, data: str | bytes) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{random.getrandbits(32):08x}.tmp")
    with open(tmp, "wb") as f:
        f.write(data.encode() if isinstance(data, str) else data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def tmp_beside(path: Path) -> Path:
    return path.with_name(f".{path.stem}.{os.getpid()}.{random.getrandbits(32):08x}.tmp{path.suffix}")


def create_exclusive(path: Path, rec: dict) -> bool:
    """Create path holding rec, complete, only if it does not exist: a hard link of a finished temp file is atomic and
    fails when the name is taken (O_EXCL then write would let a reader see it empty)."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{random.getrandbits(32):08x}.new")
    tmp.write_text(json.dumps(rec))
    try:
        os.link(tmp, path)
        return True
    except FileExistsError:
        return False
    finally:
        tmp.unlink(missing_ok=True)


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


class Lock:
    """A short lock (seconds): a file made by create_exclusive. Stale when its process is gone (same host) or it is
    older than `stale` s; a stale one is moved aside by rename, which only one breaker wins."""

    def __init__(self, path: Path, agent: str, timeout: float = 120.0, stale: float = 300.0):
        self.path, self.agent, self.timeout, self.stale = path, agent, timeout, stale
        self.rec = None

    def __enter__(self):
        deadline = now() + self.timeout
        self.path.parent.mkdir(parents=True, exist_ok=True)
        while True:
            self.rec = {"agent": self.agent, "pid": os.getpid(), "host": HOST, "t": now(), "nonce": random.getrandbits(48)}
            if create_exclusive(self.path, self.rec):
                return self
            cur = read_json(self.path)
            if cur and ((cur.get("host") == HOST and not pid_alive(int(cur.get("pid", 0)))) or now() - cur.get("t", 0) > self.stale):
                aside = self.path.with_name(f"{self.path.name}.stale.{os.getpid()}.{random.getrandbits(32):08x}")
                try:
                    os.rename(self.path, aside)
                    aside.unlink(missing_ok=True)
                except FileNotFoundError:
                    pass
                continue
            if now() > deadline:
                raise TimeoutError(f"{self.path.name} is held by {cur}")
            time.sleep(0.01 + random.random() * 0.04)

    def __exit__(self, *exc):
        if read_json(self.path, {}).get("nonce") == self.rec["nonce"]:
            self.path.unlink(missing_ok=True)


class WS:
    def __init__(self, root: Path, agent: str | None):
        self.root = root.resolve()
        self.live = self.root / "live"
        self.ws = self.live / "ws"
        self.layers = self.live / "layers"
        self.agent = agent or os.environ.get("SCENE_WS_AGENT") or f"{os.environ.get('USER', 'agent')}@{HOST}"

    # ------------------------------------------------------------------ versions, changelog, locks
    def lock(self, name: str, **kw) -> Lock:
        return Lock(self.ws / "locks" / f"{safe(name)}.lock", self.agent, **kw)

    def version(self) -> int:
        try:
            return int((self.ws / "version").read_text().strip() or 0)
        except FileNotFoundError:
            return 0

    def commit(self, op: str, layer: str, detail: dict, renames: list[tuple[Path, Path]] = ()) -> int:
        """Rename the finished temp files over their targets and log the change with the next version, all under the
        commit lock, so a version always names exactly the files it changed."""
        # every file landing names only files inside live (shared assets copied in, content-addressed), or none lands
        localize_checked([tmp for tmp, final in renames if _inside(Path(final).parent, self.live)], self.live, [final for _, final in renames])
        with self.lock("_commit"):
            for tmp, final in renames:
                if Path(final).parent == self.layers and Path(final).exists():
                    self.keep_previous(Path(final))
                os.replace(tmp, final)
            v = self.version() + 1
            write_atomic(self.ws / "version", str(v))
            line = json.dumps({"v": v, "t": iso(), "agent": self.agent, "pid": os.getppid(), "op": op, "layer": layer, **detail})
            with open(self.ws / "changelog.jsonl", "a") as f:
                f.write(line + "\n")
                f.flush()
                os.fsync(f.fileno())
        return v

    def keep_previous(self, path: Path, keep: int = KEEP_LAYER_VERSIONS) -> None:
        """The layer file about to be replaced, copied to layers/history/<name>.v<N>.usda (N: the version that wrote it)
        so a regeneration can always be diffed against and rolled back; the newest `keep` per layer stay. The copies
        are for diffing and restoring (put it back with `put`): from history/ their relative references point one
        folder up, and a pruned layout.vN they name is gone."""
        hist = self.layers / "history"
        hist.mkdir(exist_ok=True)
        v = next((e["v"] for e in reversed(self.changes(0)) if e.get("layer") == path.name), 0)
        shutil.copy2(path, hist / f"{path.stem}.v{v}{path.suffix}")
        old = sorted((int(p.stem.rsplit(".v", 1)[1]), p) for p in hist.glob(f"{path.stem}.v*{path.suffix}") if p.stem.rsplit(".v", 1)[1].isdigit())
        for _, p in old[:-keep]:
            p.unlink()

    def changes(self, since: int = 0) -> list[dict]:
        p = self.ws / "changelog.jsonl"
        if not p.exists():
            return []
        return [e for e in map(json.loads, filter(str.strip, p.read_text().splitlines())) if e["v"] > since]

    # ------------------------------------------------------------------ leases
    def lease_path(self, name: str) -> Path:
        return self.ws / "leases" / f"{safe(name)}.json"

    def lease_take(self, name: str, ttl: float, note: str = "", break_reason: str = "") -> dict:
        p = self.lease_path(name)
        p.parent.mkdir(parents=True, exist_ok=True)
        with self.lock("_leases"):
            cur = read_json(p)
            if cur and cur["agent"] != self.agent and cur["expires"] > now() and break_reason:
                # A live lease broken on purpose (its holder is gone): logged as a break, by whom and why.
                self.commit("break", name, {"held_by": cur["agent"], "until": iso(cur["expires"]), "reason": break_reason})
                p.rename(p.with_name(p.name + f".broken.{int(now())}"))
                print(f"broke {name}: {cur['agent']}'s lease (until {iso(cur['expires'])}): {break_reason}")
                cur = None
            if cur and cur["agent"] != self.agent and cur["expires"] > now():
                raise SystemExit(f"{name} is held by {cur['agent']} until {iso(cur['expires'])} ({cur.get('note', '')})")
            if cur and cur["agent"] != self.agent:
                p.rename(p.with_name(p.name + f".expired.{int(now())}"))
                print(f"broke {name}: {cur['agent']}'s lease expired at {iso(cur['expires'])}")
            rec = {"name": name, "agent": self.agent, "host": HOST, "pid": os.getppid(), "taken": (cur or {}).get("taken", now()) if cur and cur["agent"] == self.agent else now(),
                   "heartbeat": now(), "expires": now() + ttl, "note": note}
            if cur and cur["agent"] == self.agent:
                write_atomic(p, json.dumps(rec))
            elif not create_exclusive(p, rec):
                raise SystemExit(f"{name}: taken by someone else just now")
        self.commit("lease", name, {"expires": iso(rec["expires"]), "note": note})
        return rec

    def lease_release(self, name: str) -> None:
        p = self.lease_path(name)
        with self.lock("_leases"):
            cur = read_json(p)
            if not cur:
                raise SystemExit(f"{name} is not held")
            if cur["agent"] != self.agent:
                raise SystemExit(f"{name} is held by {cur['agent']}, not {self.agent}")
            p.unlink()
        self.commit("release", name, {})

    def leases(self) -> list[dict]:
        return [r for r in (read_json(p) for p in sorted((self.ws / "leases").glob("[!.]*.json"))) if r]

    def require(self, name: str) -> None:
        cur = read_json(self.lease_path(name))
        if not cur or cur["agent"] != self.agent or cur["expires"] < now():
            held = f"held by {cur['agent']} until {iso(cur['expires'])}" if cur else "not held"
            raise SystemExit(f"this needs the lease {name} ({held}); take it with: scene_ws.py {self.root} lease {name} --agent {self.agent}")

    # ------------------------------------------------------------------ zones
    def zones(self) -> dict:
        return read_json(self.ws / "zones.json")["zones"]

    def zone_at(self, xy) -> str:
        from matplotlib.path import Path as Poly

        zs = self.zones()
        for z, poly in zs.items():
            if Poly(np.array(poly)).contains_point(xy):
                return z
        # outside every tile: the nearest one
        return min(zs, key=lambda z: np.linalg.norm(np.array(zs[z]).mean(0) - np.asarray(xy)))

    def membership(self) -> dict:
        """object id -> the zone whose layer defines it."""
        return {oid: zone for oid, (zone, _) in self.defined().items()}

    def defined(self) -> dict:
        """object id -> (the zone whose layer defines it, its prim name under things)."""
        from pxr import Sdf

        out = {}
        for p in sorted((self.layers / "zones").glob("[!.]*.usda")):
            layer = Sdf.Layer.OpenAsAnonymous(str(p))
            things = layer.GetPrimAtPath(f"/{ROOT}/things")
            for c in (things.nameChildren if things else []):
                out[oid_of(c)] = (p.stem, c.name)
        return out

    def prim(self, oid: str) -> str:
        """The object's prim path (its name as its zone layer defines it)."""
        return f"/{ROOT}/things/{self.defined().get(oid, (None, oid))[1]}"

    def prim_names(self, entries) -> dict:
        """object id -> the prim name its index entry gives it (object_names.prim_name)."""
        return {m["id"]: prim_name(m, self.live / "library") for m in entries}

    def zone_of(self, oid: str) -> str:
        z = self.membership().get(oid)
        if z is None:
            raise SystemExit(f"{oid} is in no zone layer")
        return z

    # ------------------------------------------------------------------ layer edits
    def edit_layer(self, rel: str, op: str, detail: dict, fn) -> int | None:
        """Read the layer fresh under its lock, let fn change it (an anonymous Sdf layer), write a temp file and rename
        it over the layer in a commit. fn returns False to write nothing."""
        from pxr import Sdf

        path = self.layers / rel
        with self.lock(f"layer_{rel}"):
            layer = Sdf.Layer.CreateAnonymous(".usda")
            layer.ImportFromString(path.read_text())
            if fn(layer) is False:
                return None
            tmp = tmp_beside(path)
            tmp.write_text(layer.ExportToString())
            return self.commit(op, rel, detail, [(tmp, path)])

    def objects_index(self) -> dict:
        return {m["id"]: m for m in read_json(self.live / "objects" / "index.json", [])}

    def write_root(self) -> None:
        write_atomic(self.live / "scene.usda", self.root_text())

    def root_text(self, looks_extra: tuple[str, ...] = (), owner_extra: tuple[str, ...] = ()) -> str:
        """The root layer: every layer's sublayer, strongest first; looks_extra names looks files about to be added,
        owner_extra owner layers about to be put (an owner slot with no layer file yet is left out)."""
        zones = sorted(self.zones())
        looks = {q.stem: q.name for q in sorted((self.layers / "looks").glob("[!.]*.usd[ac]"), key=lambda q: q.suffix)}
        looks.update({Path(n).stem: n for n in looks_extra})
        subs = ([f"layers/placement/{z}.usda" for z in zones] + [f"layers/looks/{looks[k]}" for k in sorted(looks)]
                + [f"layers/{n}.usda" for n in OWNER_LAYERS if n in owner_extra or (self.layers / f"{n}.usda").exists()] + [f"layers/zones/{z}.usda" for z in zones] + ["layers/base.usda"])
        lines = ",\n".join(f"        @{s}@" for s in subs)
        text = f'''#usda 1.0
(
    defaultPrim = "{ROOT}"
    doc = "The live recording2sim scene (scene_ws.py): only sublayers, strongest first. Do not edit: each layer has one owner (live/ws/leases), and placement edits go through scene_ws.py."
    kilogramsPerUnit = 1
    metersPerUnit = 1
    subLayers = [
{lines}
    ]
    upAxis = "Z"
)
'''
        return text


EMPTY = '''#usda 1.0
(
    defaultPrim = "%s"
    metersPerUnit = 1
    upAxis = "Z"
)
''' % ROOT

BASE = EMPTY + f'''
def Xform "{ROOT}" (
    kind = "component"
)
{{
    def Scope "ground"
    {{
    }}

    def Scope "walls"
    {{
    }}

    def Scope "things"
    {{
    }}

    def Scope "spawns"
    {{
    }}

    def Scope "lamps"
    {{
    }}
}}

def PhysicsScene "PhysicsScene"
{{
    vector3f physics:gravityDirection = (0, 0, -1)
    float physics:gravityMagnitude = 9.81
}}
'''


# ---------------------------------------------------------------------- small USD helpers
def over_path(layer, path: str):
    from pxr import Sdf

    spec = layer.GetPrimAtPath(path)
    if spec:
        return spec
    parent = path.rsplit("/", 1)[0]
    if parent:
        over_path(layer, parent)
    spec = Sdf.CreatePrimInLayer(layer, path)
    spec.specifier = Sdf.SpecifierOver
    return spec


def reroot_assets(layer, depth: int) -> None:
    """Relative asset paths copied from a scene folder into a layer `depth` folders below it get that many ../"""
    from pxr import Sdf

    up = "../" * depth

    def fix(p: str) -> str:
        return p if (not p or p.startswith("/") or p.startswith("../") or "://" in p) else up + p.removeprefix("./")

    def visit(path):
        spec = layer.GetObjectAtPath(path)
        if isinstance(spec, Sdf.PrimSpec):
            for listop_name in ("referenceList", "payloadList"):
                lo = getattr(spec, listop_name)
                for attr in ("prependedItems", "appendedItems", "explicitItems"):
                    items = list(getattr(lo, attr))
                    if items:
                        setattr(lo, attr, [type(r)(fix(r.assetPath), r.primPath, r.layerOffset) for r in items])
        elif isinstance(spec, Sdf.AttributeSpec) and spec.typeName == Sdf.ValueTypeNames.Asset and spec.default is not None:
            spec.default = Sdf.AssetPath(fix(spec.default.path))

    layer.Traverse(Sdf.Path.absoluteRootPath, visit)
    layer.subLayerPaths[:] = [fix(s) for s in layer.subLayerPaths]


def strip_asset_info(layer) -> None:
    from pxr import Sdf

    def visit(path):
        spec = layer.GetObjectAtPath(path)
        if isinstance(spec, Sdf.PrimSpec) and "assetInfo" in spec.ListInfoKeys():
            spec.ClearInfo("assetInfo")

    layer.Traverse(Sdf.Path.absoluteRootPath, visit)


def copy_prim(src_layer, src_path: str, dst_layer, dst_path: str) -> None:
    from pxr import Sdf

    over_path(dst_layer, dst_path.rsplit("/", 1)[0])
    Sdf.CopySpec(src_layer, src_path, dst_layer, dst_path)


def obj_ref_text(oid: str, name: str) -> str:
    """An object's definition under things: named <kind>_<id> (object_names), its id kept as customData."""
    return f'''        def Xform "{name}" (
            customData = {{
                string id = "{oid}"
            }}
            prepend references = @../../objects/{oid}.usda@
        )
        {{
        }}
'''


def zone_layer_text(names: dict) -> str:
    """A zone layer defining these objects (id -> prim name)."""
    return EMPTY + f'''
over "{ROOT}"
{{
    over "things"
    {{
{"".join(obj_ref_text(o, names[o]) for o in sorted(names))}    }}
}}
'''


def sync_tree_atomic(src: Path, dst: Path) -> int:
    """dst mirrors src file by file, each file replaced by a rename (readers never see a half-written file)."""
    n = 0
    for f in [x for x in src.rglob("*") if x.is_file()]:
        d = dst / f.relative_to(src)
        if d.exists() and d.stat().st_size == f.stat().st_size and hashlib.sha1(d.read_bytes()).digest() == hashlib.sha1(f.read_bytes()).digest():
            continue
        d.parent.mkdir(parents=True, exist_ok=True)
        tmp = tmp_beside(d)
        subprocess.run(["cp", "-c", str(f), str(tmp)], check=True)
        os.replace(tmp, d)
        n += 1
    return n


def library_deps(asset_dir: Path) -> list[str]:
    """The library models an asset's USD references: its lower levels (meta "lod"), a planter's shrubs ("plants")."""
    meta = read_json(asset_dir / "meta.json", {}) or {}
    plants = meta.get("plants") or []
    return [*(meta.get("lod") or {}).values(), *([plants] if isinstance(plants, str) else plants)]


def library_install(src: Path, dst: Path) -> list[tuple[Path, Path]]:
    """The renames that make dst (live/library/<asset>) the scene's copy of a cached model: textures and meta as they
    are, every geometry layer but the entry point (model.usda, which objects reference) as binary .usdc (the cache's
    text model_high.usda is mostly mesh arrays: 40 MB for planter_box, ~10x less as crate), the entry point's
    references pointed at it. dst/.synced.json keeps each source file's sha1, so an unchanged model costs nothing."""
    import re

    from pxr import Sdf

    files = [x for x in src.rglob("*") if x.is_file() and x.suffix.lower() not in (".glb", ".blend", ".zip") and x.name != "thumb.png"
             and not x.name.startswith(".")]
    synced_path = dst / ".synced.json"
    synced = read_json(synced_path, {}) or {}
    convert = {f.relative_to(src).as_posix() for f in files if f.suffix == ".usda" and f.name != "model.usda"}
    renames, new_synced = [], {}
    for f in files:
        rel = f.relative_to(src).as_posix()
        digest = hashlib.sha1(f.read_bytes()).hexdigest()
        new_synced[rel] = digest
        out_rel = rel[:-1] + "c" if rel in convert else rel
        d = dst / out_rel
        if synced.get(rel) == digest and d.exists():
            continue
        d.parent.mkdir(parents=True, exist_ok=True)
        tmp = d.with_name(f".{d.stem}.{os.getpid()}.{random.getrandbits(32):08x}.tmp{d.suffix}")
        if rel in convert:
            layer = Sdf.Layer.OpenAsAnonymous(str(f))  # a copy: the cache's own layer stays as it is in this process
            # its references to another model's geometry layer (a planter's shrubs: ../shrub_round/model_high.usda)
            # name that model's installed binary copy, as model.usda's do
            for dep in layer.GetCompositionAssetDependencies():
                if dep.endswith(".usda") and Path(dep).name != "model.usda":
                    layer.UpdateCompositionAssetDependency(dep, dep[:-1] + "c")
            layer.Export(str(tmp))
        elif f.suffix == ".usda":
            text = f.read_text()
            for c in convert:
                name = Path(c).name
                text = re.sub(rf"@(\.?/?[^@]*?){re.escape(name)}@", lambda m_: f"@{m_.group(1)}{name[:-1]}c@", text)
            tmp.write_text(text)
        elif subprocess.run(["cp", "-c", str(f), str(tmp)], capture_output=True).returncode:
            # a cp without -c (clone) first on PATH (GNU coreutils from nix): a plain copy
            shutil.copy2(f, tmp)
        renames.append((tmp, d))
    if renames or new_synced != synced:
        dst.mkdir(parents=True, exist_ok=True)
        tmp = tmp_beside(synced_path)
        tmp.write_text(json.dumps(new_synced, indent=1))
        renames.append((tmp, synced_path))
    # the shared textures it names from the cache's library materials/ (scene_assets.py) installed into the scene's
    for f in files:
        if f.suffix == ".usda":
            for name in set(re.findall(r"@\.\./materials/([^@/]+)@", f.read_text(errors="ignore"))):
                shared = dst.parent / "materials" / name
                if not shared.exists() and (src.parent / "materials" / name).is_file():
                    shared.parent.mkdir(parents=True, exist_ok=True)
                    tmp = tmp_beside(shared)
                    if subprocess.run(["cp", "-c", str(src.parent / "materials" / name), str(tmp)], capture_output=True).returncode:
                        shutil.copy2(src.parent / "materials" / name, tmp)
                    os.replace(tmp, shared)
    # the model names only files in the scene (dst: live/library/<asset>), shared textures copied in; its own files
    # (textures beside it) land in the same commit
    localize_checked([tmp for tmp, _ in renames], dst.parent.parent, [final for _, final in renames])
    return renames


def sync_library(ws: WS, names: set[str], fallback_dirs: list[Path] = ()) -> dict:
    """live/library/<name> from the asset cache (the canonical USD per model), else from a clone's library."""
    done, todo, src_of = set(), list(names), {}
    while todo:
        name = todo.pop()
        if name in done:
            continue
        done.add(name)
        src = ASSETS / name
        if not (src / "model.usda").exists():
            cands = [d / name for d in fallback_dirs if (d / name / "model.usda").exists()]
            if not cands:
                src_of[name] = "MISSING"
                continue
            src = max(cands, key=lambda d: (d / "model.usda").stat().st_mtime)
        src = src.resolve()
        for tmp, d in library_install(src, ws.live / "library" / name):
            os.replace(tmp, d)
        src_of[name] = str(src)
        todo += library_deps(src)
    return src_of


def referenced_assets(usda_text: str) -> set[str]:
    import re

    return set(re.findall(r"@\.\./library/([^/@]+)/model\.usda@", usda_text))


# ---------------------------------------------------------------------- looks (one fidelity level, per owner layer)
def make_looks(ws: WS, owner: str, level: str = "high", source: Path | None = None, with_renames=(), op: str = "looks",
               layer: str | None = None, detail: dict | None = None) -> dict:
    """The level's materials for one owner's prims (scene_looks.apply on a stage of base + that layer only), as
    layers/looks/<owner>.usdc. owner: layout, dock, or zone_<Z>. source: a staged copy of the owner's layer (in the
    layer's own folder, so its relative paths hold) to compute from instead of the live one; the looks then land in
    the same commit as with_renames (the staged layer and what it names), so no version has a layer without its looks
    or looks for a layer that is not there yet. Callers hold the owner layer's lock."""
    sys.path.insert(0, str(SCRIPTS))
    from scene_looks import apply

    real_rel = f"zones/{owner[5:]}.usda" if owner.startswith("zone_") else f"{owner}.usda"
    layer_rel = os.path.relpath(source, ws.layers) if source else real_rel
    # generated, never hand-edited, and mostly faceVarying st arrays: binary (.usdc) is ~10x smaller than text
    out = ws.layers / "looks" / f"{owner}.usdc"
    tmp_root = ws.layers / f".looks_root_{owner}_{os.getpid()}.usda"
    tmp_looks = ws.layers / "looks" / f".{owner}.{os.getpid()}.tmp.usdc"
    tmp_root.write_text(EMPTY.replace("metersPerUnit", f"subLayers = [@{layer_rel}@, @base.usda@]\n    metersPerUnit"))
    entries = ws.objects_index()
    for old, new in with_renames:
        if new.name == "index.json":
            entries.update({m["id"]: m for m in read_json(old, [])})
    # keyed by id and by prim name (scene_looks finds an object's build from a part of the mesh's path)
    builds = {k: v["build"] for k, v in entries.items()}
    builds.update({ws.prim_names([v])[k]: v["build"] for k, v in entries.items()})
    # the library models' st (one class per model, model space) live once in looks/library_st.usdc, shared by every
    # owner's layer: added to under its lock, never rewritten from scratch
    from pxr import Sdf

    shared = ws.layers / "looks" / "library_st.usdc"
    with ws.lock("layer_looks/library_st"):
        st_layer = Sdf.Layer.CreateAnonymous(".usdc")
        if shared.exists():
            st_layer.TransferContent(Sdf.Layer.OpenAsAnonymous(str(shared)))
        try:
            gains = {k: v for k, v in (read_json(ws.root / "model" / "look_gains.json", {}) or {}).items() if not k.startswith("_")}
            stats = apply(tmp_root, level, builds, looks_file=tmp_looks, st_layer=st_layer, gains=gains)
        finally:
            tmp_root.unlink(missing_ok=True)
        renames = [*with_renames, (tmp_looks, out)]
        if stats.get("st_written"):
            tmp_st = shared.with_name(f".library_st.{os.getpid()}.tmp.usdc")
            st_layer.Export(str(tmp_st))
            renames.append((tmp_st, shared))
        new_files = tuple(f.name for _, f in renames if f.parent == ws.layers / "looks" and not f.exists())
        if new_files:
            # a looks file the root does not name yet: the root that names it lands in the same commit
            tmp_r = tmp_beside(ws.live / "scene.usda")
            tmp_r.write_text(ws.root_text(new_files))
            renames.append((tmp_r, ws.live / "scene.usda"))
        v = ws.commit(op, layer or f"looks/{owner}.usdc", {**(detail or {}), "looks": f"looks/{owner}.usdc", "level": level,
                                                         "looks_stats": stats}, renames)
    text = out.with_suffix(".usda")
    if text.exists():
        # an older text copy: the root moves to the binary one first, then the text one goes
        with ws.lock("_commit"):
            ws.write_root()
        text.unlink()
    return {"v": v, **stats}


def newest_mtime(p: Path) -> float:
    if p.is_file():
        return p.stat().st_mtime
    ts = [f.stat().st_mtime for f in p.rglob("*") if f.is_file()]
    return max(ts) if ts else p.stat().st_mtime


def cmd_init(ws: WS, a) -> None:
    from pxr import Sdf

    if ws.live.exists():
        raise SystemExit(f"{ws.live} exists; init seeds a new workspace once")
    log = []

    def pick(what, src, why):
        log.append({"what": what, "from": str(src), "why": why})

    ws.root.mkdir(parents=True, exist_ok=True)
    for d in ("ws/leases", "ws/locks", "ws/renders", "layers/zones", "layers/placement", "layers/looks", "objects", "library"):
        (ws.live / d).mkdir(parents=True, exist_ok=True)
    clones = [Path(c).resolve() for c in a.clones]
    # stage A inputs (APFS clones: no extra disk)
    for name in INPUT_FILES:
        src = a.inputs / name
        if src.exists():
            subprocess.run(["cp", "-cR", str(src), str(ws.root / name)], check=True)
            pick(name, src, "stage A input")
    (ws.root / "verify").mkdir(exist_ok=True)
    for name in ("viewframes.json", "camera_correction.json"):
        if (a.inputs / "verify" / name).exists():
            subprocess.run(["cp", "-c", str(a.inputs / "verify" / name), str(ws.root / "verify" / name)], check=True)
    # model sources: owner files from the owner's clone, every other entry the newest among the clones
    model = ws.root / "model"
    model.mkdir()
    owned = {"ground_materials.json": a.layout_clone, "facade_materials.json": a.layout_clone, "ground": a.layout_clone,
             "facades": a.layout_clone}
    names = sorted({p.name for c in clones for p in (c / "model").iterdir()} | set(owned))
    for name in names:
        if name in SKIP_MODEL or any(k in name for k in ("bak", "backup", "objects_r", "objects_round", "_prev", "_before")):
            continue
        if name in owned:
            src = owned[name] / "model" / name
            why = f"owned by {owned[name].name}"
        else:
            cands = [c / "model" / name for c in clones if (c / "model" / name).exists()]
            src = max(cands, key=newest_mtime)
            others = sorted({c.parent.parent.name for c in cands} - {src.parent.parent.name})
            why = f"newest of {len(cands)} ({iso(newest_mtime(src))}; also in {', '.join(others) or '-'})"
        if src.exists():
            subprocess.run(["cp", "-cR", str(src), str(model / name)], check=True)
            pick(f"model/{name}", src, why)
    # objects: the newest file per object among the clones (their last builds' index.json)
    chosen = {}
    for c in clones:
        for m in read_json(c / "model" / "objects" / "index.json", []):
            f = c / "model" / "objects" / f"{m['id']}.usda"
            if f.exists() and (m["id"] not in chosen or f.stat().st_mtime > chosen[m["id"]][0]):
                chosen[m["id"]] = (f.stat().st_mtime, c, m)
    index = []
    texs = set()
    digests = {}
    for oid, (t, c, m) in sorted(chosen.items()):
        d = c / "model" / "objects"
        for suffix in (".usda", ".json", ".glb"):
            if (d / f"{oid}{suffix}").exists():
                subprocess.run(["cp", "-c", str(d / f"{oid}{suffix}"), str(ws.live / "objects" / f"{oid}{suffix}")], check=True)
        text = (d / f"{oid}.usda").read_text()
        import re

        texs |= {(d, x) for x in re.findall(r"@(tex_[^@]+)@", text)}
        index.append(m)
        vers = {}
        for cc in clones:
            ff = cc / "model" / "objects" / f"{oid}.usda"
            if ff.exists():
                vers.setdefault(hashlib.sha1(ff.read_bytes()).hexdigest()[:8], []).append(cc.name)
        digests[oid] = vers
        pick(f"objects/{oid}", d / f"{oid}.usda", f"newest ({iso(t)}); {len(vers)} distinct version(s) across clones: "
             + "; ".join(f"{h}: {', '.join(v)}" for h, v in vers.items()))
    for d, x in texs:
        if (d / x).exists():
            subprocess.run(["cp", "-c", str(d / x), str(ws.live / "objects" / x)], check=True)
    write_atomic(ws.live / "objects" / "index.json", json.dumps(index, indent=1))
    # library: the asset cache's USD for every model an object or the layout references
    used = set()
    for m in index:
        used |= referenced_assets((ws.live / "objects" / f"{m['id']}.usda").read_text())
    lay_src = a.layout_clone / "model" / "layout"
    used |= referenced_assets((lay_src / "layout.usda").read_text())
    libs = sync_library(ws, used, [c / "model" / "library" for c in [a.layout_clone, *clones]])
    for name, src in sorted(libs.items()):
        pick(f"library/{name}", src, "asset cache" if str(ASSETS) in src else "clone (not in the cache)")
    # layout (versioned folder, linked back into model/)
    subprocess.run(["cp", "-cR", str(lay_src), str(ws.live / "layout.v1")], check=True)
    pick("layout", lay_src, f"layout clone ({iso(newest_mtime(lay_src))})")
    # dock solids from the dock clone; the layout cut from the layout scene (made against this layout)
    dock_src = a.dock_clone / "model" / "dock"
    subprocess.run(["cp", "-cR", str(dock_src), str(ws.live / "dock.v1")], check=True)
    pick("dock", dock_src, f"dock clone ({iso(newest_mtime(dock_src))})")
    cut = a.layout_scene / "dock" / "layout_cut.usda"
    if cut.exists():
        subprocess.run(["cp", "-c", str(cut), str(ws.live / "dock.v1" / "layout_cut.usda")], check=True)
        pick("dock/layout_cut.usda", cut, "made by dock.py --scene against this layout")
    # traffic
    tr_src = a.layout_scene / "traffic"
    subprocess.run(["cp", "-cR", str(tr_src), str(ws.live / "traffic.v1")], check=True)
    pick("traffic", tr_src, "the layout scene's (made from this layout's curb lines)")
    for name, target in (("objects", "../live/objects"), ("library", "../live/library"), ("layout", "../live/layout.v1"),
                         ("dock", "../live/dock.v1"), ("traffic", "../live/traffic.v1")):
        os.symlink(target, model / name)

    # ---- layers
    L = ws.layers
    (L / "base.usda").write_text(BASE)
    lay_scene = Sdf.Layer.OpenAsAnonymous(str(a.layout_scene / "scene.usda"))
    sky_scene = Sdf.Layer.OpenAsAnonymous(str(a.sky_scene / "scene.usda"))
    dock_scene = Sdf.Layer.OpenAsAnonymous(str(a.dock_scene / "scene.usda"))
    # layout: the laid ground (and walls) at ground/laid
    layer = Sdf.Layer.CreateAnonymous(".usda")
    layer.ImportFromString(EMPTY)
    spec = over_path(layer, f"/{ROOT}/ground/laid")
    spec.specifier = Sdf.SpecifierDef
    spec.typeName = "Xform"
    spec.referenceList.Prepend(Sdf.Reference("../layout.v1/layout.usda"))
    (L / "layout.usda").write_text(layer.ExportToString())
    # dock: ground/dock, its layout cut as a sublayer, and the door panels it sets into their openings
    layer = Sdf.Layer.CreateAnonymous(".usda")
    layer.ImportFromString(EMPTY)
    spec = over_path(layer, f"/{ROOT}/ground/dock")
    spec.specifier = Sdf.SpecifierDef
    spec.typeName = "Xform"
    spec.referenceList.Prepend(Sdf.Reference("../dock.v1/dock.usda"))
    if (ws.live / "dock.v1" / "layout_cut.usda").exists():
        layer.subLayerPaths.append("../dock.v1/layout_cut.usda")
    things = dock_scene.GetPrimAtPath(f"/{ROOT}/things")
    doors = 0
    for c in (things.nameChildren if things else []):
        if "xformOp:transform" in c.attributes and c.name in chosen:
            o = over_path(layer, f"/{ROOT}/things/{c.name}")
            for an in ("xformOp:transform", "xformOpOrder"):
                src_attr = c.attributes[an]
                dst = Sdf.AttributeSpec(o, an, src_attr.typeName, variability=src_attr.variability)
                dst.default = src_attr.default
            doors += 1
    pick("dock door panels", a.dock_scene / "scene.usda", f"{doors} door transforms set by dock.py --scene")
    (L / "dock.usda").write_text(layer.ExportToString())
    # sky (the dome and its HDRI) and look (the camera's tone curve and grade, the lamps)
    for name, prims, src_layer in (("sky", ["sky"], sky_scene), ("look", ["look", "lamps"], sky_scene)):
        layer = Sdf.Layer.CreateAnonymous(".usda")
        layer.ImportFromString(EMPTY)
        for p in prims:
            copy_prim(src_layer, f"/{ROOT}/{p}", layer, f"/{ROOT}/{p}")
        strip_asset_info(layer)
        reroot_assets(layer, 0)
        (L / f"{name}.usda").write_text(layer.ExportToString())
        pick(f"layers/{name}.usda", a.sky_scene / "scene.usda", f"/{ROOT}/{', '.join(prims)} from the sky scene")
    subprocess.run(["cp", "-c", str(a.sky_scene / "sky.hdr"), str(L / "sky.hdr")], check=True)
    # traffic: the flow layer and its spawn volume
    layer = Sdf.Layer.CreateAnonymous(".usda")
    layer.ImportFromString(EMPTY)
    copy_prim(lay_scene, f"/{ROOT}/traffic", layer, f"/{ROOT}/traffic")
    if lay_scene.GetPrimAtPath(f"/{ROOT}/spawns/traffic"):
        copy_prim(lay_scene, f"/{ROOT}/spawns/traffic", layer, f"/{ROOT}/spawns/traffic")
    strip_asset_info(layer)
    spec = layer.GetPrimAtPath(f"/{ROOT}/traffic")
    spec.referenceList.prependedItems = [Sdf.Reference("../traffic.v1/traffic.usda", r.primPath) for r in spec.referenceList.prependedItems]
    (L / "traffic.usda").write_text(layer.ExportToString())
    # spawns: robot and walkers on the walk
    layer = Sdf.Layer.CreateAnonymous(".usda")
    layer.ImportFromString(EMPTY)
    sp = lay_scene.GetPrimAtPath(f"/{ROOT}/spawns")
    for c in sp.nameChildren:
        if c.name != "traffic":
            copy_prim(lay_scene, c.path.pathString, layer, c.path.pathString)
    (L / "spawns.usda").write_text(layer.ExportToString())
    if (a.layout_scene / "routes.json").exists():
        subprocess.run(["cp", "-c", str(a.layout_scene / "routes.json"), str(ws.live / "routes.json")], check=True)
    # zones: square tiles over the walk and the objects
    xy = np.array([m["pose"][:2] for m in index] + list(np.load(ws.root / "traj.npz")["T_map_cam"][:, :2, 3]))
    s = a.zone_size
    lo = np.floor((xy.min(0) - 5) / s) * s
    hi = np.ceil((xy.max(0) + 5) / s) * s
    zones = {}
    for i in range(int((hi[0] - lo[0]) / s)):
        for j in range(int((hi[1] - lo[1]) / s)):
            x0, y0 = lo[0] + i * s, lo[1] + j * s
            zones[f"{chr(65 + i)}{j + 1}"] = [[x0, y0], [x0 + s, y0], [x0 + s, y0 + s], [x0, y0 + s]]
    write_atomic(ws.ws / "zones.json", json.dumps({"how": f"{s:g} m tiles over the walk and the objects, odom frame; A1 is the south-west corner, letters run east, numbers north",
                                                  "zones": zones}, indent=1))
    members = {z: [] for z in zones}
    for m in index:
        members[ws.zone_at(m["pose"][:2])].append(m["id"])
    for z in zones:
        (L / "zones" / f"{z}.usda").write_text(zone_layer_text(members[z]))
        (L / "placement" / f"{z}.usda").write_text(EMPTY)
    with open(ws.ws / "seed_log.jsonl", "w") as f:
        for e in log:
            f.write(json.dumps(e) + "\n")
    ws.write_root()
    ws.commit("init", "scene.usda", {"objects": len(index), "zones": {z: len(v) for z, v in members.items() if v}, "seed_log": "ws/seed_log.jsonl"})
    print(f"seeded {ws.live}: {len(index)} objects in {sum(1 for v in members.values() if v)} of {len(zones)} zones, {len(libs)} library models; picks in {ws.ws / 'seed_log.jsonl'}")
    if not a.no_looks:
        for owner in ["layout", "dock", *[f"zone_{z}" for z in zones if members[z]]]:
            t = now()
            print(owner, make_looks(ws, owner), f"{now() - t:.0f}s")
        ws.write_root()


# ---------------------------------------------------------------------- placement (no lease: a short per-layer lock)
def current_matrix(ws: WS, oid: str, zone: str):
    """The object's transform as the layers below placement give it (dock door panels, else identity), and the one
    the placement layer holds (or None)."""
    from pxr import Gf, Sdf

    path_ = ws.prim(oid)

    def read(path):
        layer = Sdf.Layer.OpenAsAnonymous(str(path)) if Path(path).exists() else None  # an owner layer not made yet
        spec = layer.GetPrimAtPath(path_) if layer else None
        a_ = spec.attributes.get("xformOp:transform") if spec else None
        return Gf.Matrix4d(a_.default) if a_ is not None and a_.default is not None else None

    base = None
    for rel in [f"{n}.usda" for n in OWNER_LAYERS] + [f"zones/{zone}.usda"]:
        base = read(ws.layers / rel)
        if base is not None:
            break
    return base or Gf.Matrix4d(1), read(ws.layers / "placement" / f"{zone}.usda")


def set_matrix(layer, path: str, m) -> None:
    from pxr import Sdf

    spec = over_path(layer, path)
    a_ = spec.attributes.get("xformOp:transform") or Sdf.AttributeSpec(spec, "xformOp:transform", Sdf.ValueTypeNames.Matrix4d)
    a_.default = m
    o = spec.attributes.get("xformOpOrder") or Sdf.AttributeSpec(spec, "xformOpOrder", Sdf.ValueTypeNames.TokenArray, variability=Sdf.VariabilityUniform)
    o.default = ["xformOp:transform"]


def cmd_place(ws: WS, a, rotate: bool = False) -> None:
    from pxr import Gf

    zone = ws.zone_of(a.id)
    meta = ws.objects_index().get(a.id)
    if meta is None:
        raise SystemExit(f"{a.id} is not in live/objects/index.json")
    center = Gf.Vec3d(*meta["pose"][:3])
    path = ws.prim(a.id)

    def edit(layer):
        base, _ = current_matrix(ws, a.id, zone)
        # the placement opinion as this locked, fresh copy of the layer holds it
        spec = layer.GetPrimAtPath(path)
        cur = spec.attributes.get("xformOp:transform").default if spec and spec.attributes.get("xformOp:transform") else None
        m = Gf.Matrix4d(cur) if cur is not None else base
        c = m.Transform(center)
        if rotate:
            yaw_now = np.degrees(np.arctan2(m[0][1], m[0][0])) + np.degrees(meta["pose"][3])
            deg = float(a.by[0]) if a.by is not None else a.yaw - yaw_now
            w = Gf.Matrix4d().SetTranslate(-c) * Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), deg)) * Gf.Matrix4d().SetTranslate(c)
            detail.update(deg=round(deg, 3))
        else:
            if a.by is not None:
                d = Gf.Vec3d(*(list(a.by) + [0.0] * (3 - len(a.by))))
            else:
                d = Gf.Vec3d(a.xy[0] - c[0], a.xy[1] - c[1], (a.z - c[2]) if a.z is not None else 0.0)
            w = Gf.Matrix4d().SetTranslate(d)
            detail.update(by=[round(x, 3) for x in d])
        set_matrix(layer, path, m * w)

    detail = {"id": a.id, "zone": zone}
    v = ws.edit_layer(f"placement/{zone}.usda", "rotate" if rotate else "place", detail, edit)
    print(f"v{v} {'rotate' if rotate else 'place'} {a.id} ({zone}) {detail}")


def cmd_apply_fit(ws: WS, a) -> None:
    """Each object's world-frame fit from an unclip_objects.py layer, composed onto its placement, one edit per zone."""
    from pxr import Gf, Sdf

    fit = Sdf.Layer.FindOrOpen(str(a.layer))
    things = fit.GetPrimAtPath(f"/{ROOT}/things") if fit else None
    if things is None:
        raise SystemExit(f"{a.layer} has no /{ROOT}/things overs")
    by_zone: dict[str, list[tuple[str, object]]] = {}
    for spec in things.nameChildren:
        attr = spec.attributes.get("xformOp:transform:fit")
        if attr is None or attr.default is None:
            continue
        name = spec.name
        oid = "obj" + name.split("_obj")[-1] if "_obj" in name else name
        by_zone.setdefault(ws.zone_of(oid), []).append((oid, Gf.Matrix4d(attr.default)))
    for zone, fits in sorted(by_zone.items()):
        def edit(layer, zone=zone, fits=fits):
            for oid, fit_matrix in fits:
                path = ws.prim(oid)
                base, _ = current_matrix(ws, oid, zone)
                spec = layer.GetPrimAtPath(path)
                cur = spec.attributes.get("xformOp:transform").default if spec and spec.attributes.get("xformOp:transform") else None
                set_matrix(layer, path, (Gf.Matrix4d(cur) if cur is not None else base) * fit_matrix)

        v = ws.edit_layer(f"placement/{zone}.usda", "apply-fit", {"zone": zone, "ids": [o for o, _ in fits], "from": Path(a.layer).name}, edit)
        print(f"v{v} apply-fit {zone}: {len(fits)} objects")


def visuals_with_library(oid: str, ws: WS) -> list[tuple[str, str]]:
    """(visual prim name, library asset) for each library reference in the object's file."""
    from pxr import Sdf

    layer = Sdf.Layer.OpenAsAnonymous(str(ws.live / "objects" / f"{oid}.usda"))
    vis = layer.GetPrimAtPath(f"/{oid}/visuals")
    out = []
    for c in (vis.nameChildren if vis else []):
        for r in c.referenceList.GetAddedOrExplicitItems():
            if "/library/" in r.assetPath:
                out.append((c.name, r.assetPath.split("/library/")[1].split("/")[0]))
    return out


def model_extent(path: Path) -> np.ndarray:
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(path))
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]).ComputeWorldBound(stage.GetDefaultPrim()).ComputeAlignedRange()
    return np.array(box.GetSize())


def cmd_set_variant(ws: WS, a) -> None:
    from pxr import Gf, Sdf

    zone = ws.zone_of(a.id)
    vis = visuals_with_library(a.id, ws)
    if not vis:
        raise SystemExit(f"{a.id} has no library model to vary (code-built)")
    if a.asset:
        sync_library(ws, {a.asset})
        if not (ws.live / "library" / a.asset / "model.usda").exists():
            raise SystemExit(f"no asset {a.asset} in {ASSETS}")
    obj_layer = Sdf.Layer.OpenAsAnonymous(str(ws.live / "objects" / f"{a.id}.usda"))
    path = ws.prim(a.id)

    if a.asset:
        # swapped in the object's own file: a placement over cannot remove the file's own reference (both were drawn)
        ws.require(f"zone:{zone}")
        obj_file = ws.live / "objects" / f"{a.id}.usda"
        for name, old in vis:
            spec = obj_layer.GetPrimAtPath(f"/{a.id}/visuals/{name}")
            spec.referenceList.ClearEdits()
            spec.referenceList.prependedItems = [Sdf.Reference(f"../library/{a.asset}/model.usda")]
            # the new model scaled to the old one's measured size (each axis, in the model's own frame)
            fix = model_extent(ws.live / "library" / old / "model.usda") / np.maximum(model_extent(ws.live / "library" / a.asset / "model.usda"), 1e-6)
            at = spec.attributes["xformOp:transform"]
            at.default = Gf.Matrix4d().SetScale(Gf.Vec3d(*fix)) * Gf.Matrix4d(at.default)
        tmp = tmp_beside(obj_file)
        obj_layer.Export(str(tmp))
        v = ws.commit("set-variant", f"objects/{a.id}.usda", {"id": a.id, "zone": zone, "asset": a.asset}, [(tmp, obj_file)])
        print(f"v{v} set-variant {a.id} asset={a.asset}")
    if a.lod:
        def edit(layer):
            for name, _ in vis:
                over_path(layer, f"{path}/visuals/{name}").variantSelections["lod"] = a.lod

        v = ws.edit_layer(f"placement/{zone}.usda", "set-variant", {"id": a.id, "zone": zone, "lod": a.lod}, edit)
        print(f"v{v} set-variant {a.id} lod={a.lod}")


def srgb_primvar(rgb) -> np.ndarray:
    """A photographed color (sRGB, 0-255 or 0-1) as the linear value a color primvar takes (the renderer reads it as
    linear: an sRGB fraction rendered a dark gray car near white)."""
    c = np.array(rgb, float)
    c = c / 255.0 if c.max() > 1.0 else c
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def cmd_set_color(ws: WS, a) -> None:
    from pxr import Gf, Sdf

    zone = ws.zone_of(a.id)
    vis = visuals_with_library(a.id, ws)
    if not vis:
        raise SystemExit(f"{a.id} has no library model with color primvars (code-built)")
    rgb = srgb_primvar(a.rgb)
    path = ws.prim(a.id)

    def edit(layer):
        for name, _ in vis:
            spec = over_path(layer, f"{path}/visuals/{name}")
            an = f"primvars:{a.part}_color"
            at = spec.attributes.get(an) or Sdf.AttributeSpec(spec, an, Sdf.ValueTypeNames.Color3f)
            at.default = Gf.Vec3f(*rgb)

    v = ws.edit_layer(f"placement/{zone}.usda", "set-color", {"id": a.id, "zone": zone, "part": a.part, "rgb": [round(x, 3) for x in rgb]}, edit)
    print(f"v{v} set-color {a.id} {a.part}={rgb.round(3).tolist()}")


# ---------------------------------------------------------------------- add / remove (zone lease)
def ground_z(ws: WS, xy) -> float:
    g = np.load(ws.root / "ground.npz")
    h, cell, origin = g["height"], float(g["cell"]), g["origin_xy"].astype(float)
    i, j = np.floor((np.asarray(xy) - origin) / cell).astype(int)
    if 0 <= i < h.shape[0] and 0 <= j < h.shape[1] and not np.isnan(h[i, j]):
        return float(h[i, j])
    valid = np.argwhere(~np.isnan(h))
    k = np.argmin(np.linalg.norm(valid - [i, j], axis=1))
    return float(h[tuple(valid[k])])


def new_object_usda(ws: WS, oid: str, asset: str, x, y, z, yaw_deg, rgb) -> tuple[str, dict]:
    ext = model_extent(ws.live / "library" / asset / "model.usda")
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    color = f"\n            color3f primvars:body_color = ({rgb[0]:.3f}, {rgb[1]:.3f}, {rgb[2]:.3f})" if rgb is not None else ""
    text = f'''#usda 1.0
(
    defaultPrim = "{oid}"
    doc = "{oid}: {asset} added by {ws.agent} (scene_ws.py add)"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "{oid}"
{{
    def Scope "visuals"
    {{
        def Xform "v0" (
            instanceable = true
            prepend references = @../library/{asset}/model.usda@
        )
        {{
            matrix4d xformOp:transform = ( ({c:.6f}, {s:.6f}, 0, 0), ({-s:.6f}, {c:.6f}, 0, 0), (0, 0, 1, 0), ({x:.4f}, {y:.4f}, {z:.4f}, 1) )
            uniform token[] xformOpOrder = ["xformOp:transform"]{color}
        }}
    }}

    def Scope "collision"
    {{
        def Cube "box" (
            apiSchemas = ["PhysicsCollisionAPI", "MjcCollisionAPI"]
        )
        {{
            uniform token purpose = "guide"
            double size = 1
            matrix4d xformOp:transform = ( ({c * ext[0]:.6f}, {s * ext[0]:.6f}, 0, 0), ({-s * ext[1]:.6f}, {c * ext[1]:.6f}, 0, 0), (0, 0, {ext[2]:.6f}, 0), ({x:.4f}, {y:.4f}, {z + ext[2] / 2:.4f}, 1) )
            uniform token[] xformOpOrder = ["xformOp:transform"]
        }}
    }}
}}
'''
    meta = {"id": oid, "build": read_json(ws.live / "library" / asset / "meta.json", {}).get("kind", asset), "pose": [x, y, z, float(np.radians(yaw_deg))],
            "decision": {"build": "library", "asset": asset, "added_by": ws.agent}, "info": {}, "moved_m": 0.0, "growth_choice": 0}
    return text, meta


def update_index(ws: WS, put: list[dict], drop: set[str]) -> tuple[Path, Path]:
    """A temp copy of live/objects/index.json with `put` entries replaced/added and `drop` removed (caller commits it)."""
    path = ws.live / "objects" / "index.json"
    cur = [m for m in read_json(path, []) if m["id"] not in drop and m["id"] not in {p["id"] for p in put}] + put
    tmp = tmp_beside(path)
    tmp.write_text(json.dumps(sorted(cur, key=lambda m: m["id"]), indent=1))
    return tmp, path


def cmd_add(ws: WS, a) -> None:
    zone = a.zone
    ws.require(f"zone:{zone}")
    if zone not in ws.zones():
        raise SystemExit(f"no zone {zone}")
    if a.usda:
        oid = a.id or Path(a.usda).stem
        text = Path(a.usda).read_text()
        meta = read_json(Path(a.usda).with_suffix(".json")) or {"id": oid, "build": "added", "pose": a.at + [0.0] if a.at else [0, 0, 0, 0], "decision": {"added_by": ws.agent}}
        sync_library(ws, referenced_assets(text))
    else:
        sync_library(ws, {a.asset})
        oid = a.id or f"add_{a.asset}_{int(now() * 1000) % 10**9:09d}"
        x, y = a.at[:2]
        z = a.at[2] if len(a.at) > 2 else ground_z(ws, (x, y))
        rgb = None if a.color is None else srgb_primvar(a.color)
        text, meta = new_object_usda(ws, oid, a.asset, x, y, z, a.yaw, rgb)
    where = ws.zone_at(meta["pose"][:2])
    if where != zone:
        raise SystemExit(f"{oid} at {meta['pose'][:2]} is in zone {where}, not {zone}: take {where}'s lease and add it there")
    if oid in ws.membership():
        raise SystemExit(f"{oid} already exists")
    obj = ws.live / "objects" / f"{oid}.usda"
    tmp = tmp_beside(obj)
    tmp.write_text(text)

    def edit(layer):
        from pxr import Sdf

        spec = over_path(layer, f"/{ROOT}/things/{prim_name(meta, ws.live / 'library')}")
        spec.specifier = Sdf.SpecifierDef
        spec.typeName = "Xform"
        spec.customData = {"id": oid}
        spec.referenceList.Prepend(Sdf.Reference(f"../../objects/{oid}.usda"))

    from pxr import Sdf

    path = ws.layers / "zones" / f"{zone}.usda"
    detail = {"id": oid, "zone": zone, "asset": a.asset}
    with ws.lock(f"layer_zones/{zone}.usda"):
        layer = Sdf.Layer.CreateAnonymous(".usda")
        layer.ImportFromString(path.read_text())
        edit(layer)
        ztmp = tmp_beside(path)
        ztmp.write_text(layer.ExportToString())
        renames = [(tmp, obj), update_index(ws, [meta], set()), (ztmp, path)]
        if a.no_looks:
            v = ws.commit("add", f"zones/{zone}.usda", detail, renames)
        else:
            # the looks computed with the new object's staged file, landing in the same commit as it
            compute = path.with_name(f".{zone}.{os.getpid()}.looks_src.usda")
            compute.write_text(layer.ExportToString().replace(f"@../../objects/{oid}.usda@", f"@{tmp}@"))
            try:
                v = make_looks(ws, f"zone_{zone}", source=compute, with_renames=renames, op="add", layer=f"zones/{zone}.usda", detail=detail)["v"]
            finally:
                compute.unlink(missing_ok=True)
    print(f"v{v} add {oid} to {zone}" + ("" if a.no_looks else " with its looks"))


def cmd_remove(ws: WS, a) -> None:
    zone = ws.zone_of(a.id)
    ws.require(f"zone:{zone}")

    from pxr import Sdf

    renames, name = [], ws.prim(a.id).rsplit("/", 1)[1]
    with ws.lock(f"layer_zones/{zone}.usda"), ws.lock(f"layer_placement/{zone}.usda"):
        # the definition, any placement over of it and its index entry go in one commit (no dangling over between)
        for rel in (f"zones/{zone}.usda", f"placement/{zone}.usda"):
            path = ws.layers / rel
            layer = Sdf.Layer.CreateAnonymous(".usda")
            layer.ImportFromString(path.read_text())
            things = layer.GetPrimAtPath(f"/{ROOT}/things")
            if things and name in things.nameChildren:
                del things.nameChildren[name]
                t = tmp_beside(path)
                t.write_text(layer.ExportToString())
                renames.append((t, path))
        renames.append(update_index(ws, [], {a.id}))
        v = ws.commit("remove", f"zones/{zone}.usda", {"id": a.id, "zone": zone}, renames)
    print(f"v{v} removed {a.id} from {zone} (its file stays in live/objects until gc)")


# ---------------------------------------------------------------------- owner layers made elsewhere
def cmd_put(ws: WS, a) -> None:
    from pxr import Sdf

    if a.layer not in OWNER_LAYERS:
        raise SystemExit(f"put takes an owner layer: {OWNER_LAYERS}")
    ws.require(f"layer:{a.layer}")
    layer = Sdf.Layer.OpenAsAnonymous(str(a.file))
    if layer is None:
        raise SystemExit(f"{a.file} does not open as USD")
    renames = []
    for f in a.asset or []:
        dst = ws.layers / Path(f).name
        tmp = tmp_beside(dst)
        subprocess.run(["cp", "-c", str(f), str(tmp)], check=True)
        renames.append((tmp, dst))
    # people walk at the traffic map's walkway heights: each point on the street's drawn ground, else they float or sink
    if a.layer == "traffic" and (ws.layers / "street.usda").exists() and subprocess.run(
            [sys.executable, str(VERIFY / "walkway_ground_check.py"), str(a.file), "--street", str(ws.layers / "street.usda")]).returncode:
        raise SystemExit("traffic not put: a walkway point is off the street's ground (walkway_ground_check.py)")
    path = ws.layers / f"{a.layer}.usda"
    tmp = tmp_beside(path)
    tmp.write_text(layer.ExportToString())
    root = ws.live / "scene.usda"
    new_root = ws.root_text(owner_extra=(a.layer,))
    if new_root != root.read_text():
        # a slot added to OWNER_LAYERS since init: the root that names it lands in the same commit
        tmp_r = tmp_beside(root)
        tmp_r.write_text(new_root)
        renames.append((tmp_r, root))
    with ws.lock(f"layer_{a.layer}.usda"):
        v = ws.commit("put", f"{a.layer}.usda", {"from": str(a.file), "assets": [Path(f).name for f in a.asset or []]}, renames + [(tmp, path)])
    print(f"v{v} put {a.layer}")
    after_publish(ws, a.layer)


# ---------------------------------------------------------------------- generators, writing only their own layer / zone
# the street ground's gates (street_gate in `gen layout`, ground_cover_check in `validate`) run only with
# R2S_STREET_GATE=1 until the spline street layer is live: the street layer live now is the old low-level one
STREET_GATE = os.environ.get("R2S_STREET_GATE") == "1"


def street_gate(ws: WS, st: Path, py: str) -> subprocess.CompletedProcess:
    """street_builder.py on a staged layout, then its two checks: every level watertight (no open edge inside its
    network.json's levels) and ground_cover_check.py (no uncovered walkable or road ground, none of the layout's own
    ground showing, no two ground faces fighting). The returncode of the first that fails."""
    out = st / "street_check" / "street.usda"
    rep = st / "street_check"
    r = subprocess.run([py, SCRIPTS / "street_builder.py", ws.root, out, "--layout", st / "model" / "layout", "--report", rep])
    if r.returncode != 0:
        return r
    levels = (read_json(rep / "network.json", {}) or {}).get("levels", {})
    bad = {k: v.get("open_inside") for k, v in levels.items() if v.get("open_inside")}
    if bad:
        print(f"street_builder: open edges inside the ground (cracks, T-junctions) per level: {bad}")
        return subprocess.CompletedProcess(r.args, 1)
    return subprocess.run([py, SCRIPTS.parent / "verify" / "ground_cover_check.py", ws.root,
                           "--layout", st / "model" / "layout", "--street", out, "--out", ws.ws / "staging" / f"ground_cover_{os.getpid()}"])


def regenerate_put_layer(ws: WS, layer: str, script: str, why: str) -> int:
    """A derived owner layer rebuilt by its script into staging and put in one commit (the caller holds its lease)."""
    out = ws.ws / "staging" / f"{layer}_{why.replace(' ', '_')}_{os.getpid()}" / f"{layer}.usda"
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        run([sys.executable, SCRIPTS / script, ws.root, out])
        # the street's ground colliders follow its drawn ground: no hole, no sag or step past the map's voxel size
        if layer == "street" and subprocess.run([sys.executable, str(VERIFY / "ground_collision_check.py"), str(out),
                                                 "--map", str(ws.root / "map_points.npz")]).returncode:
            raise SystemExit("street not published: its colliders leave a hole or sag under its ground (ground_collision_check.py)")
        path = ws.layers / f"{layer}.usda"
        tmp = tmp_beside(path)
        shutil.copy(out, tmp)
        with ws.lock(f"layer_{layer}.usda"):
            return ws.commit("put", f"{layer}.usda", {"from": f"{script} {why}", "assets": []}, [(tmp, path)])
    finally:
        shutil.rmtree(out.parent, ignore_errors=True)


def mesh_faces(path: Path) -> int:
    """Faces in every mesh of a layer opened on its own (all variants as authored)."""
    from pxr import Usd, UsdGeom

    st = Usd.Stage.Open(str(path))
    return sum(len(UsdGeom.Mesh(p).GetFaceVertexCountsAttr().Get() or []) for p in st.Traverse() if p.IsA(UsdGeom.Mesh))


# Owner layers derived from other layers, rebuilt in this order after a publish of any layer they follow, each by its
# own script, as its owner would make it: (layer, follows, regenerate(ws, why) -> version).
DERIVED = [
    ("dock", ("layout",), lambda ws, why: gen_dock(ws)),
    ("facade_detail", ("layout", "dock"), lambda ws, why: gen_facade_detail(ws, [], looks=True)),  # it keeps out of dock.py's doorways
    # the street (roads and sidewalks, the visible ground) before what lies on it: decals and paint drape on it
    ("street", ("layout", "traffic"), lambda ws, why: regenerate_put_layer(ws, "street", "street_builder.py", why)),
    ("decals", ("layout", "street"), lambda ws, why: regenerate_put_layer(ws, "decals", "decals.py", why)),
    ("markings", ("layout", "traffic", "street"), lambda ws, why: regenerate_put_layer(ws, "markings", "road_markings.py", why)),
    # objects onto the street at the low level (settle.py): after the street, or the objects, move
    ("settle", ("layout", "street", "objects"), lambda ws, why: gen_settle(ws, why)),
]


# publishes that move what stairs and doors stand on or lead to: walkable_check.py runs after each (it reports, never blocks)
WALKABLE_AFTER = ("layout", "dock", "street", "objects")


def walkable_report(ws: WS, why: str) -> bool:
    """walkable_check.py on the live scene (colliders and the coarsest visible lod): every undecided failure printed
    loudly; True when none."""
    r = subprocess.run([sys.executable, str(VERIFY / "walkable_check.py"), str(ws.root), str(ws.live / "scene.usda")],
                       capture_output=True, text=True)
    fails = [l for l in r.stdout.splitlines() if l.startswith("FAIL")]
    if r.returncode == 0:
        print(f"walkable_check after {why}: every staircase and door walkable (or kept with a reason)")
        return True
    bar = "!" * 100
    print(f"{bar}\nWALKABLE_CHECK FAILS after {why}: {len(fails)} undecided (SIM_BUILD/verify/walkable.json)\n" + "\n".join(fails)
          + (f"\n{r.stderr[-2000:]}" if not fails else "") + f"\n{bar}")
    return False


# publishes that change what a reported view shows: view_regression.py renders every reported view after each
REGRESSION_AFTER = ("layout", "dock", "street")


def view_regression_report(ws: WS, why: str) -> None:
    """view_regression.py on the live scene: every view someone reported a problem from (verify/jeff_views/views.jsonl),
    rendered as World Builder draws it beside the previous run; prints the sheet's path (never blocks)."""
    views = ws.root / "verify" / "jeff_views" / "views.jsonl"
    if not views.exists():
        return
    r = subprocess.run([sys.executable, str(VERIFY / "view_regression.py"), str(ws.root)], capture_output=True, text=True)
    print(f"view_regression after {why}: " + (r.stdout.strip().splitlines()[-1] if r.returncode == 0 and r.stdout.strip()
                                              else f"failed ({r.stderr.strip()[-300:]})"))


# publishes whose colliders the recorded walk could run into: walk_clearance_check.py reports after each, on a map whose
# rules ask for it (model/walk_clearance.json), and gates gen layout and gen dock there
WALK_CLEARANCE_AFTER = ("layout", "dock", "objects")


def walk_clearance(ws: WS, only: Path | None = None, pieces: Path | None = None) -> int | None:
    """walk_clearance_check.py: no collider where the recording's robot walked (doors and the rest the map allows aside),
    on the live scene or only the staged layer `only`; its exit code, or None on a map without the rule."""
    rules = ws.root / "model" / "walk_clearance.json"
    if not rules.exists():
        return None
    cmd = [sys.executable, str(VERIFY / "walk_clearance_check.py"), str(ws.live / "scene.usda"), "--rules", str(rules)]
    cmd += ["--only", str(only)] if only else []
    cmd += ["--pieces", str(pieces)] if pieces else []
    return subprocess.run(cmd).returncode


def after_publish(ws: WS, published: str) -> None:
    """Every derived layer that follows `published`, in DERIVED's order, each under its own lease: taken for the run
    and released after when free (or already ours), skipped with a note when someone else holds it (they are editing
    it, and regenerate it themselves), never written around it. A layer not made yet is left alone. Then, after a
    publish in WALKABLE_AFTER, walkable_check.py reports (it never blocks the publish)."""
    try:
        after_publish_derived(ws, published)
    finally:
        if published in WALKABLE_AFTER:
            walkable_report(ws, f"the {published} publish")
        if published in REGRESSION_AFTER:
            view_regression_report(ws, f"the {published} publish")
        if published in WALK_CLEARANCE_AFTER:
            walk_clearance(ws)
        if published == "street" and (ws.layers / "traffic.usda").exists():
            # a new street ground can leave the traffic's walkways above or under it (a report: the traffic is regenerated by hand)
            subprocess.run([sys.executable, str(VERIFY / "walkway_ground_check.py"), str(ws.live / "scene.usda"),
                            "--street", str(ws.layers / "street.usda")])


def after_publish_derived(ws: WS, published: str) -> None:
    for layer, follows, regenerate in DERIVED:
        if published not in follows or not (ws.layers / f"{layer}.usda").exists():
            continue
        name = f"layer:{layer}"
        cur = read_json(ws.lease_path(name))
        ours = bool(cur and cur["agent"] == ws.agent and cur["expires"] > now())
        if cur and not ours and cur["expires"] > now():
            print(f"{layer} not regenerated after the {published} publish: {cur['agent']} holds {name} until {iso(cur['expires'])}")
            ws.commit("skip-derived", f"{layer}.usda", {"after": published, "held_by": cur["agent"]})
            continue
        if not ours:
            ws.lease_take(name, 1800, f"auto: regenerating after the {published} publish")
        try:
            v = regenerate(ws, f"after a {published} publish")
            print(f"v{v} {layer} regenerated after the {published} publish")
        finally:
            if not ours:
                ws.lease_release(name)


def gen_settle(ws: WS, why: str = "by hand") -> int:
    """settle.py on the live scene (its own layer muted), published as layers/settle in one commit, the root given
    the layer's slot the first time; its per-object report in ws/renders/settle.json. Needs layer:settle."""
    ws.require("layer:settle")
    out = ws.ws / "staging" / f"settle_{os.getpid()}" / "settle.usda"
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        run([sys.executable, SCRIPTS / "settle.py", ws.root, out, "--report", ws.ws / "renders" / "settle.json"])
        path = ws.layers / "settle.usda"
        tmp = tmp_beside(path)
        shutil.copy(out, tmp)
        renames = [(tmp, path)]
        root = ws.live / "scene.usda"
        new_root = ws.root_text(owner_extra=("settle",))
        if new_root != root.read_text():
            tmp_r = tmp_beside(root)
            tmp_r.write_text(new_root)
            renames.append((tmp_r, root))
        with ws.lock("layer_settle.usda"):
            return ws.commit("put", "settle.usda", {"from": f"settle.py {why}", "assets": []}, renames)
    finally:
        shutil.rmtree(out.parent, ignore_errors=True)


def gen_dock(ws: WS, rest: list | None = None, looks: bool = True) -> int:
    """dock.py against the live layout and objects, published as layers/dock (its solids, the door panels it sets into
    their openings, and the layout cut it makes). rest: dock.py's own arguments; None = those of the last dock
    publish (its --region list), as a regeneration after a layout publish runs it."""
    if rest is None:
        last = next((e for e in reversed(ws.changes(0)) if e.get("op") == "publish" and e.get("layer") == "dock.usda"), {})
        rest = list(last.get("args") or [])
    ws.require("layer:dock")
    st = staging(ws, "dock")
    try:
        # dock.py --scene on a stub scene: the live layout at ground/laid, every object at things/<kind>_<id>; what it
        # adds (ground/dock, the door panels' transforms, dock/layout_cut.usda) is carried into the dock layer
        stub = st / "stub"
        stub.mkdir()
        os.symlink(ws.root / "model" / "layout", stub / "layout")
        os.symlink(ws.live / "objects", stub / "objects")
        names = {oid: name for oid, (_, name) in ws.defined().items()}
        (stub / "scene.usda").write_text(EMPTY + f'''
def Xform "{ROOT}"
{{
def Scope "ground"
{{
    def Xform "laid" (
        prepend references = @layout/layout.usda@
    )
    {{
    }}
}}

def Scope "things"
{{
{"".join(obj_ref_text(o, names[o]).replace("../../objects", "objects") for o in sorted(names))}    }}
}}
''')
        run([sys.executable, SCRIPTS / "dock.py", st, st / "model", "--scene", stub / "scene.usda", *rest])
        from pxr import Sdf

        stub_layer = Sdf.Layer.OpenAsAnonymous(str(stub / "scene.usda"))

        def doors(layer, n):
            things = layer.GetPrimAtPath(f"/{ROOT}/things")
            if things:
                for c in list(things.nameChildren):
                    del things.nameChildren[c.name]
            src = stub_layer.GetPrimAtPath(f"/{ROOT}/things")
            for c in src.nameChildren:
                if "xformOp:transform" in c.attributes:
                    o = over_path(layer, f"/{ROOT}/things/{c.name}")
                    for an in ("xformOp:transform", "xformOpOrder"):
                        at = c.attributes[an]
                        Sdf.AttributeSpec(o, an, at.typeName, variability=at.variability).default = at.default
            cut = f"../dock.v{n}/layout_cut.usda"
            layer.subLayerPaths[:] = [cut] if (stub / "dock" / "layout_cut.usda").exists() else []

        for f in ("docks.json", "overview.png"):
            if (st / "model" / "dock" / f).exists():
                shutil.copy2(st / "model" / "dock" / f, stub / "dock" / f)
        # no dock collider spans the street over the robot's head (a ceiling box fitted past its hall roofed the road)
        if subprocess.run([sys.executable, str(VERIFY / "collider_hull_check.py"), str(ws.live / "scene.usda"),
                           "--instead", str(ws.layers / "dock.usda"), str(stub / "dock" / "dock.usda")]).returncode:
            raise SystemExit("dock not published: a collider's hull covers street it does not (collider_hull_check.py)")
        if walk_clearance(ws, stub / "dock" / "dock.usda"):
            raise SystemExit("dock not published: a collider stands where the recording's robot walked (walk_clearance_check.py)")
        return publish_dir(ws, "dock", stub / "dock", "dock.usda", "dock.usda", {"args": rest}, doors, looks=looks)
    finally:
        shutil.rmtree(st, ignore_errors=True)

def gen_facade_detail(ws: WS, rest: list, looks: bool = True) -> int:
    """The relief over the layout's wall bays (facade_detail.py reads model/layout), published as layers/facade_detail."""
    ws.require("layer:facade_detail")
    st = staging(ws, "facade_detail")
    try:
        run([sys.executable, SCRIPTS / "facade_detail.py", st, st / "model", *rest])
        sync_library(ws, referenced_assets((st / "model" / "facade_detail" / "facade_detail.usda").read_text()), [st / "model" / "library"])
        layer_path = ws.layers / "facade_detail.usda"
        if not layer_path.exists():
            # the first publish: a layer naming a version publish_dir repoints (the root names it in the same commit)
            layer_path.write_text(f'#usda 1.0\n(\n    defaultPrim = "{ROOT}"\n)\n\nover "{ROOT}"\n{{\n    over "walls"\n    {{\n'
                                  f'        def Xform "detail" (\n            prepend references = @../facade_detail.v0/facade_detail.usda@\n'
                                  f'        )\n        {{\n        }}\n    }}\n}}\n')
        v = publish_dir(ws, "facade_detail", st / "model" / "facade_detail", "facade_detail.usda", "facade_detail.usda", {"args": rest}, looks=looks)
        if "@layers/facade_detail.usda@" not in (ws.live / "scene.usda").read_text():
            with ws.lock("_commit"):
                ws.write_root()
        return v
    finally:
        shutil.rmtree(st, ignore_errors=True)


def staging(ws: WS, what: str) -> Path:
    """A sim_build-shaped folder for one generator run: the inputs linked, model/ an APFS clone of the live sources."""
    st = ws.ws / "staging" / f"{what}_{safe(ws.agent)}_{os.getpid()}"
    st.mkdir(parents=True)
    for name in INPUT_FILES + ["verify"]:
        if (ws.root / name).exists():
            os.symlink(ws.root / name, st / name)
    (st / "model").mkdir()
    for p in (ws.root / "model").iterdir():
        if p.is_symlink():
            if p.name in ("objects", "layout", "dock", "traffic", "library"):
                subprocess.run(["cp", "-cR", str(p.resolve()), str(st / "model" / p.name)], check=True)
        else:
            subprocess.run(["cp", "-cR", str(p), str(st / "model" / p.name)], check=True)
    return st


def publish_dir(ws: WS, kind: str, src: Path, layer_rel: str, ref_file: str, op_detail: dict, extra_layer_fn=None,
                looks: bool = True) -> int:
    """src becomes live/<kind>.v<N> (a new folder: readers of the old one are untouched), the owner layer is pointed at
    it in one commit, model/<kind> is relinked, and versions older than the previous one are removed."""
    from pxr import Sdf

    n = max([int(p.name.split(".v")[1]) for p in ws.live.glob(f"{kind}.v*") if p.name.split(".v")[1].isdigit()] + [0]) + 1
    dst = ws.live / f"{kind}.v{n}"
    subprocess.run(["cp", "-cR", str(src), str(dst)], check=True)
    try:
        localize_checked([dst], ws.live)
    except SystemExit:
        shutil.rmtree(dst)
        raise
    layer_path = ws.layers / layer_rel
    with ws.lock(f"layer_{layer_rel}"):
        layer = Sdf.Layer.CreateAnonymous(".usda")
        layer.ImportFromString(layer_path.read_text())

        def visit(path):
            spec = layer.GetObjectAtPath(path)
            if isinstance(spec, Sdf.PrimSpec):
                lo = spec.referenceList
                items = list(lo.prependedItems)
                if any(f"/{kind}.v" in r.assetPath for r in items):
                    lo.prependedItems = [Sdf.Reference(f"../{kind}.v{n}/{ref_file}", r.primPath) if f"/{kind}.v" in r.assetPath else r for r in items]

        layer.Traverse(Sdf.Path.absoluteRootPath, visit)
        layer.subLayerPaths[:] = [s.replace(s.split("/")[1], f"{kind}.v{n}") if f"/{kind}.v" in s else s for s in layer.subLayerPaths]
        if extra_layer_fn:
            extra_layer_fn(layer, n)
        tmp = tmp_beside(layer_path)
        tmp.write_text(layer.ExportToString())
        link = ws.root / "model" / kind
        tmp_link = link.with_name(f".{kind}.{os.getpid()}.lnk")
        os.symlink(f"../live/{kind}.v{n}", tmp_link)
        renames, detail = [(tmp, layer_path), (tmp_link, link)], {kind: f"{kind}.v{n}", **op_detail}
        if looks:
            # its looks computed from the staged layer and swapped in with it: never new pieces under old looks
            v = make_looks(ws, kind, source=tmp, with_renames=renames, op="publish", layer=layer_rel, detail=detail)["v"]
        else:
            v = ws.commit("publish", layer_rel, detail, renames)
    prune_versions(ws, kind)
    return v


# how long a replaced live/<kind>.vN folder stays: a sim reads the live root as is and keeps its files open for its run
KEEP_REPLACED_S = 24 * 3600


def prune_versions(ws: WS, kind: str, keep: int = 2) -> None:
    """Keep the newest `keep` live/<kind>.vN folders, any replaced less than KEEP_REPLACED_S ago (a running sim may still
    read it: the sim loads the live root itself), and any a layer still names."""
    named = "".join(p.read_text() for p in ws.layers.glob("[!.]*.usda"))
    versions = sorted((int(p.name.split(".v")[1]), p) for p in ws.live.glob(f"{kind}.v*") if p.name.split(".v")[1].isdigit())
    for (_, old), (_, newer) in zip(versions[:-keep], versions[1:]):
        if f"{old.name}/" not in named and now() - newer.stat().st_mtime > KEEP_REPLACED_S:
            shutil.rmtree(old)


def run(cmd: list, **kw) -> None:
    print("$", " ".join(map(str, cmd)), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def cmd_gen(ws: WS, a) -> None:
    py = sys.executable
    if a.what == "objects":
        if not a.zone:
            raise SystemExit("gen objects needs --zone Z[,Z2,...] (it publishes only those zones)")
        for z in a.zone:
            ws.require(f"zone:{z}")
        st = staging(ws, f"objects_{'_'.join(a.zone)}")
        try:
            shutil.rmtree(st / "model" / "objects")
            (st / "model" / "objects").mkdir()
            run([py, SCRIPTS / "build_objects.py", st, *a.rest])
            # nothing solid where the camera was (a viewframe camera inside a collider, the walked camera through one):
            # such a build is not published (vf08 at v1808: a truck placed around the camera)
            # (only the objects these zones publish: a build of the whole map moves others it does not publish)
            report = st / "clearance.json"
            subprocess.run([py, str(VERIFY / "clearance_check.py"), str(ws.root), "--objects", str(st / "model" / "objects"),
                            "--json", str(report)], capture_output=True, text=True)
            members = ws.membership()
            index = {m["id"]: m for m in read_json(st / "model" / "objects" / "index.json", [])}
            mine = lambda oid: members.get(oid, ws.zone_at(index[oid]["pose"][:2]) if oid in index else None) in a.zone
            bad = [b for b in read_json(report, {}).get("problems", []) if mine(b["object"])]
            if bad:
                raise SystemExit("\n".join(f"  {b['object']}: {b['what']} at {b['at']}" for b in bad)
                                 + "\nnot published: an object stands where the camera was (clearance_check.py)")
            for z in a.zone:
                publish_zone(ws, z, st / "model" / "objects", a.no_looks)
            after_publish(ws, "objects")
        finally:
            shutil.rmtree(st, ignore_errors=True)
    elif a.what == "layout":
        ws.require("layer:layout")
        st = staging(ws, "layout")
        try:
            run([py, SCRIPTS / "layout.py", st, st / "model", *a.rest])
            sync_library(ws, referenced_assets((st / "model" / "layout" / "layout.usda").read_text()), [st / "model" / "library"])
            # the gate: no road drawn on what the lidar calls sidewalk (a patch over 0.5 m2 refuses the publish)
            gate = subprocess.run([py, SCRIPTS.parent / "verify" / "surface_label_check.py", ws.root,
                                   "--layout", st / "model" / "layout", "--out", ws.ws / "staging" / f"label_check_{os.getpid()}"])
            # and the looks of duplicate wall lines carried onto the line kept
            if gate.returncode == 0:
                gate = subprocess.run([py, SCRIPTS.parent / "verify" / "facade_decision_check.py", st / "model" / "layout"])
            # and walls meet the ground (no light under a wall's base)
            if gate.returncode == 0:
                gate = subprocess.run([py, SCRIPTS.parent / "verify" / "wall_base_check.py", ws.root,
                                       "--layout", st / "model" / "layout", "--dock", ws.layers / "dock.usda"])
            # and the ground the street builder makes from it joins without a crack at every level and covers the
            # walkable and road area with nothing of the layout's ground showing and nothing flickering
            # and nothing the map forbids stands where the recording's robot walked (its rule: model/walk_clearance.json)
            if gate.returncode == 0 and walk_clearance(ws, st / "model" / "layout" / "layout.usda", st / "model" / "layout" / "pieces.json"):
                gate = subprocess.CompletedProcess([], 1)
            if gate.returncode == 0 and STREET_GATE:
                gate = street_gate(ws, st, py)
            if gate.returncode != 0:
                kept = ws.live / "layout_refused"  # beside layout.vN, so its ../library references resolve
                shutil.rmtree(kept, ignore_errors=True)
                shutil.copytree(st / "model" / "layout", kept)
                raise SystemExit(f"layout not published: a check above failed (surface_label_check.py / facade_decision_check.py / wall_base_check.py / walk_clearance_check.py / "
                                 f"street_builder.py's watertight check / ground_cover_check.py; the refused layout: {kept})")
            v = publish_dir(ws, "layout", st / "model" / "layout", "layout.usda", "layout.usda", {"args": a.rest}, looks=not a.no_looks)
            print(f"v{v} published layout with its looks; the dock layer's layout_cut names layout pieces by number: "
                  f"the dock owner reruns `gen dock` against this layout")
            after_publish(ws, "layout")
        finally:
            shutil.rmtree(st, ignore_errors=True)
    elif a.what == "facade_detail":
        # the relief over the layout's wall bays; after_publish reruns it after every layout publish
        v = gen_facade_detail(ws, a.rest, looks=not a.no_looks)
        print(f"v{v} published facade_detail")
    elif a.what == "settle":
        v = gen_settle(ws)
        print(f"v{v} published settle")
    elif a.what == "dock":
        v = gen_dock(ws, a.rest, looks=not a.no_looks)
        print(f"v{v} published dock with its looks")
        after_publish(ws, "dock")
    else:
        raise SystemExit("gen objects|layout|dock|facade_detail|settle")


def placement_baked_in(ws: WS, zone: str, ids: list[str], new_index: dict) -> list[str]:
    """The objects whose placement over (a rotate or place on top of the old build) the new build already makes: its
    new pose is the old pose moved by the over (facing.py now turns a street light the way relations' rotate did).
    Kept, the over would move them twice."""
    from pxr import Gf

    def pose(p):
        return Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), float(np.degrees(p[3])))) * Gf.Matrix4d().SetTranslate(Gf.Vec3d(*p[:3]))

    old_index, out = ws.objects_index(), []
    for oid in ids:
        _, over = current_matrix(ws, oid, zone)
        if over is None or oid not in old_index:
            continue
        moved, new = pose(old_index[oid]["pose"]) * over, pose(new_index[oid]["pose"])
        turn = np.degrees(np.arctan2(moved[0][1], moved[0][0]) - np.arctan2(new[0][1], new[0][0]))
        # 2 deg and 5 cm: the rounding of a pose written to the index and a turn given in tenths of a degree
        if abs((turn + 180) % 360 - 180) < 2 and np.hypot(moved[3][0] - new[3][0], moved[3][1] - new[3][1]) < 0.05:
            out.append(oid)
    return out


def publish_zone(ws: WS, zone: str, built: Path, no_looks: bool = False) -> int:
    """From a full build_objects.py run, publish only zone's objects: those its layer defines now (they stay in it
    wherever the build moved them) and new ones whose pose falls in it. Objects of the zone the build no longer
    places leave it."""
    import re

    defined = ws.defined()
    members = {oid: z for oid, (z, _) in defined.items()}
    new_index = {m["id"]: m for m in read_json(built / "index.json", [])}
    mine = {oid for oid, m in new_index.items() if members.get(oid, ws.zone_at(m["pose"][:2])) == zone}
    names = ws.prim_names(new_index[o] for o in mine)
    # an object whose kind changed is renamed: its placement over follows it in the same commit
    renamed = {defined[o][1]: names[o] for o in mine if o in defined and defined[o][1] != names[o]}
    gone = {oid for oid, z in members.items() if z == zone and oid not in new_index}
    baked = placement_baked_in(ws, zone, sorted(mine), new_index)
    renames, used = [], set()
    for oid in sorted(mine):
        for suffix in (".usda", ".json", ".glb"):
            f = built / f"{oid}{suffix}"
            if f.exists():
                dst = ws.live / "objects" / f.name
                tmp = tmp_beside(dst)
                subprocess.run(["cp", "-c", str(f), str(tmp)], check=True)
                renames.append((tmp, dst))
        text = (built / f"{oid}.usda").read_text()
        used |= referenced_assets(text)
        for x in re.findall(r"@(tex_[^@]+)@", text):
            dst = ws.live / "objects" / x
            tmp = tmp_beside(dst)
            subprocess.run(["cp", "-c", str(built / x), str(tmp)], check=True)
            renames.append((tmp, dst))
    sync_library(ws, used, [built.parent / "library"])
    renames.append(update_index(ws, [new_index[o] for o in mine], gone))
    path = ws.layers / "zones" / f"{zone}.usda"
    detail = {"zone": zone, "objects": len(mine), "removed": sorted(gone), "added": sorted(mine - set(members))}
    with ws.lock(f"layer_zones/{zone}.usda"), ws.lock(f"layer_placement/{zone}.usda"):
        tmp = tmp_beside(path)
        tmp.write_text(zone_layer_text(names))
        renames.append((tmp, path))
        if baked or renamed:
            # a placement over the new build already makes (facing.py turns what relations' rotate did): dropped in
            # the same commit, or for one version the object is moved twice
            from pxr import Sdf

            ppath = ws.layers / "placement" / f"{zone}.usda"
            pl = Sdf.Layer.CreateAnonymous(".usda")
            pl.ImportFromString(ppath.read_text())
            for oid in baked:
                spec = pl.GetPrimAtPath(f"/{ROOT}/things/{defined.get(oid, (None, oid))[1]}")
                for name in ("xformOp:transform", "xformOpOrder"):
                    if spec and name in spec.attributes:
                        spec.RemoveProperty(spec.attributes[name])
                if spec and not spec.properties and not spec.nameChildren:
                    del pl.GetPrimAtPath(f"/{ROOT}/things").nameChildren[defined.get(oid, (None, oid))[1]]
            things = pl.GetPrimAtPath(f"/{ROOT}/things")
            for old, new in renamed.items():
                if things and old in things.nameChildren:
                    things.nameChildren[old].name = new
            ptmp = tmp_beside(ppath)
            ptmp.write_text(pl.ExportToString())
            renames.append((ptmp, ppath))
            detail["placement_dropped"] = baked
            detail["renamed"] = renamed
        if no_looks:
            v = ws.commit("gen-objects", f"zones/{zone}.usda", detail, renames)
        else:
            # looks from the new build's own files (staged), so they land with the objects they dress
            compute = path.with_name(f".{zone}.{os.getpid()}.looks_src.usda")
            compute.write_text(zone_layer_text(names).replace("@../../objects/", f"@{built}/"))
            try:
                v = make_looks(ws, f"zone_{zone}", source=compute, with_renames=renames, op="gen-objects",
                               layer=f"zones/{zone}.usda", detail=detail)["v"]
            finally:
                compute.unlink(missing_ok=True)
    print(f"v{v} zone {zone}: {len(mine)} objects published, {len(gone)} removed, {len(mine - set(members))} new"
          + (f", placement dropped for {baked} (the build now places them so)" if baked else "") + ("" if no_looks else ", with its looks")
          + (f"; renamed {renamed} (the dock and settle layers name them anew on their next gen)" if renamed else ""))
    return v


def cmd_model_sync(ws: WS, a) -> None:
    """An edited model in the asset cache (its USD, textures, meta.json) into live/library, in one commit: every placed
    copy picks it up. Needs the lease model:<asset>; the cache is the one copy of a model, edited there."""
    ws.require(f"model:{a.asset}")
    src = (ASSETS / a.asset).resolve()
    if not (src / "model.usda").exists():
        raise SystemExit(f"no {src / 'model.usda'}")
    dst = ws.live / "library" / a.asset
    renames = library_install(src, dst)
    if not renames:
        print(f"{a.asset}: live/library already matches the cache")
        return
    v = ws.commit("model-sync", f"library/{a.asset}", {"files": [str(d.relative_to(dst)) for _, d in renames], "note": a.note}, renames)
    print(f"v{v} {a.asset}: {len(renames)} files from the cache")


def cmd_decide(ws: WS, a) -> None:
    """Set one object's line in a model source (decisions.jsonl, placement.jsonl, model_choice.jsonl) under a lock.
    decisions need the object's zone lease (they change what is built); placement does not."""
    rec = json.loads(a.json)
    rec["id"] = a.id
    name = f"{a.file}.jsonl"
    if a.file in ("decisions", "decisions_extra"):
        members = ws.membership()
        ws.require(f"zone:{members.get(a.id) or a.zone or ''}")
    path = ws.root / "model" / name
    with ws.lock(f"model_{name}"):
        lines = [l for l in path.read_text().splitlines() if l.strip()] if path.exists() else []
        if a.merge:
            # into the object's current line (its last), keeping every field not given
            cur = next((json.loads(l) for l in reversed(lines) if json.loads(l).get("id") == a.id), {})
            rec = {**cur, **rec}
        out = [l for l in lines if json.loads(l).get("id") != a.id] + [json.dumps(rec)]
        tmp = tmp_beside(path)
        tmp.write_text("\n".join(out) + "\n")
        v = ws.commit("decide", f"model/{name}", {"id": a.id}, [(tmp, path)])
    print(f"v{v} {name}: {a.id}")


def cmd_compact(ws: WS, a) -> None:
    """Generated looks layers still in text become binary (.usdc, same content), and old versioned folders go."""
    from pxr import Sdf

    before = sum(f.stat().st_size for f in (ws.layers / "looks").glob("[!.]*.usd[ac]"))
    for text in sorted((ws.layers / "looks").glob("[!.]*.usda")):
        out = text.with_suffix(".usdc")
        tmp = text.with_name(f".{text.stem}.{os.getpid()}.tmp.usdc")
        Sdf.Layer.OpenAsAnonymous(str(text)).Export(str(tmp))
        tmp_r = tmp_beside(ws.live / "scene.usda")
        tmp_r.write_text(ws.root_text((out.name,)))
        ws.commit("compact", f"looks/{out.name}", {"from": text.name}, [(tmp, out), (tmp_r, ws.live / "scene.usda")])
        text.unlink()
    after = sum(f.stat().st_size for f in (ws.layers / "looks").glob("[!.]*.usd[ac]"))
    # the per-color texture copies the looks layers once wrote beside them, now that they name the shared set
    named = set()
    for f in (ws.layers / "looks").glob("[!.]*.usd[ac]"):
        layer = Sdf.Layer.OpenAsAnonymous(str(f))
        named |= {Path(d).name for d in layer.GetExternalAssetDependencies()} if hasattr(layer, "GetExternalAssetDependencies") else set()
        named |= {Path(a).name for a in layer.GetCompositionAssetDependencies()}
        layer.Traverse("/", lambda path: named.add(Path(layer.GetAttributeAtPath(path).default.path).name)
                       if path.IsPropertyPath() and layer.GetAttributeAtPath(path) is not None
                       and isinstance(layer.GetAttributeAtPath(path).default, Sdf.AssetPath) else None)
    stale = [t for t in (ws.layers / "looks" / "looks").glob("*.png") if t.name not in named]
    freed = sum(t.stat().st_size for t in stale)
    for t in stale:
        t.unlink()
    print(f"looks textures no layer names: {len(stale)} removed ({freed / 1e6:.0f} MB)")
    for kind in ("layout", "dock", "traffic"):
        prune_versions(ws, kind)
    print(f"looks layers {before / 1e6:.0f} MB -> {after / 1e6:.0f} MB")


USD_SUFFIXES = (".usda", ".usdc", ".usd")


def _inside(path: Path, top: Path) -> bool:
    try:
        path.resolve().relative_to(top.resolve())
        return True
    except ValueError:
        return False


def localize_file(f: Path, live: Path, landing: frozenset = frozenset()) -> list[str]:
    """f (a USD file in the live tree, or a temp file beside where it lands) made to name only files inside live: an
    asset path that is absolute or resolves outside it (a shared texture in the asset cache) has its file copied into
    live/library/materials/<sha256>.<ext> (content-addressed: one copy per content) and the path rewritten relative
    to f; a USD copied that way is localized too. Returns what is still outside (a missing file), each a problem."""
    from pxr import Sdf, UsdUtils

    live, problems = live.resolve(), []
    materials = live / "library" / "materials"
    layer = Sdf.Layer.FindOrOpen(str(f))
    if layer is None:
        return [f"{f}: does not open as USD"]
    changed = []

    def fix(path: str) -> str:
        if not path or "://" in path:
            return path
        src = Path(path) if os.path.isabs(path) else f.parent / path
        if _inside(src, live):
            # landing: files the same commit puts in place (an asset beside the layer that names it)
            if not src.exists() and str(src.resolve()) not in landing:
                problems.append(f"{f.name} names {path}, which is not there")
            if not os.path.isabs(path):
                return path
            new = os.path.relpath(src.resolve(), f.parent.resolve())
        elif not src.is_file():
            problems.append(f"{f.name} names {path}, which is not there")
            return path
        else:
            src = src.resolve()
            dst = materials / f"{hashlib.sha256(src.read_bytes()).hexdigest()[:20]}{src.suffix.lower()}"
            if not dst.exists():
                materials.mkdir(parents=True, exist_ok=True)
                tmp = tmp_beside(dst)
                if subprocess.run(["cp", "-c", str(src), str(tmp)], capture_output=True).returncode:
                    shutil.copy2(src, tmp)
                if dst.suffix in USD_SUFFIXES:
                    problems.extend(localize_file(tmp, live))
                os.replace(tmp, dst)
            new = os.path.relpath(dst, f.parent.resolve())
        changed.append(path)
        return new

    UsdUtils.ModifyAssetPaths(layer, fix)
    if changed:
        layer.Save()
    return problems


def outside_paths(f: Path, live: Path) -> list[str]:
    """Every asset path f names that is absolute or resolves outside live (a served scene names only its own files)."""
    from pxr import Sdf, UsdUtils

    layer = Sdf.Layer.FindOrOpen(str(f))
    if layer is None:
        return [f"{f}: does not open as USD"]
    named = []
    UsdUtils.ModifyAssetPaths(layer, lambda path: named.append(path) or path)
    return [f"{f} names {path}, outside {live}" for path in named
            if path and "://" not in path and (os.path.isabs(path) or not _inside(f.parent / path, live))]


def usd_files(path: Path) -> list[Path]:
    """path if it is a USD file, else every USD file under it."""
    if path.is_file():
        return [path] if path.suffix in USD_SUFFIXES else []
    return [f for f in path.rglob("*") if f.suffix in USD_SUFFIXES and f.is_file()] if path.is_dir() else []


def localize_checked(paths, live: Path, landing=()) -> None:
    """Each USD file in paths localized (localize_file), then refused (SystemExit) if any still names a file outside live."""
    files = [f for p in paths for f in usd_files(Path(p))]
    landing = frozenset(str(Path(x).resolve()) for x in landing)
    problems = [x for f in files for x in localize_file(f, live, landing)]
    problems += [x for f in files for x in outside_paths(f, live)]
    if problems:
        raise SystemExit("refused: the scene would name files outside its folder (the sim serves only its own files):\n  "
                         + "\n  ".join(problems[:30]))


def live_outside_paths(live: Path) -> list[str]:
    """outside_paths for every USD file in the live tree."""
    return [x for f in usd_files(live) for x in outside_paths(f, live)]


# ---------------------------------------------------------------------- render, validate, status
def cmd_render(ws: WS, a) -> None:
    out = Path(a.out) if a.out else ws.ws / "renders" / f"v{ws.version()}_{safe(ws.agent)}_{int(now())}"
    before = ws.version()
    cmd = [sys.executable, VERIFY / "render_viewframes.py", ws.live / "scene.usda", out, "--sim-build", ws.root]
    if a.only:
        cmd += ["--only", *a.only]
    if a.no_voxels:
        cmd += ["--no-voxels"]
    try:
        run(cmd + a.rest)
    finally:
        # render_viewframes --lod writes the leveled root and its looks beside the scene: render products, not layers
        if "--lod" in a.rest:
            lvl = a.rest[a.rest.index("--lod") + 1]
            for f in (ws.live / f"scene_lod_{lvl}.usda", ws.live / f"looks_{lvl}.usda"):
                f.unlink(missing_ok=True)
    after = ws.version()
    rec = {"version_read": before, "version_after": after, "exact": before == after, "agent": ws.agent, "t": iso(),
           "changes_during": [e["v"] for e in ws.changes(before)] if before != after else []}
    (out / "ws_version.json").write_text(json.dumps(rec, indent=1))
    print(f"rendered v{before}{'' if before == after else f' (v{after} landed during the render: {rec[chr(99) + 'hanges_during']})'} -> {out}")


# mesh_check warnings that break a rule of the library (every level the same object reading the same primvars, levels
# rising in detail, closed meshes wound outward): validate fails on them, so they cannot come back unnoticed
MESH_RULES = ("reads no", "wound both ways", "inside out", "tris not rising")
def mesh_checks(ws: WS) -> list[str]:
    """recording2sim_verify mesh_check.py over the scene's library and its placed objects: every FAIL, and every WARN
    that breaks a library rule (MESH_RULES), is a problem; a door or roll-up with nothing solid is too (its doorway is
    cut open, so a robot would drive through it). Other WARNs are printed."""
    problems = []
    for mode, folder in (("library", ws.live / "library"), ("objects", ws.live / "objects")):
        out = ws.ws / f".mesh_check_{mode}_{os.getpid()}.json"
        t = now()
        subprocess.run([sys.executable, str(VERIFY / "mesh_check.py"), mode, str(folder), "-o", str(out)],
                       capture_output=True, text=True)
        rows = read_json(out, [])
        out.unlink(missing_ok=True)
        key = "asset" if mode == "library" else "object"
        warned = 0
        builds = {k: m["build"] for k, m in ws.objects_index().items()}
        for r in rows:
            name = r.get(key)
            problems += [f"mesh_check {mode} {name}: {x}" for x in r.get("fail", [])]
            for x in r.get("warn", []):
                if any(rule in x for rule in MESH_RULES):
                    problems.append(f"mesh_check {mode} {name}: {x}")
                else:
                    warned += 1
            if mode == "objects" and builds.get(name) in ("door", "garage_door") and any("nothing collides" in x for x in r.get("info", []) + r.get("warn", [])):
                problems.append(f"mesh_check objects {name}: a {builds[name]} with nothing solid (its doorway is open behind it)")
        print(f"mesh_check {mode}: {len(rows)} checked ({now() - t:.0f}s), {warned} other warnings")
    for x in problems[:30]:
        print("  ", x)
    return problems


def point_checks(ws: WS, unmodelled: float = 0.5, offset: float = 0.25) -> None:
    """recording2sim_verify point_diff.py over every placed object: how it sits on its own lidar points. Printed, not
    failed (a side the sensor never saw reads as missing): objects whose points mostly lie off the model (unmodelled
    over 50%) or whose surface is set off its points by over 25 cm."""
    flagged, n = [], 0
    t = now()
    for f in sorted((ws.live / "objects").glob("obj*.usda")):
        r = subprocess.run([sys.executable, str(VERIFY / "point_diff.py"), str(ws.root), str(f)], capture_output=True, text=True)
        line = next((l for l in reversed(r.stdout.splitlines()) if l.startswith("{")), None)
        if not line:
            continue
        d = json.loads(line)
        n += 1
        if d.get("points", 0) >= 50 and (d.get("unmodelled", 0) > unmodelled or abs(d.get("offset_m", 0)) > offset):
            flagged.append((f.stem, d))
    print(f"point_diff: {n} objects ({now() - t:.0f}s), {len(flagged)} sit badly on their points")
    for oid, d in flagged[:40]:
        print(f"   {oid}: offset {d.get('offset_m')} m, unmodelled {d.get('unmodelled')}, unsupported {d.get('unsupported')} ({d['points']} points)")


def cmd_validate(ws: WS, a) -> None:
    from pxr import Sdf, Usd, UsdUtils

    scene = ws.live / "scene.usda"
    v = ws.version()
    t = now()
    stage = Usd.Stage.Open(str(scene))
    n = sum(1 for _ in stage.Traverse())
    layers, assets, unresolved = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(scene)))
    problems = [f"unresolved: {u}" for u in unresolved] + live_outside_paths(ws.live)
    # overs with nothing under them in a zone/placement layer = an edit to an object that no longer exists
    names = {name for _, name in ws.defined().values()}
    for p in sorted((ws.layers / "placement").glob("[!.]*.usda")):
        things = Sdf.Layer.OpenAsAnonymous(str(p)).GetPrimAtPath(f"/{ROOT}/things")
        for c in (things.nameChildren if things else []):
            if c.name not in names:
                problems.append(f"placement/{p.name} edits {c.name}, which no zone defines")
    print(f"v{v}: stage opens ({n} prims, {len(layers)} layers, {len(assets)} assets, {now() - t:.0f}s); {len(problems)} problems")
    for x in problems[:30]:
        print("  ", x)
    if not a.no_mesh:
        problems += mesh_checks(ws)
    if subprocess.run([sys.executable, str(VERIFY / "clearance_check.py"), str(ws.root)]).returncode != 0:
        problems.append("an object stands where the camera was: see clearance_check.py")
    if subprocess.run([sys.executable, str(VERIFY / "pole_top_check.py"), str(ws.root)]).returncode != 0:
        problems.append("a pole stands short of its lidar top: see pole_top_check.py")
    if not walkable_report(ws, "validate"):
        problems.append("stairs or doors not walkable (colliders or what is drawn): see SIM_BUILD/verify/walkable.json")
    # road drawn on sidewalk (the same check gates `gen layout`)
    if subprocess.run([sys.executable, SCRIPTS.parent / "verify" / "surface_label_check.py", ws.root,
                       "--out", ws.ws / "renders" / "surface_label_check"]).returncode != 0:
        problems.append("road drawn on sidewalk: see ws/renders/surface_label_check.json")
    # the visible ground: covered where the lidar saw walkable or road ground, no layout ground showing, no fighting
    if STREET_GATE and subprocess.run([sys.executable, SCRIPTS.parent / "verify" / "ground_cover_check.py", ws.root,
                       "--out", ws.ws / "renders" / "ground_cover_check"]).returncode != 0:
        problems.append("ground uncovered, layout ground showing or fighting: see ws/renders/ground_cover_check.json")
    if a.points:
        point_checks(ws)
    if not a.no_mujoco:
        # the physics world exactly as the sim builds it (dimos sim2 view_sensor world_model: only what collides,
        # static bodies fused, visuals as ray stand-ins), not a plain MjSpec compile, which checks visual meshes too
        from dimos.packages.sim2.modules.view_sensor.world_model import world_model

        t = now()
        try:
            model, shapes, temporary = world_model(scene, [], fuse_static=True, cache=False)
            if temporary:
                Path(shapes).unlink(missing_ok=True)
            print(f"sim2 world compiles: {model.nbody} bodies, {model.ngeom} geoms, {model.nmesh} meshes ({now() - t:.0f}s)")
        except Exception as e:  # noqa: BLE001
            problems.append(f"sim2 world: {e}")
            print(f"sim2 world failed: {e}")
    sys.exit(1 if problems else 0)


def cmd_status(ws: WS, a) -> None:
    print(f"{ws.live}: version {ws.version()}")
    for r in ws.leases():
        print(f"  lease {r['name']:<14} {r['agent']:<22} {'EXPIRED' if r['expires'] < now() else 'until ' + iso(r['expires'])} {r.get('note', '')}")
    if a.since is not None:
        for e in ws.changes(a.since):
            print(f"  v{e['v']} {e['t']} {e['agent']} {e['op']} {e['layer']} {json.dumps({k: v for k, v in e.items() if k not in ('v', 't', 'agent', 'op', 'layer', 'pid')})[:160]}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ws", type=Path, help="the workspace folder (sim_live)")
    p.add_argument("--agent", help="who you are (default $SCENE_WS_AGENT)")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("init")
    s.add_argument("--inputs", type=Path, required=True)
    s.add_argument("--clones", nargs="+", required=True)
    s.add_argument("--layout-clone", type=Path, required=True)
    s.add_argument("--layout-scene", type=Path, required=True)
    s.add_argument("--dock-clone", type=Path, required=True)
    s.add_argument("--dock-scene", type=Path, required=True)
    s.add_argument("--sky-scene", type=Path, required=True)
    s.add_argument("--zone-size", type=float, default=50.0)
    s.add_argument("--no-looks", action="store_true")
    s = sub.add_parser("lease")
    s.add_argument("name", help="zone:<Z>, layer:<sky|look|traffic|layout|dock|spawns>, model:<asset>")
    s.add_argument("--ttl", type=float, default=3600)
    s.add_argument("--note", default="")
    s.add_argument("--break-held", default="", metavar="REASON", help="take it even from a live holder (one who is gone), logged as a break with REASON")
    s = sub.add_parser("release")
    s.add_argument("name")
    sub.add_parser("leases")
    sub.add_parser("heartbeat")
    for name in ("place", "rotate"):
        s = sub.add_parser(name)
        s.add_argument("id")
        g = s.add_mutually_exclusive_group(required=True)
        g.add_argument("--by", type=float, nargs="+", help="place: dx dy [dz] m; rotate: degrees about up")
        if name == "place":
            g.add_argument("--xy", type=float, nargs=2)
            s.add_argument("--z", type=float)
        else:
            g.add_argument("--yaw", type=float, help="absolute heading (deg, odom)")
    s = sub.add_parser("apply-fit")
    s.add_argument("layer", type=Path, help="a layer of xformOp:transform:fit overs (unclip_objects.py --out)")
    s = sub.add_parser("set-variant")
    s.add_argument("id")
    s.add_argument("--lod", choices=["low", "medium", "high"])
    s.add_argument("--asset")
    s = sub.add_parser("set-color")
    s.add_argument("id")
    s.add_argument("rgb", type=float, nargs=3)
    s.add_argument("--part", default="body")
    s = sub.add_parser("add")
    s.add_argument("zone")
    s.add_argument("--asset")
    s.add_argument("--usda", type=Path)
    s.add_argument("--at", type=float, nargs="+")
    s.add_argument("--yaw", type=float, default=0.0)
    s.add_argument("--color", type=float, nargs=3)
    s.add_argument("--id")
    s.add_argument("--no-looks", action="store_true")
    s = sub.add_parser("remove")
    s.add_argument("id")
    s = sub.add_parser("put")
    s.add_argument("layer")
    s.add_argument("file", type=Path)
    s.add_argument("--asset", nargs="*")
    s = sub.add_parser("gen")
    s.add_argument("what", choices=["objects", "layout", "dock", "facade_detail", "settle"])
    s.add_argument("--zone", type=lambda v: [z for z in v.split(",") if z], help="Z or Z1,Z2,...")
    s.add_argument("--no-looks", action="store_true")
    s = sub.add_parser("model-sync")
    s.add_argument("asset")
    s.add_argument("--note", default="")
    s = sub.add_parser("decide")
    s.add_argument("id")
    s.add_argument("json")
    s.add_argument("--file", choices=["decisions", "decisions_extra", "placement", "model_choice"], default="decisions")
    s.add_argument("--zone", help="the zone of a new object")
    s.add_argument("--merge", action="store_true", help="add these fields to the object's line instead of replacing it")
    s = sub.add_parser("looks")
    s.add_argument("owner", help="layout, dock or zone_<Z>")
    s.add_argument("--level", default="high", choices=["low", "medium", "high"])
    s = sub.add_parser("status")
    s.add_argument("--since", type=int)
    s = sub.add_parser("log")
    s.add_argument("-n", type=int, default=20)
    s = sub.add_parser("watch")
    s.add_argument("--since", type=int, default=None)
    s.add_argument("--every", type=float, default=2.0)
    s = sub.add_parser("render")
    s.add_argument("--only", nargs="*")
    s.add_argument("--out")
    s.add_argument("--no-voxels", action="store_true")
    sub.add_parser("compact")
    s = sub.add_parser("validate")
    s.add_argument("--no-mujoco", action="store_true")
    s.add_argument("--no-mesh", action="store_true", help="skip mesh_check (library and objects)")
    s.add_argument("--points", action="store_true", help="also point_diff every placed object against its lidar points (slow)")
    s = sub.add_parser("zone-of")
    s.add_argument("what", nargs="+", help="an object id, or X Y")
    # everything after a bare -- goes to the wrapped script (gen: the generator; render: render_viewframes.py)
    argv = sys.argv[1:]
    rest = argv[argv.index("--") + 1:] if "--" in argv else []
    a = p.parse_args(argv[:argv.index("--")] if "--" in argv else argv)
    a.rest = rest
    ws = WS(a.ws, a.agent)
    if a.cmd == "init":
        return cmd_init(ws, a)
    if not (ws.live / "scene.usda").exists():
        raise SystemExit(f"{ws.live / 'scene.usda'} does not exist: run init")
    if a.cmd == "lease":
        r = ws.lease_take(a.name, a.ttl, a.note, a.break_held)
        print(f"{a.name}: held by {r['agent']} until {iso(r['expires'])}")
    elif a.cmd == "release":
        ws.lease_release(a.name)
        print(f"released {a.name}")
    elif a.cmd == "leases":
        a.since = None
        cmd_status(ws, a)
    elif a.cmd == "heartbeat":
        for r in ws.leases():
            if r["agent"] == ws.agent:
                ws.lease_take(r["name"], r["expires"] - r["heartbeat"], r.get("note", ""))
                print(f"renewed {r['name']}")
    elif a.cmd == "place":
        cmd_place(ws, a)
    elif a.cmd == "rotate":
        cmd_place(ws, a, rotate=True)
    elif a.cmd == "apply-fit":
        cmd_apply_fit(ws, a)
    elif a.cmd == "set-variant":
        cmd_set_variant(ws, a)
    elif a.cmd == "set-color":
        cmd_set_color(ws, a)
    elif a.cmd == "add":
        if not (a.asset or a.usda) or (a.asset and not a.at):
            raise SystemExit("add ZONE --asset NAME --at X Y [Z]  |  add ZONE --usda FILE")
        cmd_add(ws, a)
    elif a.cmd == "remove":
        cmd_remove(ws, a)
    elif a.cmd == "put":
        cmd_put(ws, a)
    elif a.cmd == "gen":
        cmd_gen(ws, a)
    elif a.cmd == "model-sync":
        cmd_model_sync(ws, a)
    elif a.cmd == "decide":
        cmd_decide(ws, a)
    elif a.cmd == "looks":
        if a.owner.startswith("zone_"):
            ws.require(f"zone:{a.owner[5:]}")
        elif a.owner in OWNER_LAYERS:
            ws.require(f"layer:{a.owner}")
        rel = f"zones/{a.owner[5:]}.usda" if a.owner.startswith("zone_") else f"{a.owner}.usda"
        with ws.lock(f"layer_{rel}"):
            print(make_looks(ws, a.owner, a.level))
    elif a.cmd == "status":
        cmd_status(ws, a)
    elif a.cmd == "log":
        for e in ws.changes(0)[-a.n:]:
            print(json.dumps(e)[:240])
    elif a.cmd == "watch":
        since = ws.version() if a.since is None else a.since
        while True:
            for e in ws.changes(since):
                print(f"v{e['v']} {e['t']} {e['agent']} {e['op']} {e['layer']}", flush=True)
                since = e["v"]
            time.sleep(a.every)
    elif a.cmd == "render":
        cmd_render(ws, a)
    elif a.cmd == "compact":
        cmd_compact(ws, a)
    elif a.cmd == "validate":
        cmd_validate(ws, a)
    elif a.cmd == "zone-of":
        print(ws.zone_of(a.what[0]) if len(a.what) == 1 else ws.zone_at([float(a.what[0]), float(a.what[1])]))


if __name__ == "__main__":
    main()
