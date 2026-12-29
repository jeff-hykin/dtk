"""One-time migration of a live scene (scene_ws.py) to semantic object prim names: every object prim under
<root>/things renamed from its id to <kind>_<id> (object_names.py: hydrant_obj0078, street_lamp_obj0021), and every
reference to it rewritten, in one scene_ws commit: the zone layers that define the objects (which also record each
id as customData), the placement, settle and dock overs, the zone looks, the night look's lamps and lamp heads
(lamps/<id>, night/<id>_head), and the traffic layer's parking occupants. The generators name new prims the same way,
so this is needed once per scene made before them.

A World Builder project that imports the scene (--world-builder PROJECT/scene.usda) is moved onto the new names in
the same run: its items' prims, names and keys (an item still named or keyed by its old prim name takes the new
name), and its overs, so every saved move stays on its item and no item is added or dropped on the next load.

    rename_objects.py SIM_LIVE --agent ME [--world-builder ~/.dimos/data/apps/dim-world-builder/projects/live/scene.usda] [--dry-run]

It takes the leases of every layer it rewrites (zone:<Z>, layer:settle/dock/look/traffic) and refuses while another
agent holds one; it holds each rewritten layer's lock from its fresh read to the commit.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from object_names import prim_name  # noqa: E402
from scene_ws import ROOT, WS, now, read_json, tmp_beside  # noqa: E402

from pxr import Sdf  # noqa: E402


def path_map(ws: WS) -> tuple[dict, dict]:
    """(old prim path -> new prim path for every renamed prim, object id -> (zone, old name, new name))."""
    index = ws.objects_index()
    objects = {oid: (zone, old, prim_name(index[oid], ws.live / "library") if oid in index else old)
               for oid, (zone, old) in ws.defined().items()}
    paths = {}
    for oid, (_, old, new) in objects.items():
        if old == new:
            continue
        paths[f"/{ROOT}/things/{old}"] = f"/{ROOT}/things/{new}"
        # the night look's lamp at a street lamp and its glowing head (recording2sim_sky night_look.py)
        paths[f"/{ROOT}/lamps/{old}"] = f"/{ROOT}/lamps/{new}"
        paths[f"/{ROOT}/night/{old}_head"] = f"/{ROOT}/night/{new}_head"
    return paths, objects


def remap(path: Sdf.Path, paths: dict) -> Sdf.Path:
    """path with its renamed prefix replaced (a renamed prim, or anything under it)."""
    for prefix in path.GetPrefixes()[::-1]:
        new = paths.get(prefix.pathString)
        if new:
            return path.ReplacePrefix(prefix, Sdf.Path(new))
    return path


def remap_text(text: str, paths: dict) -> str:
    """A string naming a prim path (the traffic layer's occupants), remapped."""
    if not text.startswith("/"):
        return text
    try:
        return remap(Sdf.Path(text), paths).pathString
    except Exception:
        return text


def rename_in_layer(layer, paths: dict, ids: dict | None = None) -> int:
    """Rename the specs of renamed prims and rewrite every target, connection and path string to them; ids (prim
    name -> object id) sets the customData id on each things/ definition (a zone layer). Returns the edits made."""
    edits = 0
    for old, new in sorted(paths.items()):
        spec = layer.GetPrimAtPath(old)
        if spec:
            spec.name = Sdf.Path(new).name
            edits += 1
    if ids is not None:
        things = layer.GetPrimAtPath(f"/{ROOT}/things")
        for c in (things.nameChildren if things else []):
            if c.specifier == Sdf.SpecifierDef and c.customData.get("id") != ids.get(c.name, c.name):
                c.customData = {**dict(c.customData), "id": ids.get(c.name, c.name)}
                edits += 1
    found = []

    def visit(p):
        s = layer.GetObjectAtPath(p)
        if isinstance(s, (Sdf.RelationshipSpec, Sdf.AttributeSpec)):
            found.append(s)

    layer.Traverse(Sdf.Path.absoluteRootPath, visit)
    for s in found:
        lists = [s.targetPathList] if isinstance(s, Sdf.RelationshipSpec) else [s.connectionPathList]
        for lst in lists:
            for field in ("explicitItems", "prependedItems", "appendedItems", "addedItems", "deletedItems", "orderedItems"):
                items = list(getattr(lst, field))
                fixed = [remap(t, paths) for t in items]
                if fixed != items:
                    setattr(lst, field, fixed)
                    edits += 1
        if isinstance(s, Sdf.AttributeSpec) and isinstance(s.default, str):
            fixed = remap_text(s.default, paths)
            if fixed != s.default:
                s.default = fixed
                edits += 1
    return edits


def read_copy(path: Path):
    """An anonymous copy of a layer file (the file itself untouched until the commit)."""
    layer = Sdf.Layer.CreateAnonymous(path.suffix)
    layer.TransferContent(Sdf.Layer.OpenAsAnonymous(str(path)))
    return layer


def candidates(ws: WS) -> list[Path]:
    """The layer files the live root composes from live/layers (its sublayers and the files they reference there)."""
    root = Sdf.Layer.OpenAsAnonymous(str(ws.live / "scene.usda"))
    out = []
    for rel in root.subLayerPaths:
        p = (ws.live / rel).resolve()
        if p.exists() and p not in out:
            out.append(p)
        for dep in Sdf.Layer.OpenAsAnonymous(str(p)).GetCompositionAssetDependencies() if p.exists() else []:
            q = (p.parent / dep).resolve()
            if q.parent == ws.layers.resolve() and q.exists() and q not in out:
                out.append(q)
    return out


def owner_of(ws: WS, path: Path) -> str | None:
    """The lease a layer file needs: zone:<Z>, layer:<name>, or None (placement and looks: their layer locks only)."""
    rel = path.relative_to(ws.layers.resolve())
    if rel.parts[0] == "zones":
        return f"zone:{rel.stem}"
    if len(rel.parts) == 1:
        name = rel.stem.split("_")[0] if rel.stem.startswith("traffic_") else rel.stem
        return f"layer:{name}"
    return None


def wb_migrate(file: Path, objects: dict, dry: bool) -> dict:
    """A World Builder project's items moved onto the renamed prims (their saved moves kept): prims, names, keys,
    import records and the overs that carry the moves."""
    rel = {}
    for _, old, new in objects.values():
        if old != new:
            rel[f"things/{old}"] = f"things/{new}"
            rel[f"night/{old}_head"] = f"night/{new}_head"
    leaf = {k.rsplit("/", 1)[1]: v.rsplit("/", 1)[1] for k, v in rel.items()}
    layer = read_copy(file)
    stats = {"items": 0, "renamed_items": 0, "overs": 0}

    def item(data: dict) -> dict:
        p = (data.get("params") or {}).get("prim")
        if p not in rel:
            return data
        old, new = p.rsplit("/", 1)[1], rel[p].rsplit("/", 1)[1]
        out = {**data, "params": {**data["params"], "prim": rel[p]}}
        if out.get("name") == old:
            out["name"] = new
        # a key World Builder made from the old name (old, old_1, old_2...) becomes the new name; one typed by hand stays
        if out.get("key") and re.fullmatch(rf"{re.escape(old)}(_\d+)?", out["key"]):
            out["key"] = new
        stats["renamed_items"] += 1
        return out

    def record(data: dict) -> dict:
        return {**data, **{k: [rel.get(p, p) for p in data[k]] for k in ("prims", "hidden") if isinstance(data.get(k), list)}}

    holders = []

    def visit(p):
        s = layer.GetObjectAtPath(p)
        if not isinstance(s, Sdf.PrimSpec):
            return
        wb = s.customData.get("dim_world_builder")
        if not wb:
            return
        new = dict(wb)
        if "usd_item" in wb:
            stats["items"] += 1
            new["usd_item"] = json.dumps(item(json.loads(wb["usd_item"])), separators=(",", ":"))
        if "import" in wb:
            new["import"] = json.dumps(record(json.loads(wb["import"])), separators=(",", ":"))
            holders.append(s.path)
        if new != dict(wb):
            s.customData = {**dict(s.customData), "dim_world_builder": new}

    layer.Traverse(Sdf.Path.absoluteRootPath, visit)
    # the overs under each import holder (things/<old>, night/<old>_head) take the new names
    for h in holders:
        for scope in ("things", "night"):
            sc = layer.GetPrimAtPath(h.AppendChild(scope))
            for c in list(sc.nameChildren) if sc else []:
                if c.name in leaf:
                    c.name = leaf[c.name]
                    stats["overs"] += 1
    data = json.loads(layer.customLayerData["dim_world_builder"])
    data["project"]["usdImports"] = [record(r) for r in data["project"].get("usdImports") or []]
    layer.customLayerData = {**dict(layer.customLayerData), "dim_world_builder": json.dumps(data, separators=(",", ":"))}
    if not dry:
        tmp = tmp_beside(file)
        tmp.write_text(layer.ExportToString())
        tmp.replace(file)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sim_live", type=Path)
    ap.add_argument("--agent")
    ap.add_argument("--world-builder", type=Path, help="a World Builder project's scene.usda that imports this scene")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    ws = WS(a.sim_live, a.agent)
    paths, objects = path_map(ws)
    renamed = {oid: (old, new) for oid, (_, old, new) in objects.items() if old != new}
    print(f"{len(renamed)} of {len(objects)} objects to rename, e.g. {dict(list(renamed.items())[:3])}")
    ids = {new: oid for oid, (_, _, new) in objects.items()}
    # which layers change: read-only first (the large ones are read once, unlocked)
    touched = []
    for p in candidates(ws):
        rel = p.relative_to(ws.layers.resolve())
        zone = rel.parts[0] == "zones"
        if rename_in_layer(read_copy(p), paths, ids if zone else None):
            touched.append(p)
    print("layers to rewrite:", [str(p.relative_to(ws.layers.resolve())) for p in touched])
    if a.dry_run:
        if a.world_builder:
            print("world builder:", wb_migrate(a.world_builder, objects, dry=True))
        return
    leases = sorted({o for o in (owner_of(ws, p) for p in touched) if o})
    for name in leases:
        cur = read_json(ws.lease_path(name))
        if cur and cur["agent"] != ws.agent and cur["expires"] > now():
            raise SystemExit(f"not renamed: {name} is held by {cur['agent']} (nothing written)")
    taken = []
    try:
        for name in leases:
            cur = read_json(ws.lease_path(name))
            if not (cur and cur["agent"] == ws.agent and cur["expires"] > now()):
                ws.lease_take(name, 1800, "rename_objects.py: object prims to <kind>_<id>")
                taken.append(name)
        with ExitStack() as locks:
            renames, done = [], []
            for p in touched:
                rel = str(p.relative_to(ws.layers.resolve()))
                locks.enter_context(ws.lock(f"layer_{rel}"))
                layer = read_copy(p)
                rename_in_layer(layer, paths, ids if rel.startswith("zones/") else None)
                if p.name.startswith("traffic_"):
                    # the traffic layer is content-addressed (traffic_<sha12>.usda, its sha in traffic.usda's assetInfo)
                    text = layer.ExportToString()
                    sha = hashlib.sha256(text.encode()).hexdigest()
                    dst = p.with_name(f"traffic_{sha[:12]}.usda")
                    tmp = tmp_beside(dst)
                    tmp.write_text(text)
                    renames.append((tmp, dst))
                    owner = ws.layers / "traffic.usda"
                    locks.enter_context(ws.lock("layer_traffic.usda"))
                    t = owner.read_text().replace(f"@{p.name}@", f"@{dst.name}@")
                    t = re.sub(r'string version = "sha256:[0-9a-f]+"', f'string version = "sha256:{sha}"', t)
                    otmp = tmp_beside(owner)
                    otmp.write_text(t)
                    renames.append((otmp, owner))
                else:
                    tmp = tmp_beside(p)
                    if p.suffix == ".usdc":
                        layer.Export(str(tmp))
                    else:
                        tmp.write_text(layer.ExportToString())
                    renames.append((tmp, p))
                done.append(rel)
            v = ws.commit("rename-objects", "scene", {"renamed": len(renamed), "layers": done}, renames)
        print(f"v{v} renamed {len(renamed)} object prims in {len(done)} layers")
    finally:
        for name in taken:
            ws.lease_release(name)
    if a.world_builder:
        print("world builder:", wb_migrate(a.world_builder, objects, dry=False))


if __name__ == "__main__":
    main()
