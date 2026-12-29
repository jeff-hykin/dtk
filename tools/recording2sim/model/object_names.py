"""An object's prim name in the scene: what it is, then its id (street_lamp_obj0021, hydrant_obj0078, door_obj9603), so
the scene's prims, World Builder's items and an export's entities read as what they are.

The id stays the key of every file (objects/<id>.usda, decisions, relations, the index); only the prim under
<root>/things is named so. The zone layer that defines it records the id as customData `id`, and every reader finds an
object's prim by that (`find`, `oid_of`), never by parsing the name."""

from __future__ import annotations

import json
from pathlib import Path
import re


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")


def kind_of(entry: dict, library: Path) -> str:
    """What the object is: its build; a pole (street lamps, traffic lights, signal heads and bare poles are all built
    as poles) or a library-only object goes by its library model's kind."""
    build = slug(entry.get("build") or "")
    if build not in ("", "pole", "added", "library"):
        return build
    asset = next((m.get("asset") for m in entry.get("library") or [] if m.get("asset")), None) or (entry.get("decision") or {}).get("asset")
    if asset:
        meta = Path(library) / asset / "meta.json"
        kind = (json.loads(meta.read_text()).get("kind") if meta.exists() else None) or asset
        return slug(kind)
    return build or "object"


def prim_name(entry: dict, library: Path) -> str:
    """The object's prim name under <root>/things: <kind>_<id>."""
    oid = entry["id"]
    kind = kind_of(entry, library)
    return oid if oid.startswith(f"{kind}_") else f"{kind}_{oid}"


def oid_of(prim) -> str:
    """The object id of a things/ child (a Usd.Prim or an Sdf.PrimSpec): its customData id, else its name."""
    data = prim.GetCustomData() if hasattr(prim, "GetCustomData") else prim.customData
    return str(data.get("id") or (prim.GetName() if hasattr(prim, "GetName") else prim.name))


def find(things, oid: str):
    """The child of a things scope (a Usd.Prim or an Sdf.PrimSpec) that is object `oid`, or None."""
    if not things:
        return None
    children = things.GetChildren() if hasattr(things, "GetChildren") else things.nameChildren
    return next((c for c in children if oid_of(c) == oid), None)
