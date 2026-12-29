"""Shared files a layer names (textures from the material cache, the decal atlas) copied into the scene's library, so
no layer names an absolute path: <library>/materials/<sha256><ext>, content-addressed (one copy per content), named
relative to the folder the layer lands in. library is <scene>/live/library for a scene's layers and the asset cache
for a library model (scene_ws.py's library_install carries its ../materials files into the scene)."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import random
import shutil
import subprocess


def library_copy(src: Path, library: Path) -> Path:
    """src's copy in library/materials/<sha256><ext> (an APFS clone, written once, atomically)."""
    src = Path(src).resolve()
    dst = Path(library) / "materials" / f"{hashlib.sha256(src.read_bytes()).hexdigest()[:20]}{src.suffix.lower()}"
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f".{dst.stem}.{os.getpid()}.{random.getrandbits(32):08x}.tmp{dst.suffix}")
        if subprocess.run(["cp", "-c", str(src), str(tmp)], capture_output=True).returncode:
            shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    return dst


def library_ref(src: Path | str, library: Path, lands_in: Path) -> str:
    """The path a layer landing in lands_in names src by: its library copy, relative."""
    return os.path.relpath(library_copy(Path(src), library), Path(lands_in).resolve())


def relative_assets(layer_file: Path, library: Path, lands_in: Path | None = None) -> int:
    """Every absolute asset path layer_file names replaced by library_ref (lands_in: the folder it will be served from,
    default its own); a relative one is left as written. Returns how many were rewritten."""
    from pxr import Sdf, UsdUtils

    layer = Sdf.Layer.FindOrOpen(str(layer_file))
    lands_in = Path(lands_in or Path(layer_file).parent)
    changed = []

    def fix(path: str) -> str:
        if not path or "://" in path or not os.path.isabs(path) or not os.path.isfile(path):
            return path
        changed.append(path)
        return library_ref(path, library, lands_in)

    UsdUtils.ModifyAssetPaths(layer, fix)
    if changed:
        layer.Save()
    return len(changed)


def relative_maps(maps: dict | None, library: Path, lands_in: Path) -> dict | None:
    """A texture set (materials.py / surface_sets.py: key -> file) with each absolute file named by library_ref."""
    if maps is None:
        return None
    return {k: library_ref(v, library, lands_in) if isinstance(v, str) and os.path.isabs(v) and os.path.isfile(v) else v
            for k, v in maps.items()}
