"""A scene workspace's live scene as a self-contained checkpoint folder: live/scene.usda plus every layer and asset it
names (resolved through symlinks, at their paths relative to live/), and MANIFEST.json (the version, each file's sha256,
the whole set's sha256, and anything that did not resolve). What sim2 pins as a scene source or looks.

usage: export_checkpoint.py WS OUT_DIR
exit 1 when something the scene names does not resolve.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ws", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    from pxr import Sdf, UsdUtils

    live = (a.ws / "live").absolute()
    scene = live / "scene.usda"
    layers, assets, unresolved = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(scene)))
    names = {Path(layer.realPath) for layer in layers if layer.realPath} | {Path(p) for p in assets}
    files = {}
    a.out.mkdir(parents=True, exist_ok=False)
    for src in sorted(names):
        try:
            rel = src.relative_to(live)
        except ValueError:
            rel = Path(str(src.resolve()).replace(str(live.resolve()) + "/", ""))
            if rel.is_absolute():
                unresolved.append(str(src))
                continue
        dst = a.out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src.resolve(), dst)
        files[str(rel)] = sha256(dst)
    version = int((live / "ws" / "version").read_text().strip() or 0)
    whole = hashlib.sha256("".join(f"{k} {v}\n" for k, v in sorted(files.items())).encode()).hexdigest()
    manifest = {"version": version, "source": str(live), "sha256": whole, "unresolved": sorted(set(unresolved)), "files": files}
    (a.out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    size = sum((a.out / k).stat().st_size for k in files)
    print(f"{len(files)} files, {size / 1e6:.0f} MB, sha256 {whole[:12]} into {a.out}; {len(manifest['unresolved'])} unresolved")
    sys.exit(1 if manifest["unresolved"] else 0)


if __name__ == "__main__":
    main()
