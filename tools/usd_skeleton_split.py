#!/usr/bin/env python3
"""Split a USD scene into a dimos skeleton USD (structure, physics, transforms) plus one shared meshes.usdc holding its heavy arrays."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys
from typing import Any

from dimos.robot.assets.model import UsdModel
from dimos.utils.usd_utils.pxr import load_pxr
from dimos.utils.usd_utils.skeleton import usd_skeleton_problems, usd_with_hashes

EXAMPLES = """examples:
  dtk usd_skeleton_split ~/.cache/dimos/data/<hash>/sim2_g1_usd/world.usda out/sim2_g1_usd

Copies the scene's folder to OUT_DIR (so textures and referenced files keep their relative paths), then writes
OUT_DIR/<scene>.usda with every heavy array (geometry arrays, uv and normal primvars, skinning weights) moved into
OUT_DIR/meshes.usdc, one prim per source prim, referenced by prim and sha256-pinned. Fails if the result does not
pass dimos's skeleton check. Publish OUT_DIR with bin/data-push."""


def _heavy_attributes(pxr: Any, spec: Any, type_name: str) -> list[str]:
    """What dimos's skeleton check refuses on a spec (same rules as skeleton._inlined): geometry arrays, uv and normal primvars, skinning weights."""
    light = set(pxr.UsdGeom.Gprim.GetSchemaAttributeNames(True))
    point_based = pxr.Tf.Type.Find(pxr.UsdGeom.PointBased)
    heavy_types = {
        pxr.Usd.SchemaRegistry.GetSchemaTypeName(schema)
        for schema in (pxr.UsdGeom.Subset, pxr.UsdGeom.PointInstancer, pxr.UsdSkel.BlendShape)
    }
    heavy_names = {pxr.UsdSkel.Tokens.primvarsSkelJointWeights, pxr.UsdSkel.Tokens.primvarsSkelJointIndices}
    heavy_roles = {pxr.Sdf.ValueRoleNames.TextureCoordinate, pxr.Sdf.ValueRoleNames.Normal}
    geometry: set[str] = set()
    if type_name in heavy_types or (
        bool(type_name) and pxr.Usd.SchemaRegistry.GetTypeFromSchemaTypeName(type_name).IsA(point_based)
    ):
        definition = pxr.Usd.SchemaRegistry().FindConcretePrimDefinition(type_name)
        names = definition.GetPropertyNames() if definition else []
        geometry = {
            name
            for name in names
            if (defined := definition.GetAttributeDefinition(name)) and defined.GetTypeName().isArray
        } - light
    return sorted(
        attribute.name
        for attribute in spec.attributes
        if attribute.name in geometry
        or attribute.name in heavy_names
        or (attribute.typeName.isArray and attribute.typeName.role in heavy_roles)
    )


def split(scene: Path, out_dir: Path) -> tuple[Path, Path]:
    pxr = load_pxr()
    if out_dir.exists():
        sys.exit(f"{out_dir} already exists")
    shutil.copytree(scene.parent, out_dir, copy_function=shutil.copyfile)
    # The data store is read-only and copytree keeps folder modes.
    for path in [out_dir, *out_dir.rglob("*")]:
        path.chmod(path.stat().st_mode | 0o200)
    skeleton_path = out_dir / scene.name
    library_path = out_dir / "meshes.usdc"
    layer = pxr.Sdf.Layer.FindOrOpen(str(skeleton_path))
    stage = pxr.Usd.Stage.Open(layer)
    library = pxr.Usd.Stage.CreateNew(str(library_path))
    pxr.UsdGeom.SetStageMetersPerUnit(library, pxr.UsdGeom.GetStageMetersPerUnit(stage))
    moved = 0
    for prim in list(stage.Traverse()):
        spec = layer.GetPrimAtPath(prim.GetPath())
        if not spec:
            continue
        heavy = set(_heavy_attributes(pxr, spec, spec.typeName or prim.GetTypeName()))
        arrays = [field for field in spec.attributes.values() if field.name in heavy]
        if not arrays:
            continue
        # One library prim per source prim, named by its path so names never collide.
        target = library.DefinePrim("/" + str(prim.GetPath()).strip("/").replace("/", "__"), prim.GetTypeName())
        for field in arrays:
            pxr.Sdf.CopySpec(layer, field.path, library.GetRootLayer(), target.GetPath().AppendProperty(field.name))
            spec.RemoveProperty(field)
        prim.GetReferences().AddReference(f"./{library_path.name}", target.GetPath())
        moved += 1
    library.GetRootLayer().Save()
    layer.Save()
    # Pinned after the library is final, so the skeleton names the file's real sha256.
    skeleton_path.write_text(usd_with_hashes(UsdModel.from_file(skeleton_path), {}).rstrip("\n") + "\n")
    problems = usd_skeleton_problems(UsdModel.from_file(skeleton_path))
    if problems:
        sys.exit("the split scene still fails the skeleton check:\n" + "\n".join(problems))
    print(f"moved heavy arrays of {moved} prims", file=sys.stderr)
    return skeleton_path, library_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, epilog=EXAMPLES, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("scene", type=Path, help="the scene's .usda")
    parser.add_argument("out_dir", type=Path, help="a new folder for the split copy")
    args = parser.parse_args()
    for path in split(args.scene.resolve(), args.out_dir):
        print(path)


if __name__ == "__main__":
    main()
