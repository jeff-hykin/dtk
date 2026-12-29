#!/usr/bin/env python3
"""Turn URDFs (or xacros) and their meshes into dimos skeleton USDs, every mesh once in a shared meshes.usdc."""

from __future__ import annotations

import argparse
import ast
import importlib
import re
from pathlib import Path
import sys
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from dimos.robot.assets.model import JointDescription, RobotModel, UsdModel
from dimos.utils.usd_utils.pxr import load_pxr
from dimos.utils.usd_utils.skeleton import usd_with_hashes

EXAMPLES = """examples:
  dtk urdf_to_usd out/ --robot robot.urdf robot
  dtk urdf_to_usd dimos/robot/xarm/assets --root xarm \\
      --robot 'dimos.robot.manipulators.xarm.config:xarm_model("xarm6", "xarm")' xarm6 \\
      --robot 'dimos.robot.manipulators.xarm.config:xarm_model("xarm7", "xarm")' xarm7

Each robot gets <out>/<NAME>.usda: one prim per link, UsdPhysics joints with their limits and speed limits
(physxJoint:maxJointVelocity), PhysX mimic joints for joints that follow another. All robots of one call share
<out>/meshes.usdc, each mesh file stored once and referenced by prim, sha256-pinned in the skeletons."""

_AXES = {(1, 0, 0): "X", (0, 1, 0): "Y", (0, 0, 1): "Z"}


def _quat(rotation: Rotation) -> str:
    x, y, z, w = rotation.as_quat()
    return f"({w:.9g}, {x:.9g}, {y:.9g}, {z:.9g})"


def _vec(xyz: np.ndarray) -> str:
    return "(" + ", ".join(f"{v:.9g}" for v in xyz) + ")"


def _axis(joint: JointDescription) -> tuple[str, Rotation]:
    """The joint's UsdPhysics axis token, and the turn its frame needs so that axis points the URDF's way (a -X axis is X in a frame turned half about Z)."""
    axis = np.asarray(joint.axis, dtype=float)
    axis /= np.linalg.norm(axis)
    for direction, token in _AXES.items():
        if np.allclose(axis, direction):
            return token, Rotation.identity()
        if np.allclose(axis, -np.asarray(direction)):
            flip = "Z" if token != "Z" else "X"
            return token, Rotation.from_euler(flip.lower(), np.pi)
    raise ValueError(f"{joint.name} turns about {joint.axis}, which is not along X, Y or Z")


def _visuals(xml: str) -> dict[str, list[tuple[Path, np.ndarray, np.ndarray]]]:
    """Each link's visual meshes: (file, xyz, rpy)."""
    visuals: dict[str, list[tuple[Path, np.ndarray, np.ndarray]]] = {}
    for link in ET.fromstring(xml).iter("link"):
        for visual in link.iter("visual"):
            mesh = visual.find("geometry/mesh")
            if mesh is None:
                continue
            origin = visual.find("origin")
            xyz = np.array(
                (origin.get("xyz", "0 0 0") if origin is not None else "0 0 0").split(), float
            )
            rpy = np.array(
                (origin.get("rpy", "0 0 0") if origin is not None else "0 0 0").split(), float
            )
            visuals.setdefault(link.get("name", ""), []).append(
                (Path(mesh.get("filename", "")), xyz, rpy)
            )
    return visuals


def _mesh_prim(stl: Path) -> str:
    """The library prim of a mesh file: its path under the nearest meshes/ folder (else its folder and name), as one prim name."""
    parts = stl.with_suffix("").parts
    tail = parts[len(parts) - parts[::-1].index("meshes") :] if "meshes" in parts else parts[-2:]
    return re.sub(r"[^A-Za-z0-9_]", "_", "_".join(tail))


def _add_mesh(library: Any, stl: Path, prim_name: str) -> None:
    """Put the triangle mesh in `stl` at /<prim_name> of the library stage."""
    pxr = load_pxr()
    mesh = trimesh.load(stl, force="mesh")
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError(f"{stl} is not a single triangle mesh")
    prim = pxr.UsdGeom.Mesh.Define(library, f"/{prim_name}")
    prim.CreatePointsAttr([pxr.Gf.Vec3f(*map(float, p)) for p in mesh.vertices])
    prim.CreateFaceVertexCountsAttr([3] * len(mesh.faces))
    prim.CreateFaceVertexIndicesAttr([int(i) for i in mesh.faces.reshape(-1)])
    prim.CreateSubdivisionSchemeAttr("none")

def _model(source: str, packages: list[str], xacro_args: list[str]) -> RobotModel:
    """The RobotModel SOURCE names: a URDF/xacro file, or `module:callable(literal args)`."""
    if ":" in source and "(" in source and not Path(source).exists():
        module, _, call = source.partition(":")
        name, _, args = call.partition("(")
        parsed = ast.literal_eval(f"({args.rstrip(')')},)") if args.rstrip(")").strip() else ()
        return getattr(importlib.import_module(module), name)(*parsed)
    return RobotModel.from_file(
        source,
        package_paths=dict(p.split("=", 1) for p in packages),
        xacro_args=dict(a.split("=", 1) for a in xacro_args),
    )


def urdf_to_usd(model: RobotModel, out_dir: Path, name: str, root: str, library: Any, meshes: dict[Path, str]) -> Path:
    """Write <out_dir>/<name>.usda (its prims under /<root>), adding its meshes to `library` (meshes: file -> prim, shared across robots); returns the .usda."""
    loaded = model.load()
    # A frame the URDF hangs the robot from (a fixed world joint) is not a link of its own.
    hangers = [j for j in loaded.joints if j.parent_link == loaded.root_link and j.type == "fixed"]
    hanger = hangers[0] if len(hangers) == 1 else None
    first = hanger.child_link if hanger is not None else loaded.root_link
    joints = [j for j in loaded.joints if j.parent_link != loaded.root_link] if hanger is not None else list(loaded.joints)
    links = [first] + [j.child_link for j in joints]

    # Each link's pose at every joint's zero, as the flat prims need it.
    pose = {first: np.eye(4)}
    for joint in joints:
        pose[joint.child_link] = pose[joint.parent_link] @ joint.origin()

    visuals = _visuals(loaded.xml)
    lines = [
        "#usda 1.0",
        f'(\n    defaultPrim = "{root}"\n    metersPerUnit = 1\n    upAxis = "Z"\n)',
        f'def Xform "{root}"',
        "{",
    ]
    for link in links:
        rotation = Rotation.from_matrix(pose[link][:3, :3])
        lines += [
            f'    def Xform "{link}" (prepend apiSchemas = ["PhysicsRigidBodyAPI"])',
            "    {",
            f"        double3 xformOp:translate = {_vec(pose[link][:3, 3])}",
            f"        quatd xformOp:orient = {_quat(rotation)}",
            '        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]',
        ]
        for index, (stl, xyz, rpy) in enumerate(visuals.get(link, [])):
            if stl.resolve() not in meshes:
                # two robots' files can share a name (each arm's base_link.stl): a later one gets a numbered prim, never overwrites
                prim, taken = _mesh_prim(stl), set(meshes.values())
                meshes[stl.resolve()] = next(n for n in (prim, *(f"{prim}_{k}" for k in range(2, 1000))) if n not in taken)
                _add_mesh(library, stl, meshes[stl.resolve()])
            # typeless, so the prim stays the Mesh it references (a "def Xform" would make it an Xform no renderer draws)
            lines += [
                f'        def "visual{index or ""}" (prepend references = @./meshes.usdc@</{meshes[stl.resolve()]}>)',
                "        {",
                f"            double3 xformOp:translate = {_vec(xyz)}",
                f"            quatd xformOp:orient = {_quat(Rotation.from_euler('xyz', rpy))}",
                '            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]',
                "        }",
            ]
        lines.append("    }")
    if hanger is not None:
        lines += [
            f'    def PhysicsFixedJoint "{hanger.name}"',
            "    {",
            f"        rel physics:body1 = </{root}/{links[0]}>",
            "    }",
        ]
    for joint in joints:
        origin = Rotation.from_euler("xyz", joint.origin_rpy)
        body = f"""        rel physics:body0 = </{root}/{joint.parent_link}>
        rel physics:body1 = </{root}/{joint.child_link}>
        point3f physics:localPos0 = {_vec(np.asarray(joint.origin_xyz))}"""
        if joint.type == "fixed":
            lines += [
                f'    def PhysicsFixedJoint "{joint.name}"',
                "    {",
                body,
                f"        quatf physics:localRot0 = {_quat(origin)}",
                "    }",
            ]
            continue
        token, turn = _axis(joint)
        # A continuous joint (a wheel) turns freely: a revolute joint with no limits.
        free = joint.type == "continuous"
        if not free and (joint.lower is None or joint.upper is None):
            raise ValueError(
                f"{joint.name} has no limits; read the URDF with its limits on (xacro limited:=true)"
            )
        # A joint that follows another (a gripper's fingers) as PhysX's mimic joint: it sits where position + gearing * leader + offset = 0.
        mimic = (
            [
                f"        rel physxMimicJoint:rot{token}:referenceJoint = </{root}/{joint.mimic[0]}>",
                f"        float physxMimicJoint:rot{token}:gearing = {-joint.mimic[1]:.9g}",
                f"        float physxMimicJoint:rot{token}:offset = {-joint.mimic[2] + 0.0:.9g}",
            ]
            if joint.mimic
            else []
        )
        schemas = (
            f' (\n        prepend apiSchemas = ["PhysxMimicJointAPI:rot{token}"]\n    )'
            if joint.mimic
            else ""
        )
        lines += [
            f'    def PhysicsRevoluteJoint "{joint.name}"{schemas}',
            "    {",
            f'        uniform token physics:axis = "{token}"',
            body,
            f"        quatf physics:localRot0 = {_quat(origin * turn)}",
            f"        quatf physics:localRot1 = {_quat(turn)}",
            *(
                []
                if free
                else [
                    f"        float physics:lowerLimit = {np.degrees(joint.lower):.9g}",
                    f"        float physics:upperLimit = {np.degrees(joint.upper):.9g}",
                ]
            ),
            *(
                [f"        float physxJoint:maxJointVelocity = {np.degrees(joint.velocity):.9g}"]
                if joint.velocity
                else []
            ),
            *mimic,
            "    }",
        ]
    lines.append("}")
    path = out_dir / f"{name}.usda"
    path.write_text("\n".join(lines) + "\n")
    return path



def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, epilog=EXAMPLES, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--robot", nargs=2, action="append", required=True, metavar=("SOURCE", "NAME"), help="a .urdf / .xacro file or module:callable(args) giving a dimos RobotModel, and the .usda's name")
    parser.add_argument("--root", help="the prim every frame sits under (default: each robot's NAME)")
    parser.add_argument("--package", action="append", default=[], help="pkg=path, for package:// mesh paths")
    parser.add_argument("--xacro-arg", action="append", default=[], help="key=value, for a .xacro source")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pxr = load_pxr()
    library_path = args.out_dir / "meshes.usdc"
    library_path.unlink(missing_ok=True)
    library = pxr.Usd.Stage.CreateNew(str(library_path))
    pxr.UsdGeom.SetStageMetersPerUnit(library, 1.0)
    meshes: dict[Path, str] = {}
    written = [
        urdf_to_usd(_model(source, args.package, args.xacro_arg), args.out_dir, name, args.root or name, library, meshes)
        for source, name in args.robot
    ]
    library.GetRootLayer().Save()
    # Pinned once the library holds every robot's meshes, so each skeleton's sha256 is the final file's.
    for path in written:
        path.write_text(usd_with_hashes(UsdModel.from_file(path), {}).rstrip("\n") + "\n")
        print(path)
    print(library_path)


if __name__ == "__main__":
    sys.exit(main())
