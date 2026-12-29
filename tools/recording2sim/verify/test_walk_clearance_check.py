from pathlib import Path

import pytest
from pxr import Usd, UsdGeom

from walk_clearance_check import robot_shape


def test_hidden_guide_colliders_define_robot_bounds(tmp_path: Path) -> None:
    path = tmp_path / "robot.usda"
    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, "/Robot")
    stage.SetDefaultPrim(root.GetPrim())
    cube = UsdGeom.Cube.Define(stage, "/Robot/collider")
    cube.CreateSizeAttr(2)
    cube.CreatePurposeAttr("guide")
    cube.CreateVisibilityAttr("invisible")
    UsdGeom.Xform.Define(stage, "/Robot/front_camera")
    stage.GetRootLayer().Save()
    shape = robot_shape(path)
    assert shape == {"x": (-1, 1), "y": (-1, 1), "z": (-1, 1)}


def test_empty_robot_bounds_fail_instead_of_silently_allowing_collisions(tmp_path: Path) -> None:
    path = tmp_path / "robot.usda"
    stage = Usd.Stage.CreateNew(str(path))
    root = UsdGeom.Xform.Define(stage, "/Robot")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.Xform.Define(stage, "/Robot/front_camera")
    stage.GetRootLayer().Save()
    with pytest.raises(ValueError, match="no geometry"):
        robot_shape(path)
