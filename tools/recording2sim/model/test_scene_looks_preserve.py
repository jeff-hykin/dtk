import sys, tempfile
from pathlib import Path
from pxr import Usd, UsdGeom, UsdShade, Sdf, Gf

sys.path.insert(0, str(Path(__file__).parent))
from scene_looks import apply
from look_check import material_info, check


def test_preserves_authored_automotive_finish(tmp_path):
    t = str(tmp_path)
    p = Path(t) / "scene.usda"
    s = Usd.Stage.CreateNew(str(p))
    root = UsdGeom.Xform.Define(s, "/model")
    s.SetDefaultPrim(root.GetPrim())
    mesh = UsdGeom.Mesh.Define(s, "/model/paint")
    mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
    m = UsdShade.Material.Define(s, "/model/Looks/Paint")
    sh = UsdShade.Shader.Define(s, "/model/Looks/Paint/surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.24)
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.1))
    m.CreateSurfaceOutput().ConnectToSource(sh.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(m)
    assert not material_info(m)["preserve"]
    m.GetPrim().CreateAttribute("dimos:preserveMaterial", Sdf.ValueTypeNames.Bool).Set(True)
    assert material_info(m)["preserve"]
    s.GetRootLayer().Save()
    stats = apply(p, "high", {})
    assert stats["given_material"] == 0
    s = Usd.Stage.Open(str(p))
    bound, _ = UsdShade.MaterialBindingAPI(s.GetPrimAtPath("/model/paint")).ComputeBoundMaterial()
    assert str(bound.GetPath()) == "/model/Looks/Paint"
    assert not check(p, "high")["broken"]
    print("PASS preserved authored automotive material/binding; unmarked default false")
