"""blender -b --factory-startup -P make_litter_can.py -- <out.glb> --level high|low [--metal DIR]
San Francisco's street litter can (the "Renaissance" can): a black slatted body, a band at its top, and a domed hood
over it with a slot front and back to drop litter in, on a short skirt. Measured on aic_loop1's cans (obj0145/0149/
0150): 1.15-1.25 m tall, the hood about 0.75 m across, the body about 0.56 m. Built by hand because no library has
it (no CC0 one; Objaverse's street bins are other shapes). Normalized: meters, +Z up, front +X (the slots face +-X),
origin on the ground at the footprint centre. Two materials at every level, named alike so every level reads the same
primvars: "body" (body_color) and "lid" (lid_color).

high: 4 x 11 bevelled vertical slats on a dark liner, top and bottom bands, the hood a dome with its rim and two cut
slots, the painted metal's color/normal/roughness maps (--metal, materials.py's cache folder). low: an octagonal body
and a 8 x 4 dome, flat colors: a different, plainer model of the same can.
"""
import math
import os
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector

argv = sys.argv[sys.argv.index("--") + 1:]
out = argv[0]
opts = {argv[i].lstrip("-"): argv[i + 1] for i in range(1, len(argv) - 1, 2)}
level = opts.get("level", "high")
metal = os.path.expanduser(opts.get("metal", "~/.cache/recording2sim/materials/painted_metal"))

BODY_W, BODY_H = 0.56, 0.92      # body footprint (m) and its top
HOOD_W, HOOD_H = 0.76, 0.28      # hood across and its rise over the body
SKIRT_H = 0.06

for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)


def material(name, rgb, textured):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in (v / 255 for v in rgb)]
    bsdf.inputs["Base Color"].default_value = (*lin, 1)
    bsdf.inputs["Roughness"].default_value = 0.55
    bsdf.inputs["Metallic"].default_value = 0.0
    if textured and os.path.isdir(metal):
        tex = nt.nodes.new("ShaderNodeTexImage")
        # its own image per material (a copy under the material's name): one image shared by body and lid became one
        # texture shader in the USD, and the lid's color primvar was wired to the body's reader
        tex.image = bpy.data.images.load(os.path.join(metal, "color.png"), check_existing=False)
        tex.image.name = f"{name}_color"
        nt.links.new(tex.outputs[0], bsdf.inputs["Base Color"])
        rough = nt.nodes.new("ShaderNodeTexImage")
        rough.image = bpy.data.images.load(os.path.join(metal, "roughness.png"))
        rough.image.colorspace_settings.name = "Non-Color"
        nt.links.new(rough.outputs[0], bsdf.inputs["Roughness"])
        nimg = nt.nodes.new("ShaderNodeTexImage")
        nimg.image = bpy.data.images.load(os.path.join(metal, "normal.png"))
        nimg.image.colorspace_settings.name = "Non-Color"
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(nimg.outputs[0], nmap.inputs["Color"])
        nt.links.new(nmap.outputs[0], bsdf.inputs["Normal"])
    return m


textured = level == "high"
BODY = material("body", (28, 29, 31), textured)
LID = material("lid", (30, 31, 33), textured)
LINER = material("liner", (12, 12, 13), False)


def box(name, size, at, mat, bevel=0.0, segs=2):
    bpy.ops.object.select_all(action="DESELECT")
    bpy.ops.mesh.primitive_cube_add(size=1, location=at)
    o = bpy.context.active_object
    o.name = name
    o.scale = size
    bpy.ops.object.transform_apply(scale=True)
    if bevel:
        b = o.modifiers.new("b", "BEVEL")
        b.width, b.segments = bevel, segs
        bpy.ops.object.modifier_apply(modifier=b.name)
    o.data.materials.append(mat)
    return o


def uv_box(o, size=0.5):
    bpy.context.view_layer.objects.active = o
    o.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.cube_project(cube_size=size)
    bpy.ops.object.mode_set(mode="OBJECT")
    o.select_set(False)


def dome(name, radius_xy, rise, z0, mat, rings, segs):
    """A hemisphere scaled to radius_xy across and rise tall, its rim at z0, closed underneath."""
    bpy.ops.mesh.primitive_uv_sphere_add(segments=segs, ring_count=rings * 2, radius=1, location=(0, 0, 0))
    o = bpy.context.active_object
    o.name = name
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=(0, 0, 0), plane_no=(0, 0, 1), clear_inner=True)
    rim = [e for e in bm.edges if e.is_boundary]
    bmesh.ops.edgeloop_fill(bm, edges=rim)
    bm.to_mesh(o.data)
    bm.free()
    o.scale = (radius_xy, radius_xy, rise)
    o.location = (0, 0, z0)
    bpy.ops.object.transform_apply(location=True, scale=True)
    o.data.materials.append(mat)
    return o


parts = []
if level == "high":
    hw = BODY_W / 2
    # the liner inside the slats, dark
    parts.append(box("liner", (BODY_W - 0.06, BODY_W - 0.06, BODY_H - SKIRT_H - 0.04), (0, 0, SKIRT_H + (BODY_H - SKIRT_H) / 2), LINER))
    # 11 bevelled slats a side, with gaps, from the skirt to the top band
    n, slat_w, slat_d = 11, 0.032, 0.022
    zc, hs = SKIRT_H + (BODY_H - SKIRT_H - 0.05) / 2, BODY_H - SKIRT_H - 0.05
    for side, (axis, sign) in enumerate((("x", 1), ("y", 1), ("x", -1), ("y", -1))):
        # placed and sized per face, no rotation (a rotation applied to a selection turned two faces' slats onto the
        # other two)
        for i in range(n):
            u = -hw + 0.03 + (BODY_W - 0.06) * (i + 0.5) / n
            off = sign * (hw - slat_d / 2)
            at, size = ((off, u, zc), (slat_d, slat_w, hs)) if axis == "x" else ((u, off, zc), (slat_w, slat_d, hs))
            parts.append(box(f"slat_{side}_{i}", size, at, BODY, bevel=0.006, segs=1))
    # bands: the skirt at the foot and a band at the top, rounded corners
    parts.append(box("skirt", (BODY_W + 0.02, BODY_W + 0.02, SKIRT_H), (0, 0, SKIRT_H / 2), BODY, bevel=0.03, segs=3))
    parts.append(box("band", (BODY_W + 0.03, BODY_W + 0.03, 0.06), (0, 0, BODY_H - 0.03), BODY, bevel=0.03, segs=3))
    # the hood: a dome with a rim, two slots cut front and back (+-X)
    rim = box("hood_rim", (HOOD_W, HOOD_W, 0.05), (0, 0, BODY_H + 0.025), LID, bevel=0.06, segs=4)
    hood = dome("hood", HOOD_W / 2 * 0.97, HOOD_H - 0.05, BODY_H + 0.05, LID, rings=8, segs=32)
    for sx in (-1, 1):
        cut = box(f"slot_cut_{sx}", (0.3, 0.30, 0.10), (sx * HOOD_W * 0.42, 0, BODY_H + 0.11), LID, bevel=0.02, segs=2)
        mod = hood.modifiers.new(f"slot{sx}", "BOOLEAN")
        mod.operation, mod.object = "DIFFERENCE", cut
        bpy.context.view_layer.objects.active = hood
        bpy.ops.object.modifier_apply(modifier=mod.name)
        bpy.data.objects.remove(cut, do_unlink=True)
        # the dark inside seen through the slot
        parts.append(box(f"slot_shadow_{sx}", (0.04, 0.28, 0.08), (sx * HOOD_W * 0.30, 0, BODY_H + 0.11), LINER))
    parts += [rim, hood]
    for o in parts:
        uv_box(o)
else:
    # low: an octagonal prism body and a coarse dome, flat colors
    bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=BODY_W / 2 / math.cos(math.pi / 8), depth=BODY_H, location=(0, 0, BODY_H / 2))
    body = bpy.context.active_object
    body.name = "body"
    body.rotation_euler = (0, 0, math.pi / 8)
    bpy.ops.object.transform_apply(rotation=True)
    body.data.materials.append(BODY)
    hood = dome("hood", HOOD_W / 2, HOOD_H, BODY_H, LID, rings=4, segs=8)
    parts += [body, hood]

for o in list(bpy.data.objects):
    if o.type != "MESH":
        bpy.data.objects.remove(o, do_unlink=True)
        continue
    # no zero-area faces (a sphere's poles cut by the bisect, slivers left by the slot cuts): merge coincident points,
    # dissolve what collapsed, triangulate (an n-gon fill of the dome's rim leaves no slivers once triangulated)
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=1e-5)
    bmesh.ops.triangulate(bm, faces=bm.faces, quad_method="BEAUTY", ngon_method="BEAUTY")
    bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=1e-5)
    bm.to_mesh(o.data)
    bm.free()
bpy.ops.export_scene.gltf(filepath=out, export_format="GLB", export_yup=True, export_apply=True, export_animations=False)
print("DONE", out, sum(len(o.data.polygons) for o in bpy.data.objects if o.type == "MESH"), "faces")
