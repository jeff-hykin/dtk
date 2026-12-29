"""blender -b --factory-startup -P make_planter.py -- <out.glb> <bush.glb> <concrete.jpg|#rrggbb> <soil.jpg|#rrggbb> --taper T --box-h H --plant-h P [--length L --width W] [--bushes N] [--detail D]
A concrete planter (straight or tapered sides, concrete texture, soil on top) with a library bush in it, normalized:
meters, +Z up, front +X (length along X), origin on the ground at the footprint center. Concrete material is named
planter_concrete (the paintable body).

--detail D (m, default 0: a plain shell): build the box to the bush's fidelity, so the planter is one model of one
detail level, never a scan-grade bush in a basic box: every edge bevelled (D / 2 wide, 3 segments), the faces cut
into a D grid and displaced a few mm by noise (cast concrete is never flat), the concrete's normal and roughness
maps beside its color (a folder of color.png/normal.png/roughness.png for <concrete>), and the soil a bumpy mesh.
Pick D so the box's triangles per m2 are within 10x of the bush's (look_check.py --consistency checks it)."""
import bpy, sys, math, bmesh
from mathutils import Vector, Matrix

argv = sys.argv[sys.argv.index("--") + 1:]
out, bush_path, concrete, soil = argv[:4]
opts = {}
i = 4
while i < len(argv):
    opts[argv[i].lstrip("-")] = float(argv[i + 1])
    i += 2
L, W = opts.get("length", 1.2), opts.get("width", 0.6)
box_h, plant_h, taper, nb = opts.get("box-h", 0.7), opts.get("plant-h", 0.55), opts.get("taper", 0.8), int(opts.get("bushes", 1))
detail = opts.get("detail", 0.0)

for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)


def material(name, image_path, scale):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Roughness"].default_value = 0.9
    if image_path.startswith("#"):
        # a flat color (low poly: no textures), given as sRGB hex
        srgb = [int(image_path[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        bsdf.inputs["Base Color"].default_value = (*[c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in srgb], 1)
        return m
    import os
    folder = image_path if os.path.isdir(image_path) else None
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(os.path.join(folder, "color.png") if folder else image_path)
    nt.links.new(tex.outputs[0], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.9
    if folder:
        # a PBR set (materials.py's cache): its normal and roughness maps too, exported into the glTF
        rough = nt.nodes.new("ShaderNodeTexImage")
        rough.image = bpy.data.images.load(os.path.join(folder, "roughness.png"))
        rough.image.colorspace_settings.name = "Non-Color"
        nt.links.new(rough.outputs[0], bsdf.inputs["Roughness"])
        nrm_img = nt.nodes.new("ShaderNodeTexImage")
        nrm_img.image = bpy.data.images.load(os.path.join(folder, "normal.png"))
        nrm_img.image.colorspace_settings.name = "Non-Color"
        nrm = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(nrm_img.outputs[0], nrm.inputs["Color"])
        nt.links.new(nrm.outputs[0], bsdf.inputs["Normal"])
    return m


def cast_concrete(obj, cell):
    """Bevel every edge (cell / 2 wide), cut the faces into a cell grid and push them a few mm by noise along their
    normals: the unevenness of cast concrete, at the detail of the bush beside it."""
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bev = obj.modifiers.new("bevel", "BEVEL")
    bev.width, bev.segments, bev.limit_method = cell / 2, 3, "NONE"
    bpy.ops.object.modifier_apply(modifier=bev.name)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    for _ in range(8):
        long = [e for e in bm.edges if e.calc_length() > cell * 1.5]
        if not long:
            break
        bmesh.ops.subdivide_edges(bm, edges=long, cuts=1, use_grid_fill=True)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bm.normal_update()
    from mathutils import noise
    for v in bm.verts:
        n = noise.noise(v.co * 6.0) * 0.6 + noise.noise(v.co * 23.0) * 0.4
        v.co += v.normal * n * 0.004
    bm.to_mesh(obj.data)
    bm.free()
    obj.select_set(False)


def shell(name, lt, wt, lb, wb, h, wall):
    """A frustum box with an open top and a wall thickness, as one closed mesh (outer + inner + rim)."""
    bm = bmesh.new()
    def ring(l, w, z):
        return [bm.verts.new((sx * l, sy * w, z)) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    ob, ot = ring(lb, wb, 0), ring(lt, wt, h)
    it = ring(lt - wall, wt - wall, h)
    ib = ring(lt - wall - (lt - lb), wt - wall - (wt - wb), 0.12)
    bm.faces.new(list(reversed(ob)))
    for k in range(4):
        n = (k + 1) % 4
        bm.faces.new((ob[k], ob[n], ot[n], ot[k]))
        bm.faces.new((ot[k], ot[n], it[n], it[k]))
        bm.faces.new((it[k], it[n], ib[n], ib[k]))
    bm.faces.new(ib)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    ob_ = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob_)
    return ob_


def box_uv(obj, size):
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.cube_project(cube_size=size)
    bpy.ops.object.mode_set(mode="OBJECT")
    obj.select_set(False)


lt, wt = L / 2, W / 2
lb, wb = lt * taper, wt * taper
body = shell("planter_body", lt, wt, lb, wb, box_h, 0.06)
if detail:
    cast_concrete(body, detail)
box_uv(body, 1.5)
body.data.materials.append(material("planter_concrete", concrete, 1))

# soil: a plane a few cm under the rim
bpy.ops.mesh.primitive_plane_add(size=1, location=(0, 0, box_h - 0.06))
soil_ob = bpy.context.active_object
soil_ob.name = "planter_soil"
soil_ob.scale = ((lt - 0.06) * 2, (wt - 0.06) * 2, 1)
bpy.ops.object.transform_apply(scale=True)
if detail:
    # bumpy soil (a few cm of lumps), cut to the same grid as the box
    from mathutils import noise
    bm = bmesh.new()
    bm.from_mesh(soil_ob.data)
    bmesh.ops.subdivide_edges(bm, edges=bm.edges, cuts=max(1, int(2 * lt / detail)), use_grid_fill=True)
    for v in bm.verts:
        v.co.z += noise.noise(v.co * 5.0) * 0.02
    bm.to_mesh(soil_ob.data)
    bm.free()
box_uv(soil_ob, 0.8)
soil_ob.data.materials.append(material("planter_soil", soil, 1))

# bushes: the library bush, each fitted to its share of the top and plant_h tall
before = set(bpy.data.objects)
bpy.ops.import_scene.gltf(filepath=bush_path)
bush = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
for o in [o for o in bpy.data.objects if o not in before and o.type != "MESH"]:
    pass
lo = Vector((1e9,) * 3)
hi = Vector((-1e9,) * 3)
for o in bush:
    for v in o.data.vertices:
        p = o.matrix_world @ v.co
        lo = Vector(map(min, lo, p))
        hi = Vector(map(max, hi, p))
size = hi - lo
share = (2 * lt) / nb
for k in range(nb):
    sx = share * 1.05 / size.x
    sy = 2 * wt * 1.05 / size.y
    sz = (plant_h + 0.12) / size.z
    cx = -lt + share * (k + 0.5)
    T = Matrix.Translation((cx, 0, box_h - 0.12)) @ Matrix.Diagonal((sx, sy, sz, 1)) @ Matrix.Translation(-Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z)))
    for o in bush:
        c = o.copy() if k < nb - 1 else o
        if c is not o:
            c.data = o.data.copy()
            bpy.context.scene.collection.objects.link(c)
        mw = c.matrix_world.copy()
        c.parent = None
        c.data.transform(T @ mw)
        c.matrix_world = Matrix.Identity(4)
        c.name = f"bush_{k}_{o.name}"[:60]
for o in list(bpy.data.objects):
    if o.type != "MESH":
        bpy.data.objects.remove(o, do_unlink=True)
bpy.ops.export_scene.gltf(filepath=out, export_format="GLB", export_yup=True, export_apply=True, export_animations=False)
print("DONE", out)
