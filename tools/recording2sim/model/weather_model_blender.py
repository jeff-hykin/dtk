"""Blender half of weather_model.py: one texture atlas over a model's meshes (Smart UV Project, all meshes packed into one
square) and its bakes, as arrays for weather_model.py.

    blender -b --factory-startup --python weather_model_blender.py -- IN.npz OUT.npz SIZE SAMPLES AO_NEAR AO_FAR MARGIN_PX

IN.npz: points (n, 3) in metres in the model's frame, counts and indices (USD's faceVertexCounts / faceVertexIndices of
all meshes concatenated, the indices into the concatenated points), corner_st (one per corner, the meshes' own texture
coordinates), mesh_faces (each mesh's face count, in order). The faces are built in that order with their corners in
that order, so a loop's index here is a corner's index there.
OUT.npz: uv (one per corner, the atlas), and SIZE x SIZE images (row 0 the atlas's top, v = 1): position (xyz, metres),
normal (xyz, the face's), st (the corner_st interpolated), face (the face's index, -1 where no face covers the texel),
ao (near, far: ambient occlusion within AO_NEAR and AO_FAR metres, 1 open; baked at half the size, NaN where that
missed the surface).
"""

import math
import os
import sys

import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1 :]
IN, OUT = argv[0], argv[1]
SIZE, SAMPLES = int(argv[2]), int(argv[3])
AO_NEAR, AO_FAR, MARGIN_PX = float(argv[4]), float(argv[5]), float(argv[6])

data = np.load(IN)
points, counts, indices = data["points"], data["counts"], data["indices"]
corner_st, mesh_faces = data["corner_st"], data["mesh_faces"]

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

# One object per mesh, so the unwrap packs islands of every mesh together and ambient occlusion sees all of them.
objects = []
starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
face0 = 0
for m, nf in enumerate(mesh_faces):
    f_counts = counts[face0 : face0 + nf]
    c0 = starts[face0]
    c1 = c0 + f_counts.sum()
    f_idx = indices[c0:c1]
    used, local = np.unique(f_idx, return_inverse=True)
    me = bpy.data.meshes.new(f"m{m}")
    me.vertices.add(len(used))
    me.vertices.foreach_set("co", points[used].astype(np.float32).ravel())
    me.loops.add(len(f_idx))
    me.loops.foreach_set("vertex_index", local.astype(np.int32))
    me.polygons.add(nf)
    me.polygons.foreach_set("loop_start", (starts[face0 : face0 + nf] - c0).astype(np.int32))
    me.polygons.foreach_set("loop_total", f_counts.astype(np.int32))
    me.update(calc_edges=True)
    atlas = me.uv_layers.new(name="atlas")
    me.uv_layers.active = atlas
    atlas.active_render = True
    # the meshes' own st as two float attributes (a FLOAT2 corner attribute would be taken for a UV map)
    for k, name in enumerate(("ost_u", "ost_v")):
        a = me.attributes.new(name, "FLOAT", "CORNER")
        a.data.foreach_set("value", corner_st[c0:c1, k].astype(np.float32))
    fid = me.attributes.new("fid", "FLOAT", "FACE")
    fid.data.foreach_set("value", np.arange(face0, face0 + nf, dtype=np.float32))
    assert len(me.loops) == len(f_idx) and len(me.polygons) == nf, "Blender changed the mesh's corners"
    ob = bpy.data.objects.new(f"m{m}", me)
    scene.collection.objects.link(ob)
    objects.append(ob)
    face0 += nf

# Unwrap: every mesh's islands in one square, area-proportional (one texel size everywhere).
bpy.ops.object.select_all(action="DESELECT")
for ob in objects:
    ob.select_set(True)
bpy.context.view_layer.objects.active = objects[0]
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
ANGLE = float(os.environ.get("WEATHER_ANGLE", 66))
bpy.ops.uv.smart_project(angle_limit=math.radians(ANGLE), island_margin=0.0, area_weight=0.0, correct_aspect=True, scale_to_bounds=False)
bpy.ops.uv.pack_islands(udim_source="CLOSEST_UDIM", rotate=True, scale=True, margin_method=os.environ.get("WEATHER_MM", "FRACTION"),
                        margin=MARGIN_PX / SIZE, shape_method=os.environ.get("WEATHER_SHAPE", "CONCAVE"))
bpy.ops.object.mode_set(mode="OBJECT")

uv = np.zeros((len(indices), 2), np.float32)
for ob, c0 in zip(objects, [starts[f] for f in np.concatenate([[0], np.cumsum(mesh_faces)[:-1]])]):
    n = len(ob.data.loops)
    buf = np.zeros(n * 2, np.float32)
    ob.data.uv_layers["atlas"].data.foreach_get("uv", buf)
    uv[c0 : c0 + n] = buf.reshape(-1, 2)

if os.environ.get("WEATHER_UNWRAP_ONLY"):
    tri = []
    for ob in objects:
        me = ob.data
        me.calc_loop_triangles()
        n = len(me.loop_triangles)
        li = np.zeros(n * 3, np.int32)
        me.loop_triangles.foreach_get("loops", li)
        buf = np.zeros(len(me.loops) * 2, np.float32)
        me.uv_layers["atlas"].data.foreach_get("uv", buf)
        t = buf.reshape(-1, 2)[li].reshape(-1, 3, 2)
        tri.append(0.5 * np.abs(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])).sum())
    print(f"UNWRAP angle {ANGLE}: uv area used {sum(tri):.3f}")
    sys.exit(0)

# Bakes: emission of a shader that writes the wanted data, into float images.
scene.render.engine = "CYCLES"
# CPU by default: Metal device setup hung (0% CPU, never returning) in a headless run on this Mac; WEATHER_GPU=1 tries it.
if os.environ.get("WEATHER_GPU"):
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "METAL"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = True
    scene.cycles.device = "GPU"
scene.cycles.seed = 0
scene.render.bake.margin = 0
scene.render.bake.use_clear = True

mat = bpy.data.materials.new("bake")
mat.use_nodes = True
nt = mat.node_tree
nt.nodes.clear()
out_node = nt.nodes.new("ShaderNodeOutputMaterial")
emit = nt.nodes.new("ShaderNodeEmission")
nt.links.new(emit.outputs["Emission"], out_node.inputs["Surface"])
image_node = nt.nodes.new("ShaderNodeTexImage")
nt.nodes.active = image_node
for ob in objects:
    ob.data.materials.append(mat)
    ob.data.uv_layers.active = ob.data.uv_layers["atlas"]

lo = points.min(0)
extent = max(float((points.max(0) - lo).max()), 1e-6)


def node(kind, **inputs):
    n = nt.nodes.new(kind)
    for k, v in inputs.items():
        setattr(n, k, v)
    return n


def combine(x, y, z):
    c = node("ShaderNodeCombineXYZ")
    for i, s in enumerate((x, y, z)):
        if s is not None:
            nt.links.new(s, c.inputs[i])
    return c.outputs[0]


def bake(name, color_socket, samples, size=SIZE):
    image = bpy.data.images.new(name, size, size, alpha=True, float_buffer=True)
    image.colorspace_settings.name = "Non-Color"
    image_node.image = image
    for link in list(emit.inputs["Color"].links):
        nt.links.remove(link)
    nt.links.new(color_socket, emit.inputs["Color"])
    scene.cycles.samples = samples
    bpy.ops.object.select_all(action="DESELECT")
    for ob in objects:
        ob.select_set(True)
    bpy.ops.object.bake(type="EMIT", margin=0, use_clear=True)
    px = np.zeros(size * size * 4, np.float32)
    image.pixels.foreach_get(px)
    return px.reshape(size, size, 4)[::-1]  # Blender's row 0 is the bottom (v = 0)


geometry = node("ShaderNodeNewGeometry")
# position, normalized into [0, 1] about the model's box (emission is kept as is, but stay positive)
sub = node("ShaderNodeVectorMath", operation="SUBTRACT")
nt.links.new(geometry.outputs["Position"], sub.inputs[0])
sub.inputs[1].default_value = lo
scale = node("ShaderNodeVectorMath", operation="SCALE")
nt.links.new(sub.outputs[0], scale.inputs[0])
scale.inputs["Scale"].default_value = 1 / extent
pos = bake("pos", scale.outputs[0], 1)
covered = pos[..., 3] > 0.5
position = pos[..., :3] * extent + lo

half = node("ShaderNodeVectorMath", operation="MULTIPLY_ADD")
nt.links.new(geometry.outputs["True Normal"], half.inputs[0])
half.inputs[1].default_value = (0.5, 0.5, 0.5)
half.inputs[2].default_value = (0.5, 0.5, 0.5)
normal = bake("nrm", half.outputs[0], 1)[..., :3] * 2 - 1

st_u = node("ShaderNodeAttribute", attribute_name="ost_u", attribute_type="GEOMETRY")
st_v = node("ShaderNodeAttribute", attribute_name="ost_v", attribute_type="GEOMETRY")
fid_attr = node("ShaderNodeAttribute", attribute_name="fid", attribute_type="GEOMETRY")
# st can be negative (repeating textures): offset it so the emission stays positive
off = node("ShaderNodeVectorMath", operation="ADD")
nt.links.new(combine(st_u.outputs["Fac"], st_v.outputs["Fac"], fid_attr.outputs["Fac"]), off.inputs[0])
ST_OFFSET = 0.0
off.inputs[1].default_value = (ST_OFFSET, ST_OFFSET, 1.0)
attr = bake("attr", off.outputs[0], 1)
st = attr[..., :2] - ST_OFFSET
face = np.where(covered, np.rint(attr[..., 2] - 1), -1).astype(np.int64)

ao_near = node("ShaderNodeAmbientOcclusion", samples=8, only_local=False)
ao_near.inputs["Distance"].default_value = AO_NEAR
ao_far = node("ShaderNodeAmbientOcclusion", samples=8, only_local=False)
ao_far.inputs["Distance"].default_value = AO_FAR
# occlusion varies slowly: baked at half the size (a quarter of the rays), each texel then covering 2 x 2
ao = bake("ao", combine(ao_near.outputs["AO"], ao_far.outputs["AO"], None), SAMPLES, SIZE // 2)
ao_cov = ao[..., 3:4] > 0.5
ao = np.where(ao_cov, ao[..., :2], np.nan)  # weather_model.py fills these from the nearest baked texel
ao = np.repeat(np.repeat(ao, 2, 0), 2, 1)

np.savez_compressed(
    OUT,
    uv=uv,
    position=position.astype(np.float32),
    normal=normal.astype(np.float32),
    st=st.astype(np.float32),
    face=face.astype(np.int32),
    ao=ao.astype(np.float32),
)
print("weather_model_blender: wrote", OUT)
