"""Runs inside Blender (render_viewframes.py --backend blender starts it): imports one USD scene once, then renders a
centered pinhole canvas from every pose in a job file.

    Blender -b --factory-startup -P blender_render.py -- JOB.json

JOB.json: {"usd", "out", "width", "height", "focal" (px, square pixels), "look": "day"|"night", "engine",
"samples", "poses": [{"name", "eye": [x,y,z], "optical": 3x3 rows = camera x,y,z axes (OpenCV: x right, y down,
z forward) in the scene frame}]}. Writes OUT/<name>.png (8-bit sRGB) per pose.

Blender's USD importer reads primvar-driven colors as a mesh attribute lookup (an Attribute node), and a placed copy
sets primvars:body_color / <part>_color on its reference prim, not on the meshes, so the lookup finds nothing (black).
After the import each such material is copied per placed copy and its Attribute node replaced by that copy's color
(copies only for recolored parts; a copy with no color of its own gets the reader's fallback, else mid gray).
"""

import json
import re
import sys
import time

import bpy
import numpy as np
from mathutils import Matrix, Vector
from pxr import Usd, UsdGeom, UsdShade

job = json.loads(open(sys.argv[sys.argv.index("--") + 1]).read())
started = time.time()
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
bpy.ops.wm.usd_import(filepath=job["usd"], support_scene_instancing=False, import_textures_mode="IMPORT_NONE",
                      import_guide=False, import_proxy=False, import_render=True, create_world_material=True)
print(f"blender_render: imported in {time.time() - started:.1f} s: "
      f"{sum(o.type == 'MESH' for o in bpy.data.objects)} meshes, {len(bpy.data.materials)} materials")


def base(name: str) -> str:
    return re.sub(r"\.\d{3,}$", "", name)


def reader_fallbacks(stage) -> dict:
    """primvar name -> the fallback color its reader's surface had authored (first one found)."""
    out = {}
    for prim in stage.Traverse():
        if prim.IsA(UsdShade.Shader):
            shader = UsdShade.Shader(prim)
            if str(shader.GetIdAttr().Get() or "").startswith("UsdPrimvarReader_float3"):
                name = shader.GetInput("varname").Get()
                fallback = shader.GetInput("fallback")
                if name and name not in out and fallback and fallback.Get() is not None:
                    out[name] = tuple(fallback.Get())
    return out


# placed copies with color primvars: prim path -> {primvar name: color}
stage = Usd.Stage.Open(job["usd"])
tints = {}
for prim in stage.Traverse():
    if not prim.HasAuthoredReferences():
        continue
    colors = {}
    for primvar in prim.GetAttributes():
        name = primvar.GetName()
        if name.startswith("primvars:") and name.endswith("_color") and primvar.Get() is not None:
            colors[name[len("primvars:"):]] = tuple(float(c) for c in primvar.Get())
    if colors:
        tints[str(prim.GetPath())] = colors
fallbacks = reader_fallbacks(stage)
# the stage's dome (first one): its latlong texture, radiance (color x intensity x 2^exposure) and rotation
dome = None
for prim in stage.Traverse():
    if prim.GetTypeName() == "DomeLight":
        get = lambda name, fallback: prim.GetAttribute(name).Get() if prim.GetAttribute(name).HasAuthoredValue() else fallback
        file = get("inputs:texture:file", None)
        placed = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        dome = {"texture": (file.resolvedPath or None) if file else None,
                "radiance": [c * get("inputs:intensity", 1.0) * 2 ** get("inputs:exposure", 0.0)
                             for c in get("inputs:color", (1.0, 1.0, 1.0))],
                # USD matrices are row-vector: the transpose's columns are the dome's axes in the world
                "world_from_dome": Matrix([[placed[r][c] for c in range(3)] for r in range(3)]).transposed().normalized()}
        break


def dome_world(world) -> bool:
    """The world as the stage's dome, as the sim camera draws it: camera rays see its texture (looked up as Hydra Storm
    does, +Y its top row, +Z its middle column, turned by the dome's rotation) times its radiance; every other ray (the
    light on surfaces) sees the texture's mean, the same ambient the camera gives. False when it has no texture."""
    if not dome or not dome["texture"]:
        return False
    nodes, links = world.node_tree.nodes, world.node_tree.links
    output = next((n for n in nodes if n.type == "OUTPUT_WORLD"), None) or nodes.new("ShaderNodeOutputWorld")
    coordinates = nodes.new("ShaderNodeTexCoord")
    mapping = nodes.new("ShaderNodeMapping")
    mapping.vector_type = "VECTOR"
    # Blender's equirect has +Z its top row and +X its middle column, so Storm's direction d is Blender's (d.z, d.x, d.y)
    storm_to_blender = Matrix(((0, 0, 1), (1, 0, 0), (0, 1, 0)))
    mapping.inputs["Rotation"].default_value = (storm_to_blender @ dome["world_from_dome"].transposed()).to_euler("XYZ")
    texture = nodes.new("ShaderNodeTexEnvironment")
    texture.image = bpy.data.images.load(dome["texture"])
    links.new(coordinates.outputs["Generated"], mapping.inputs["Vector"])
    links.new(mapping.outputs["Vector"], texture.inputs["Vector"])
    # the texture's mean over the sphere (rows weighted by their solid angle); Blender's rows run bottom up
    width, height = texture.image.size
    pixels = np.empty(width * height * 4, np.float32)
    texture.image.pixels.foreach_get(pixels)
    weight = np.sin(np.pi * (np.arange(height) + 0.5) / height)
    mean = (pixels.reshape(height, width, 4)[..., :3] * weight[:, None, None]).sum((0, 1)) / (weight.sum() * width)
    seen = nodes.new("ShaderNodeBackground")
    lit = nodes.new("ShaderNodeBackground")
    links.new(texture.outputs["Color"], seen.inputs["Color"])
    lit.inputs["Color"].default_value = (*(mean * dome["radiance"]), 1)
    seen.inputs["Strength"].default_value = 1.0
    lit.inputs["Strength"].default_value = 1.0
    tint = nodes.new("ShaderNodeMixRGB")  # the radiance (color x intensity) as a multiply
    tint.blend_type = "MULTIPLY"
    tint.inputs["Fac"].default_value = 1.0
    tint.inputs["Color2"].default_value = (*dome["radiance"], 1)
    links.new(texture.outputs["Color"], tint.inputs["Color1"])
    links.new(tint.outputs["Color"], seen.inputs["Color"])
    path = nodes.new("ShaderNodeLightPath")
    mix = nodes.new("ShaderNodeMixShader")
    links.new(path.outputs["Is Camera Ray"], mix.inputs["Fac"])
    links.new(lit.outputs["Background"], mix.inputs[1])
    links.new(seen.outputs["Background"], mix.inputs[2])
    links.new(mix.outputs["Shader"], output.inputs["Surface"])
    return True


def blender_object_for(path: str):
    """The empty the importer made for a prim: walk the hierarchy by prim names (Blender adds .NNN to repeats)."""
    parts = path.strip("/").split("/")
    candidates = [o for o in bpy.data.objects if o.parent is None]
    found = None
    for part in parts:
        match = [o for o in candidates if base(o.name) == part]
        if match:
            found = match[0]
            candidates = list(found.children)
        elif found is not None:
            continue  # a scope the importer merged away
    return found if found is not None and base(found.name) == parts[-1] else None


def color_attribute_nodes(material):
    if not material or not material.node_tree:
        return []
    return [n for n in material.node_tree.nodes if n.type == "ATTRIBUTE" and n.attribute_name.endswith("_color")]


def replace_lookups(material, colors: dict) -> None:
    """Each primvar lookup in MATERIAL becomes a fixed color: COLORS's, else the reader's fallback, else mid gray."""
    tree = material.node_tree
    for node in color_attribute_nodes(material):
        color = colors.get(node.attribute_name) or fallbacks.get(node.attribute_name) or (0.5, 0.5, 0.5)
        rgb = tree.nodes.new("ShaderNodeRGB")
        rgb.outputs[0].default_value = (*color[:3], 1.0)
        for link in list(node.outputs["Color"].links) + list(node.outputs["Vector"].links):
            tree.links.new(rgb.outputs[0], link.to_socket)
        tree.nodes.remove(node)


def tinted_copy(material, colors: dict, cache: dict):
    key = (material.name, tuple(sorted(colors.items())))
    if key not in cache:
        cache[key] = material.copy()
        replace_lookups(cache[key], colors)
    return cache[key]


cache = {}
tinted_objects = 0
missed = 0
for path, colors in tints.items():
    root = blender_object_for(path)
    if root is None:
        missed += 1
        continue
    for obj in [root, *root.children_recursive]:
        if obj.type != "MESH":
            continue
        for slot in obj.material_slots:
            shared = slot.material
            if color_attribute_nodes(shared):
                slot.link = "OBJECT"  # this object's own material, not the mesh's (the mesh data is shared)
                slot.material = tinted_copy(shared, colors, cache)
                tinted_objects += 1
# copies with no color of their own keep the shared material: its lookup becomes the fallback color, in place
for material in [m for m in bpy.data.materials if color_attribute_nodes(m) and m not in cache.values()]:
    replace_lookups(material, {})
print(f"blender_render: {len(tints)} placed copies with colors, {tinted_objects} mesh slots tinted, "
      f"{len(cache)} material copies, {missed} copies not found in the import")

# guide-purpose prims are not imported (import_guide=False); meshes under a collision scope or with displayOpacity 0 are hidden
def ancestors(obj):
    while obj.parent is not None:
        obj = obj.parent
        yield obj


hidden = 0
for obj in bpy.data.objects:
    if obj.type == "MESH" and any(base(p.name) == "collision" for p in ancestors(obj)):
        obj.hide_render = True  # an object's collision scope: the sim's hulls, never drawn
        hidden += 1
    elif obj.type == "MESH" and "displayOpacity" in obj.data.attributes:
        opacity = obj.data.attributes["displayOpacity"]
        values = [0.0] * len(opacity.data)
        opacity.data.foreach_get("value", values)
        if values and max(values) == 0.0:
            obj.hide_render = True
            hidden += 1
print(f"blender_render: {hidden} collision / invisible meshes hidden")

# a mesh with only primvars:displayColor (no bound material) is drawn in that color, as the sim's camera does;
# Blender imports it as a color attribute that its default surface ignores
display = bpy.data.materials.new("displayColor")
display.use_nodes = True
principled = next(n for n in display.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
lookup = display.node_tree.nodes.new("ShaderNodeAttribute")
lookup.attribute_name = "displayColor"
display.node_tree.links.new(lookup.outputs["Color"], principled.inputs["Base Color"])
principled.inputs["Roughness"].default_value = 0.8
colored = 0
for obj in bpy.data.objects:
    if obj.type == "MESH" and not obj.hide_render and "displayColor" in obj.data.attributes \
            and not any(slot.material for slot in obj.material_slots):
        if obj.material_slots:
            for slot in obj.material_slots:
                slot.link = "OBJECT"
                slot.material = display
        else:
            obj.data.materials.append(display)
        colored += 1
print(f"blender_render: {colored} meshes drawn in their displayColor")

# camera: a centered pinhole with square pixels, focal in pixels
camera_data = bpy.data.cameras.new("viewframe")
camera_data.sensor_fit = "HORIZONTAL"
camera_data.sensor_width = float(job["width"])
camera_data.lens = float(job["focal"])
camera_data.clip_start = 0.05
camera_data.clip_end = 500.0
camera = bpy.data.objects.new("viewframe", camera_data)
scene.collection.objects.link(camera)
scene.camera = camera
render = scene.render
render.resolution_x, render.resolution_y = int(job["width"]), int(job["height"])
render.resolution_percentage = 100
render.image_settings.file_format = "PNG"
render.image_settings.color_mode = "RGB"
try:
    render.engine = job.get("engine", "BLENDER_EEVEE")
except TypeError as error:
    print("blender_render: engine", error)
if render.engine == "CYCLES":
    scene.cycles.samples = int(job.get("samples", 16))
    scene.cycles.use_denoising = True
else:
    scene.eevee.taa_render_samples = int(job.get("samples", 16))
scene.view_settings.view_transform = "Standard"
scene.view_settings.look = "None"


def light_scene(look: str) -> None:
    world = scene.world or bpy.data.worlds.new("world")
    scene.world = world
    world.use_nodes = True
    background = next((n for n in world.node_tree.nodes if n.type == "BACKGROUND"), None)
    if look == "stage":
        # the stage's own lights only: its dome as the world (sky and ambient), nothing added
        if not dome_world(world) and background:
            background.inputs["Color"].default_value = (*(dome["radiance"] if dome else (0, 0, 0)), 1)
            background.inputs["Strength"].default_value = 1.0
    elif look == "night":
        if background:
            for link in list(background.inputs["Color"].links):
                world.node_tree.links.remove(link)
            background.inputs["Color"].default_value = (0.02, 0.025, 0.04, 1)
            background.inputs["Strength"].default_value = 1.0
        dome_world(world)  # the stage's own (night) sky
        moon = bpy.data.objects.new("moon", bpy.data.lights.new("moon", "SUN"))
        moon.data.energy = 0.05
        moon.data.color = (0.6, 0.7, 1.0)
        moon.rotation_euler = (0.6, 0.2, 0.8)
        scene.collection.objects.link(moon)
        # street lights: every mesh whose material is a bulb glows and gets a warm point light under it
        lamps = 0
        for obj in [o for o in bpy.data.objects if o.type == "MESH" and not o.hide_render]:
            if any(slot.material and "bulb" in slot.material.name.lower() for slot in obj.material_slots):
                corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
                center = sum(corners, Vector()) / 8
                lamp = bpy.data.objects.new("street_light", bpy.data.lights.new("street_light", "POINT"))
                lamp.data.energy = 1500.0
                lamp.data.color = (1.0, 0.72, 0.42)
                lamp.data.shadow_soft_size = 0.25
                lamp.location = center - Vector((0, 0, 0.3))
                scene.collection.objects.link(lamp)
                for slot in obj.material_slots:
                    principled = next((n for n in slot.material.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None) \
                        if slot.material and slot.material.node_tree else None
                    if principled:
                        principled.inputs["Emission Color"].default_value = (1.0, 0.75, 0.45, 1)
                        principled.inputs["Emission Strength"].default_value = 20.0
                lamps += 1
        print(f"blender_render: night: {lamps} street lights")
        scene.view_settings.exposure = 1.0
    else:
        # overcast: a flat bright sky and a high, soft sun, so street-level surfaces are not lost in building shadow
        if background:
            for link in list(background.inputs["Color"].links):
                world.node_tree.links.remove(link)
            background.inputs["Color"].default_value = (0.6, 0.65, 0.75, 1)
            background.inputs["Strength"].default_value = 1.2

        sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
        sun.data.energy = 2.5
        sun.data.angle = 0.3
        sun.rotation_euler = (0.35, 0.1, 0.9)
        scene.collection.objects.link(sun)


light_scene(job.get("look", "day"))
for light in job.get("lights", []):
    lamp = bpy.data.objects.new("lamp", bpy.data.lights.new("lamp", "POINT"))
    lamp.data.energy = light.get("watts", 400.0)
    lamp.data.color = light.get("color", (1.0, 0.75, 0.45))
    lamp.data.shadow_soft_size = 0.3
    lamp.location = light["at"]
    scene.collection.objects.link(lamp)

flip = Matrix(((1, 0, 0), (0, -1, 0), (0, 0, -1)))  # OpenCV camera axes -> Blender's (y up, looking down -z)
for pose in job["poses"]:
    optical = Matrix(pose["optical"]).transposed()  # columns = camera axes in the scene frame
    rotation = optical @ flip
    camera.matrix_world = Matrix.Translation(Vector(pose["eye"])) @ rotation.to_4x4()
    render.filepath = f"{job['out']}/{pose['name']}.png"
    drawn = time.time()
    bpy.ops.render.render(write_still=True)
    print(f"blender_render: {pose['name']} {time.time() - drawn:.1f} s", flush=True)
print(f"blender_render: done in {time.time() - started:.1f} s")
