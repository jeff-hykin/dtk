"""Blender half of walkers_hd.py: a Rocketbox avatar (3ds Max Biped rig, FBX) posed standing and cut into rigid parts,
at three levels of detail, and its walk cycle as per-part pitch. Writes one .npz for walkers_hd.py.

    blender -b --python walkers_hd_blender.py -- AVATAR.fbx IDLE.fbx WALK.fbx OUT.npz MID_TRIS LOW_TRIS

The avatar is posed in the idle clip's first frame by copying each bone's world rotation from the clip's skeleton (the
avatars and the clips share the Biped rig, not its proportions). Levels: "high" the avatar's own mesh, "mid" and "low" it
decimated to MID_TRIS and LOW_TRIS (subdividing it for more triangles only smeared its UVs and hair cards). A triangle
goes to the part whose bones weigh on its corners most. The walk is the walk clip's (root motion in xy, one cycle) pitch
of each part about the body's left axis, relative to its parent part, minus the idle clip's standing pitch.
Everything is in the model frame: +X forward, +Y left, +Z up, metres, the soles on z = 0 and the hips over the origin.
"""

import sys

import bpy
import numpy as np

# part: (the bone whose head is its hinge, parent part, bones that ride on it by prefix, the bone its own bone ends at)
PARTS = {
    "upper_leg_l": ("Bip01 L Thigh", "torso", (), "Bip01 L Calf"),
    "lower_leg_l": ("Bip01 L Calf", "upper_leg_l", ("Bip01 L Foot", "Bip01 L Toe"), "Bip01 L Foot"),
    "upper_leg_r": ("Bip01 R Thigh", "torso", (), "Bip01 R Calf"),
    "lower_leg_r": ("Bip01 R Calf", "upper_leg_r", ("Bip01 R Foot", "Bip01 R Toe"), "Bip01 R Foot"),
    "upper_arm_l": ("Bip01 L UpperArm", "torso", (), "Bip01 L Forearm"),
    "lower_arm_l": ("Bip01 L Forearm", "upper_arm_l", ("Bip01 L Hand", "Bip01 L Finger"), "Bip01 L Hand"),
    "upper_arm_r": ("Bip01 R UpperArm", "torso", (), "Bip01 R Forearm"),
    "lower_arm_r": ("Bip01 R Forearm", "upper_arm_r", ("Bip01 R Hand", "Bip01 R Finger"), "Bip01 R Hand"),
}
NAMES = list(PARTS) + ["torso"]


def part_of_bone(name: str) -> str:
    for part, (head, _, rides, _) in PARTS.items():
        if name == head or any(name.startswith(r) for r in rides):
            return part
    return "torso"


def load(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    return next(o for o in new if o.type == "ARMATURE"), [o for o in new if o.type == "MESH"]


def heads(arm, bones):
    return {b: np.array(arm.matrix_world @ arm.pose.bones[b].head) for b in bones}


def frame_of(forward_xy):
    """World -> model rotation: x along ``forward_xy``, z up, y left."""
    f = np.array([forward_xy[0], forward_xy[1], 0.0])
    f /= np.linalg.norm(f)
    up = np.array([0.0, 0.0, 1.0])
    return np.array([f, np.cross(up, f), up])


def pitch(d):
    """A segment's pitch about +Y in the model frame: 0 pointing down, positive swung back (-X)."""
    return float(np.arctan2(-d[0], -d[2]))


def pitches(h, rot):
    absolute = {p: pitch(rot @ (h[PARTS[p][3]] - h[PARTS[p][0]])) for p in PARTS}
    return {p: absolute[p] - (absolute[PARTS[p][1]] if PARTS[p][1] != "torso" else 0.0) for p in PARTS}


def apply_first(obj, kind, **settings):
    mod = obj.modifiers.new(kind.lower(), kind)
    for k, v in settings.items():
        setattr(mod, k, v)
    with bpy.context.temp_override(object=obj, active_object=obj):
        bpy.ops.object.modifier_move_to_index(modifier=mod.name, index=0)
        bpy.ops.object.modifier_apply(modifier=mod.name)


def tris_of(obj):
    return sum(len(p.vertices) - 2 for p in obj.data.polygons)


def level(src, arm, how, target, origin, rot):
    """``src`` copied, reshaped (``how``), skinned in the current pose: per-triangle corners in the model frame."""
    obj = src.copy()
    obj.data = src.data.copy()
    bpy.context.scene.collection.objects.link(obj)
    if how == "decimate" and tris_of(obj) > target:
        apply_first(obj, "DECIMATE", ratio=target / tris_of(obj), use_collapse_triangulate=True)
    weights = np.zeros((len(obj.data.vertices), len(NAMES)))
    group_part = [NAMES.index(part_of_bone(g.name)) for g in obj.vertex_groups]
    for v in obj.data.vertices:
        for g in v.groups:
            weights[v.index, group_part[g.group]] += g.weight
    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    me.calc_loop_triangles()
    mw = np.array(obj.matrix_world)
    co = np.array([v.co for v in me.vertices])
    co = (mw[:3, :3] @ co.T).T + mw[:3, 3]
    normals = np.array([n.vector for n in me.corner_normals])
    normals = (mw[:3, :3] @ normals.T).T
    uv = np.array([d.uv for d in me.uv_layers.active.data])
    lt = me.loop_triangles
    verts = np.array([t.vertices[:] for t in lt])
    loops = np.array([t.loops[:] for t in lt])
    mats = np.array([t.material_index for t in lt])
    part = weights[verts].sum(1).argmax(1)
    out = {
        "points": (rot @ (co[verts].reshape(-1, 3) - origin).T).T.reshape(-1, 3, 3),
        "normals": (rot @ normals[loops].reshape(-1, 3).T).T.reshape(-1, 3, 3),
        "uv": uv[loops],
        "material": mats,
        "part": part,
    }
    out["normals"] /= np.linalg.norm(out["normals"], axis=2, keepdims=True) + 1e-12
    ev.to_mesh_clear()
    bpy.data.objects.remove(obj)
    return out


def main():
    avatar_fbx, idle_fbx, walk_fbx, out, mid_tris, low_tris = sys.argv[sys.argv.index("--") + 1:]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    avatar, meshes = load(avatar_fbx)
    idle, _ = load(idle_fbx)
    walk, _ = load(walk_fbx)
    mesh = max(meshes, key=tris_of)
    bones = [b for p in PARTS.values() for b in (p[0], p[3])] + ["Bip01 Pelvis", "Bip01 L Toe0", "Bip01 R Toe0"]
    scene = bpy.context.scene
    # the avatar in the idle clip's first frame: each bone's world rotation copied from the clip's skeleton
    for pb in avatar.pose.bones:
        if pb.name in idle.pose.bones:
            c = pb.constraints.new("COPY_ROTATION")
            c.target, c.subtarget = idle, pb.name
            c.owner_space = c.target_space = "WORLD"
    idle_start = int(idle.animation_data.action.frame_range[0]) if idle.animation_data and idle.animation_data.action else 1
    scene.frame_set(idle_start)
    bpy.context.view_layer.update()
    stand = heads(idle, bones)
    toes = (stand["Bip01 L Toe0"] + stand["Bip01 R Toe0"] - stand["Bip01 L Foot"] - stand["Bip01 R Foot"])[:2]
    rot = frame_of(toes)
    posed = heads(avatar, bones)
    # the model frame's origin: the hips over it, the mid level's soles on z = 0
    hip = posed["Bip01 Pelvis"]
    origin = np.array([hip[0], hip[1], 0.0])
    levels = {}
    levels["high"] = level(mesh, avatar, "keep", 0, origin, rot)
    ground = float(levels["high"]["points"][..., 2].min())
    origin[2] = ground
    levels["high"]["points"][..., 2] -= ground
    levels["mid"] = level(mesh, avatar, "decimate", int(mid_tris), origin, rot)
    levels["low"] = level(mesh, avatar, "decimate", int(low_tris), origin, rot)
    pivots = np.array([rot @ (posed[PARTS[p][0]] - origin) for p in PARTS])
    standing = pitches(stand, rot)
    # the walk: one cycle of the clip (its last frame is its first), root motion along the walk
    action = walk.animation_data.action
    f0, f1 = int(action.frame_range[0]), int(action.frame_range[1])
    scene.frame_set(f0)
    start = heads(walk, bones)
    scene.frame_set(f1)
    end = heads(walk, bones)
    travel = end["Bip01 Pelvis"] - start["Bip01 Pelvis"]
    walk_rot = frame_of(travel[:2])
    angles = []
    for f in range(f0, f1):
        scene.frame_set(f)
        now = pitches(heads(walk, bones), walk_rot)
        angles.append([now[p] - standing[p] for p in PARTS])
    # stride for this body: the clip's per cycle, times its hip height over the clip skeleton's
    hip_height = pivots[0][2]
    clip_hip = start["Bip01 L Thigh"][2] - min(start["Bip01 L Toe0"][2], start["Bip01 R Toe0"][2])
    stride = float(np.linalg.norm(travel[:2]) * hip_height / clip_hip)
    np.savez_compressed(
        out,
        parts=np.array(list(PARTS)), parents=np.array([PARTS[p][1] for p in PARTS]), names=np.array(NAMES),
        pivots=pivots, angles=np.array(angles), stride=stride, seconds=(f1 - f0) / scene.render.fps,
        materials=np.array([m.name for m in mesh.data.materials]),
        textures=np.array([";".join(n.image.filepath.replace("\\", "/").split("/")[-1] for n in m.node_tree.nodes
                                     if n.type == "TEX_IMAGE" and n.image) for m in mesh.data.materials]),
        **{f"{lv}_{k}": v for lv, d in levels.items() for k, v in d.items()},
    )
    print("BAKED", out, {lv: len(d["part"]) for lv, d in levels.items()}, "height", round(float(levels["high"]["points"][..., 2].max()), 3),
          "stride", round(stride, 3), "seconds", (f1 - f0) / scene.render.fps)


main()
