"""People who walk: Quaternius' animated low-poly characters (CC0, from Poly Pizza) as traffic looks whose limbs a
sim swings through the character's own Walk clip.

The renderers (usdcam, World Builder) draw rigid bodies posed by the physics, not skinned meshes, so each character is
cut into rigid parts at its hips, knees, shoulders and elbows: the mesh skinned once in the character's standing pose
(its Idle clip's first frame), each triangle given to the part whose bones weigh on it most. Its walk is that clip's
swing of each part about the body's left axis (+Y), relative to its parent part, sampled over one cycle; standing is
0 everywhere. The model's root prim carries it (the traffic engine reads it from the look class):

    custom token[] dimos:walk:parts      the limb parts (child prims of the root, each a rigid mesh in the model frame)
    custom token[] dimos:walk:parents    each part's parent ("torso": the body itself)
    custom point3f[] dimos:walk:pivots   each part's hinge point in the model frame (its axis is +Y)
    custom float[] dimos:walk:angles     frames x parts, radians (one walk cycle, evenly spaced, looping)
    custom float dimos:walk:stride       metres the body covers in one cycle (so a phase rate follows its speed)
    custom float dimos:walk:seconds      the cycle's length at its own pace

The model faces +X, +Z up, its feet on the ground and its hips over the origin; flat colours (displayColor per
material, no textures). Written to <sim_live>/live/library/walker_<name>/ (model.usda, source.glb, meta.json,
check.png: the standing pose and a few walk frames from the side).

usage: python walkers.py <sim_live>    (the dimos venv's python: numpy, pxr, cv2)
"""

import json
import struct
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

# Quaternius "Ultimate Modular Men/Women" characters on Poly Pizza: all CC0, one rig, Walk and Idle clips.
CHARACTERS = {
    "casual": ("kZ3DmIoGip", "90a9e2d4-053f-42f1-99a2-8f5e1180ea7f", "Casual Character", 1.76),
    "business": ("JFrLIKqvCH", "e599abbe-7d73-488c-9d7e-3ead281e705c", "Business Man", 1.80),
    "hoodie": ("gKLBoRsyKe", "bcd66ec5-5e81-4901-a222-47abc875fe2a", "Hoodie Character", 1.74),
    "woman_casual": ("qJ2gsTUBHL", "ba7a1955-ea51-4cb9-a561-188bdef0a6c7", "Animated Woman", 1.64),
    "woman_formal": ("nIItLV9nxS", "46d6db5a-3c9f-4238-8cdf-8eb7194498dc", "Animated Woman", 1.66),
}
# Rigid parts by bone: the bone whose head is the hinge, then every bone that rides on it; the rest is the torso.
PARTS = {
    "upper_leg_l": ("UpperLeg.L", "torso", ()),
    "lower_leg_l": ("LowerLeg.L", "upper_leg_l", ("Foot.L", "PT.L")),
    "upper_leg_r": ("UpperLeg.R", "torso", ()),
    "lower_leg_r": ("LowerLeg.R", "upper_leg_r", ("Foot.R", "PT.R")),
    "upper_arm_l": ("UpperArm.L", "torso", ()),
    "lower_arm_l": ("LowerArm.L", "upper_arm_l", ("Wrist.L", "Hand.L", "Index", "Middle", "Ring", "Pinky", "Thumb")),
    "upper_arm_r": ("UpperArm.R", "torso", ()),
    "lower_arm_r": ("LowerArm.R", "upper_arm_r", ("Wrist.R", "Hand.R", "Index", "Middle", "Ring", "Pinky", "Thumb")),
}
# Where each part's bone ends (the next hinge, or the bone that points the way the part does).
ENDS = {"upper_leg_l": "LowerLeg.L", "lower_leg_l": "Foot.L", "upper_leg_r": "LowerLeg.R", "lower_leg_r": "Foot.R",
        "upper_arm_l": "LowerArm.L", "lower_arm_l": "Wrist.L", "upper_arm_r": "LowerArm.R", "lower_arm_r": "Wrist.R"}
FRAMES = 32
# glTF is +Y up with the character facing +Z (its left +X); the model is +Z up facing +X (its left +Y).
TO_MODEL = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=np.float64)
COMPONENT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


class Gltf:
    def __init__(self, data: bytes):
        length = struct.unpack("<I", data[12:16])[0]
        self.json = json.loads(data[20:20 + length])
        self.bin = data[20 + length + 8:]
        self.nodes = self.json["nodes"]
        self.parent = {c: i for i, n in enumerate(self.nodes) for c in n.get("children", [])}

    def read(self, index: int) -> np.ndarray:
        acc = self.json["accessors"][index]
        view = self.json["bufferViews"][acc["bufferView"]]
        dtype, width = np.dtype(COMPONENT[acc["componentType"]]), WIDTH[acc["type"]]
        start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        stride = view.get("byteStride", dtype.itemsize * width)
        raw = np.frombuffer(self.bin, np.uint8, count=stride * (acc["count"] - 1) + dtype.itemsize * width, offset=start)
        rows = np.lib.stride_tricks.as_strided(raw, (acc["count"], dtype.itemsize * width), (stride, 1))
        out = np.ascontiguousarray(rows).view(dtype).reshape(acc["count"], width).astype(np.float64)
        if acc.get("normalized"):
            out /= np.iinfo(dtype).max
        return out

    def clip(self, suffix: str) -> dict:
        return next(a for a in self.json["animations"] if a["name"].split("|")[-1] == suffix)

    def pose(self, clip: dict | None, t: float) -> np.ndarray:
        """Every node's global 4x4 (glTF frame) with ``clip`` at time ``t``."""
        trs = [[np.array(n.get("translation", [0, 0, 0]), float), np.array(n.get("rotation", [0, 0, 0, 1]), float),
                np.array(n.get("scale", [1, 1, 1]), float)] for n in self.nodes]
        for channel in clip["channels"] if clip else []:
            path = channel["target"]["path"]
            if path not in ("translation", "rotation", "scale"):
                continue
            sampler = clip["samplers"][channel["sampler"]]
            times, values = self.read(sampler["input"])[:, 0], self.read(sampler["output"])
            if sampler.get("interpolation") == "CUBICSPLINE":
                values = values[1::3]
            k = int(np.clip(np.searchsorted(times, t) - 1, 0, len(times) - 2)) if len(times) > 1 else 0
            u = 0.0 if len(times) < 2 else float(np.clip((t - times[k]) / max(times[k + 1] - times[k], 1e-9), 0, 1))
            a, b = values[k], values[min(k + 1, len(values) - 1)]
            if path == "rotation":
                b = b if np.dot(a, b) >= 0 else -b
                v = (1 - u) * a + u * b
                v /= np.linalg.norm(v)
            else:
                v = (1 - u) * a + u * b
            trs[channel["target"]["node"]][("translation", "rotation", "scale").index(path)] = v
        local = [_matrix(*x) for x in trs]
        out = [None] * len(self.nodes)

        def solve(i):
            if out[i] is None:
                out[i] = local[i] if i not in self.parent else solve(self.parent[i]) @ local[i]
            return out[i]

        return np.array([solve(i) for i in range(len(self.nodes))])


def _matrix(t, q, s):
    x, y, z, w = q
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    m = np.eye(4)
    m[:3, :3] = r * s
    m[:3, 3] = t
    return m


def part_of_bone(name: str) -> str:
    for part, (head, _, rides) in PARTS.items():
        side = head[-2:]
        if name == head or (name.endswith(side) and any(name.startswith(r.split(".")[0]) for r in rides)):
            return part
    return "torso"


def skinned(g: Gltf, globals_: np.ndarray):
    """Each primitive of each skinned mesh node posed by ``globals_``: (points, normals, triangles, material, part per vertex)."""
    out = []
    for node in g.nodes:
        if "mesh" not in node or "skin" not in node:
            continue
        skin = g.json["skins"][node["skin"]]
        joints = skin["joints"]
        ibm = g.read(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
        mats = np.array([globals_[j] @ ibm[k] for k, j in enumerate(joints)])
        bone_part = [part_of_bone(g.nodes[j]["name"]) for j in joints]
        for prim in g.json["meshes"][node["mesh"]]["primitives"]:
            a = prim["attributes"]
            p, n = g.read(a["POSITION"]), g.read(a["NORMAL"])
            jj, ww = g.read(a["JOINTS_0"]).astype(int), g.read(a["WEIGHTS_0"])
            ww /= ww.sum(1, keepdims=True)
            m = np.einsum("vk,vkij->vij", ww, mats[jj])
            points = np.einsum("vij,vj->vi", m[:, :3, :3], p) + m[:, :3, 3]
            normals = np.einsum("vij,vj->vi", m[:, :3, :3], n)
            normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
            weight = {}
            for k in range(jj.shape[1]):
                for v in range(len(p)):
                    key = (v, bone_part[jj[v, k]])
                    weight[key] = weight.get(key, 0.0) + ww[v, k]
            names = list(PARTS) + ["torso"]
            score = np.zeros((len(p), len(names)))
            for (v, part), w in weight.items():
                score[v, names.index(part)] += w
            tris = g.read(prim["indices"]).astype(int).reshape(-1, 3)
            out.append((points, normals, tris, prim.get("material", 0), [names[i] for i in score.argmax(1)], score, names))
    return out


def angle(d: np.ndarray) -> float:
    """A segment's pitch about +Y in the model frame: 0 pointing down, positive swung back (-X)."""
    return float(np.arctan2(-d[0], -d[2]))


def bake(name: str, sim_live: Path) -> Path:
    model_id, file_id, title, height = CHARACTERS[name]
    folder = sim_live / "live" / "library" / f"walker_{name}"
    folder.mkdir(parents=True, exist_ok=True)
    source = folder / "source.glb"
    if not source.exists():
        url = f"https://static.poly.pizza/{file_id}.glb"
        source.write_bytes(urllib.request.urlopen(url, timeout=60).read())
    g = Gltf(source.read_bytes())
    index = {n.get("name"): i for i, n in enumerate(g.nodes)}
    idle = g.clip("Idle_Neutral") if any(a["name"].endswith("|Idle_Neutral") for a in g.json["animations"]) else g.clip("Idle")
    walk = g.clip("Walk")
    rest = g.pose(idle, 0.0)
    prims = skinned(g, rest)
    # model frame: rotate, scale to height, feet on the ground, hips over the origin
    every = np.vstack([(TO_MODEL @ p[0].T).T for p in prims])
    scale = height / (every[:, 2].max() - every[:, 2].min())
    hips = TO_MODEL @ rest[index["Hips"]][:3, 3]
    offset = np.array([hips[0], hips[1], every[:, 2].min()])

    def to_model(x):
        return ((TO_MODEL @ np.asarray(x).T).T - offset) * scale

    def head(globals_, bone):
        return to_model(globals_[index[bone]][:3, 3])

    pivots = {p: head(rest, PARTS[p][0]) for p in PARTS}
    # the walk: each part's pitch relative to its parent's, minus the standing pose's
    duration = float(max(g.read(s["input"])[-1, 0] for s in walk["samplers"]))
    times = np.arange(FRAMES) * duration / FRAMES

    def pitches(globals_):
        abs_ = {p: angle(head(globals_, ENDS[p]) - head(globals_, PARTS[p][0])) for p in PARTS}
        return {p: abs_[p] - (abs_[PARTS[p][1]] if PARTS[p][1] != "torso" else 0.0) for p in PARTS}

    standing = pitches(rest)
    angles, feet = [], []
    for t in times:
        pose = g.pose(walk, float(t))
        now = pitches(pose)
        angles.append([now[p] - standing[p] for p in PARTS])
        feet.append([head(pose, "Foot.L") - head(pose, "Hips"), head(pose, "Foot.R") - head(pose, "Hips")])
    angles, feet = np.array(angles), np.array(feet)
    # stride: a planted foot slides back under the hips at the body's speed; the cycle covers speed x duration
    dt = duration / FRAMES
    speeds = []
    for side in (0, 1):
        x, z = feet[:, side, 0], feet[:, side, 2]
        low = z <= z.min() + 0.02 * scale
        vx = (np.roll(x, -1) - np.roll(x, 1)) / (2 * dt)
        speeds += list(-vx[low & np.roll(low, 1) & np.roll(low, -1)])
    speed = float(np.median(speeds))
    stride = speed * duration
    # geometry per part and material, in the model frame
    materials = g.json["materials"]
    meshes = {}
    for points, normals, tris, material, owner, score, names in prims:
        pts, nrm = to_model(points), (TO_MODEL @ normals.T).T
        tri_score = score[tris].sum(1)
        tri_part = np.array(names)[tri_score.argmax(1)]
        for part in set(tri_part):
            keep = tris[tri_part == part]
            used, remap = np.unique(keep, return_inverse=True)
            meshes.setdefault(part, []).append((pts[used], nrm[used], remap.reshape(-1, 3), material))
    write_usd(folder / "model.usda", meshes, materials, pivots, angles, stride, duration, title)
    meta = {"kind": "person", "level": "low", "source": f"Poly Pizza: {title} (Quaternius)",
            "url": f"https://poly.pizza/m/{model_id}", "file": f"https://static.poly.pizza/{file_id}.glb",
            "license": "CC0-1.0", "author": "Quaternius", "size_m": list(np.round(np.ptp(np.vstack([m[0] for ms in meshes.values() for m in ms]), 0), 3)),
            "walk": {"clip": walk["name"], "frames": FRAMES, "cycle_s": round(duration, 3), "stride_m": round(stride, 3),
                     "speed_mps": round(speed, 3), "parts": list(PARTS)},
            "tris": int(sum(len(m[2]) for ms in meshes.values() for m in ms)),
            "note": "rigid parts cut from the skinned mesh in its Idle pose; walk = Walk clip's per-part pitch (walkers.py)"}
    (folder / "meta.json").write_text(json.dumps(meta, indent=1))
    check(folder / "check.png", meshes, pivots, angles)
    print(f"walker_{name}: {meta['tris']} tris, {meta['size_m']} m, cycle {duration:.2f} s, stride {stride:.2f} m ({speed:.2f} m/s), "
          f"swing hips {np.degrees(np.ptp(angles[:, 0])):.0f} deg knees {np.degrees(np.ptp(angles[:, 1])):.0f} arms {np.degrees(np.ptp(angles[:, 4])):.0f}")
    return folder


def _floats(a) -> str:
    return ", ".join(f"{v:.5g}" for v in np.asarray(a).ravel())


def _vecs(a) -> str:
    return ", ".join(f"({x:.5g}, {y:.5g}, {z:.5g})" for x, y, z in np.asarray(a))


def write_usd(path, meshes, materials, pivots, angles, stride, seconds, title):
    parts = list(PARTS)
    lines = ["#usda 1.0", "(", '    defaultPrim = "model"', "    metersPerUnit = 1", '    upAxis = "Z"',
             f'    doc = "{title} (Quaternius, CC0) in rigid parts with its walk cycle (recording2sim_traffic walkers.py)"', ")", "",
             'def Xform "model" (', '    kind = "component"', ")", "{",
             f"    custom token[] dimos:walk:parts = [{', '.join(json.dumps(p) for p in parts)}]",
             f"    custom token[] dimos:walk:parents = [{', '.join(json.dumps(PARTS[p][1]) for p in parts)}]",
             f"    custom point3f[] dimos:walk:pivots = [{_vecs([pivots[p] for p in parts])}]",
             f"    custom float[] dimos:walk:angles = [{_floats(angles)}]",
             f"    custom float dimos:walk:stride = {stride:.4f}",
             f"    custom float dimos:walk:seconds = {seconds:.4f}"]
    for part in ["torso"] + parts:
        lines += [f'    def Xform "{part}"', "    {"]
        for k, (pts, nrm, tris, material) in enumerate(meshes.get(part, [])):
            color = materials[material].get("pbrMetallicRoughness", {}).get("baseColorFactor", [0.5, 0.5, 0.5, 1])[:3]
            lines += [f'        def Mesh "{_name(materials[material].get("name", "m"))}_{k}"', "        {",
                      f"            int[] faceVertexCounts = [{', '.join(['3'] * len(tris))}]",
                      f"            int[] faceVertexIndices = [{', '.join(str(i) for i in tris.ravel())}]",
                      f"            point3f[] points = [{_vecs(pts)}]",
                      f'            normal3f[] normals = [{_vecs(nrm)}] (', '                interpolation = "vertex"', "            )",
                      f'            color3f[] primvars:displayColor = [({color[0]:.4f}, {color[1]:.4f}, {color[2]:.4f})] (',
                      '                interpolation = "constant"', "            )",
                      '            uniform token subdivisionScheme = "none"', "        }"]
        lines += ["    }"]
    lines += ["}", ""]
    Path(path).write_text("\n".join(lines))


def _name(s: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in s) or "m"


def posed(meshes, pivots, angles_row):
    """Each part's points with the walk row applied (for the check image)."""
    parts = list(PARTS)
    world = {"torso": np.eye(4)}
    for k, p in enumerate(parts):
        a = angles_row[k] if angles_row is not None else 0.0
        c, s = np.cos(a), np.sin(a)
        r = np.eye(4)
        r[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
        t, ti = np.eye(4), np.eye(4)
        t[:3, 3], ti[:3, 3] = pivots[p], -pivots[p]
        world[p] = world[PARTS[p][1]] @ t @ r @ ti
    out = []
    for part, ms in meshes.items():
        for pts, _, tris, _ in ms:
            out.append(((world[part][:3, :3] @ pts.T).T + world[part][:3, 3], tris))
    return out


def check(path, meshes, pivots, angles):
    """The standing pose and 6 walk frames, from the side (x right, z up)."""
    rows = [None] + [angles[i] for i in range(0, FRAMES, FRAMES // 6)]
    w, h, s = 200, 400, 200
    img = np.full((h, w * len(rows), 3), 255, np.uint8)
    for k, row in enumerate(rows):
        for pts, tris in posed(meshes, pivots, row):
            px = np.stack([w * k + w / 2 + pts[:, 0] * s, h - 20 - pts[:, 2] * s], 1).astype(np.int32)
            for tri in tris:
                cv2.polylines(img, [px[tri]], True, (90, 90, 90), 1)
    cv2.imwrite(str(path), img)


if __name__ == "__main__":
    for key in CHARACTERS:
        bake(key, Path(sys.argv[1]))
