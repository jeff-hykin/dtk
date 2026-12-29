"""Each detected facade (detect/facades.json) as a modelled wall: a slab whose street face sits where the map's wall
points are, with one convex hull per piece for collision. Its look: a generic PBR material (materials.py: brick,
concrete, stucco, roll-up steel) chosen per facade by looking at its photos (<out>/facade_materials.json, written by
hand from facade_cards.py's sheets), tinted toward its photographed color and tiled at real scale, plus glass panes
where the lidar went through the wall (enclosed gaps in its points: windows, the upper floors the camera never saw
included) and dark openings at street level. A facade with no decision gets brick or concrete by its color, marked
"auto". --photo paints it instead from the camera-colored voxels (then facade_photo.py repaints what keyframes saw):
the old look, blurry and overfit (street-light casts, parked cars and people smeared in).
Writes <out>/facades/f<id>.{usda,glb}, shared textures, and index.json.

usage: python facade_model.py <sim_build> <out> [--only f001 ...] [--photo]
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage
import sys
import trimesh

sys.path.insert(0, str(Path(__file__).parent))
from facade_pieces import pieces  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("sim_build", type=Path)
parser.add_argument("out", type=Path)
parser.add_argument("--texel", type=float, default=0.05, help="wall photo resolution (m per pixel)")
parser.add_argument("--band", type=float, default=0.5, help="wall points lie within this many m of the plane")
parser.add_argument("--only", nargs="*", help="facade ids (e.g. f001) to rebuild; the others keep their files")
parser.add_argument("--thickness", type=float, default=0.4, help="slab depth behind the street face (m)")
parser.add_argument("--photo", action="store_true", help="paint from the photos instead of materials (old look)")
args = parser.parse_args()
from materials import gltf_material, lod_variants, material, tinted_look  # noqa: E402

decisions_path = args.out / "facade_materials.json"
decisions = json.loads(decisions_path.read_text())["facades"] if decisions_path.exists() else {}

out = args.out / "facades"
out.mkdir(parents=True, exist_ok=True)
facades = json.loads((args.sim_build / "detect" / "facades.json").read_text())["facades"]
# walls coverage.py found the facade finder missed (residual_models.py)
# facades build_objects.py found to be a vehicle's flat side (a box truck's), not a building
skip_path = args.out / "facades_skip.json"
skip = json.loads(skip_path.read_text()) if skip_path.exists() else {}
for name in skip:
    for old in out.glob(f"{name}.*"):
        old.unlink()
extra_path = args.out / "facades_extra.json"
if extra_path.exists():
    facades += json.loads(extra_path.read_text())["facades"]
# build_objects.py lists facades whose street level is open (m above the slab's bottom): parking, docks, arcades
open_path = args.out / "facades_open.json"
open_floor = json.loads(open_path.read_text()) if open_path.exists() else {}
# dock.py opens the walls along a ceiling over an open ground floor (an arcade, a covered dock), up to its beam
dock_path = args.out / "dock" / "docks.json"
if dock_path.exists():
    dock_data = json.loads(dock_path.read_text())
    for key in ("open", "doorway_spans"):  # arcades under a ceiling; doorways (doors, a recess at a flight's top)
        for k, spans in dock_data.get(key, {}).items():
            open_floor[k] = open_floor.get(k, []) + spans
c = np.load(args.sim_build / "colored_voxels.npz")
xyz, rgb = c["xyz"].astype(np.float64), c["rgb"]
lidar = np.load(args.sim_build / "map_points.npz")["xyz"].astype(np.float64)
grid = 2.0


def grid_index(pts):
    cell_of = np.floor(pts[:, :2] / grid).astype(np.int64)
    order = np.lexsort((cell_of[:, 1], cell_of[:, 0]))
    return order, cell_of[order]


colored_index, lidar_index = grid_index(xyz), grid_index(lidar)


def points_near(p0, p1, pad, which=None):
    """Indices of points (colored voxels, or the index given) in the xy box around segment p0-p1 (padded)."""
    order, keys = which or colored_index
    lo = np.floor((np.minimum(p0, p1) - pad) / grid).astype(int)
    hi = np.floor((np.maximum(p0, p1) + pad) / grid).astype(int)
    found = []
    for gx in range(lo[0], hi[0] + 1):
        a = np.searchsorted(keys[:, 0], gx, "left")
        b = np.searchsorted(keys[:, 0], gx, "right")
        sub = keys[a:b, 1]
        s = np.searchsorted(sub, lo[1], "left")
        e = np.searchsorted(sub, hi[1], "right")
        found.append(order[a + s : a + e])
    return np.concatenate(found) if found else np.zeros(0, int)


MESH = """        def Mesh "{name}" (
            {schemas}
        )
        {{
            int[] faceVertexCounts = [{counts}]
            int[] faceVertexIndices = [{indices}]
            point3f[] points = [{points}]
{extra}        }}
"""
fmt = lambda p: f"({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f})"
def auto_decision(rgb):
    r, g, b = rgb
    if r - g > 15 and r - b > 25:
        return {"material": "brick", "reason": "auto: no decision; reddish photographed color"}
    return {"material": "concrete", "reason": "auto: no decision; not reddish"}


def window_rects(glass, w, h, spans):
    """Glass gaps as panes: each enclosed gap in the lidar points -> its bounding box (texel units), unless it is
    ragged (fills under a third of its box) or tiny; gaps inside an opened stretch are not glass but air."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(glass.astype(np.uint8), connectivity=8)
    rects = []
    for k in range(1, n):
        x, y, bw, bh, area = stats[k]
        if bw * args.texel < 0.3 or bh * args.texel < 0.3 or area < 0.33 * bw * bh:
            continue
        rects.append((x, y, x + bw, y + bh))
    return rects


def add_box(geometry, tile, c0, c1, z0, z1, front0, along, normal, bottom, flip):
    """One wall box (street face c0..c1 along the wall, z0..z1, --thickness deep) into geometry (verts, st, tris), st in
    texture repeats: along the wall and up from its foot on the street face, by their own extent on the others."""
    g_verts, g_uvs, g_tris = geometry
    tw, th = tile
    a0, a1 = front0 + along * c0, front0 + along * c1
    b0, b1 = a0 - normal * args.thickness, a1 - normal * args.thickness
    corners = [(*a0, z0), (*a1, z0), (*a1, z1), (*a0, z1), (*b0, z0), (*b1, z0), (*b1, z1), (*b0, z1)]
    sz = lambda s_, z_: (s_ / tw, (z_ - bottom) / th)
    d = args.thickness
    face_uv = [
        [sz(c0, z0), sz(c1, z0), sz(c1, z1), sz(c0, z1)],
        [sz(c1, z0), sz(c0, z0), sz(c0, z1), sz(c1, z1)],
        [sz(0, z0), sz(d, z0), sz(d, z1), sz(0, z1)],
        [sz(0, z0), sz(d, z0), sz(d, z1), sz(0, z1)],
        [(c0 / tw, 0), (c1 / tw, 0), (c1 / tw, d / th), (c0 / tw, d / th)],
        [(c0 / tw, 0), (c1 / tw, 0), (c1 / tw, d / th), (c0 / tw, d / th)],
    ]
    quads = [(0, 1, 2, 3), (5, 4, 7, 6), (4, 0, 3, 7), (1, 5, 6, 2), (3, 2, 6, 7), (4, 5, 1, 0)]
    for qi, q in enumerate(quads):
        order = list(range(4))[::-1] if flip else list(range(4))
        base = len(g_verts)
        for o in order:
            g_verts.append(corners[q[o]])
            g_uvs.append(face_uv[qi][o])
        g_tris += [(base, base + 1, base + 2), (base, base + 2, base + 3)]


def build_material_facade(f, name, p0, p1, normal, along, length, bottom, top, offset, glass, wall_rgb, seen):
    h, w = glass.shape
    decision = decisions.get(name) or auto_decision(wall_rgb)
    mat = material(decision["material"])
    tint = decision.get("tint") or [float(x) for x in wall_rgb]
    tw, th = mat["tile_m"]
    for old in out.glob(f"{name}.png"):
        old.unlink()  # the photo texture of the old look; facade_photo.py skips material facades
    front0, front1 = p0 + normal * offset, p1 + normal * offset
    spans = open_floor.get(name, [])
    flip = along[1] * normal[0] - along[0] * normal[1] < 0
    # the wall's looks: its material, and "parts" (stretches [s0, s1] in m from front0 with their own material and
    # tint, e.g. a shutter at one end of a long wall); each look is its own mesh and material
    looks = {"wall": (mat, tint)}
    part_at, part_tops = [], []
    for k, part in enumerate(decision.get("parts", [])):
        looks[f"part{k}"] = (material(part["material"]), part.get("tint") or tint)
        part_at.append((part["s"][0], part["s"][1], f"part{k}"))
        part_tops.append(part.get("top"))
    geometry = {key: ([], [], []) for key in looks}
    hulls = []
    for s0, s1, opened in pieces(length, spans):
        a0, a1 = front0 + along * s0, front0 + along * s1
        b0, b1 = a0 - normal * args.thickness, a1 - normal * args.thickness
        z0 = bottom + opened
        corners = [(*a0, z0), (*a1, z0), (*a1, top), (*a0, top), (*b0, z0), (*b1, z0), (*b1, top), (*b0, top)]
        quads = [(0, 1, 2, 3), (5, 4, 7, 6), (4, 0, 3, 7), (1, 5, 6, 2), (3, 2, 6, 7), (4, 5, 1, 0)]
        hq = [qq[::-1] for qq in quads] if flip else quads
        hulls.append(MESH.format(name=f"h{len(hulls)}", schemas='apiSchemas = ["PhysicsCollisionAPI", "MjcCollisionAPI"]',
                                 counts=", ".join(["4"] * 6), indices=", ".join(str(v) for qq in hq for v in qq),
                                 points=", ".join(map(fmt, corners)),
                                 extra="            color3f[] primvars:displayColor = [(0.5, 0.5, 0.5)]\n            float[] primvars:displayOpacity = [0]\n"))
        # visual: the piece cut where a part starts or ends, each stretch a box in its look
        cuts = sorted({s0, s1, *[c for p0_, p1_, _ in part_at for c in (p0_, p1_) if s0 < c < s1]})
        for c0, c1 in zip(cuts[:-1], cuts[1:]):
            key = next((k for p0_, p1_, k in part_at if p0_ <= (c0 + c1) / 2 < p1_), "wall")
            # a part with a "top" (m above the wall's foot: a door) covers the stretch only up to it
            part_top = next((pt_ for (p0_, p1_, k), pt_ in zip(part_at, part_tops) if k == key), None)
            boxes = [(key, z0, top)] if part_top is None or bottom + part_top >= top else [(key, z0, bottom + part_top), ("wall", bottom + part_top, top)]
            for key, bz0, bz1 in boxes:
                add_box(geometry[key], looks[key][0]["tile_m"], c0, c1, bz0, bz1, front0, along, normal, bottom, flip)

    # panes: 2 cm proud of the street face; at the wall's foot (within 0.6 m of it) a gap is a doorway or a dark opening
    # unless the decision says the street level is glass
    panes = {"glass": [], "opening": []}
    lod_bindings = []
    for x0, y0, x1, y1 in window_rects(glass, w, h, spans):
        sa, sb = x0 * args.texel, x1 * args.texel
        zt, zb = top - y0 * args.texel, top - y1 * args.texel
        if any(a < (sa + sb) / 2 < b and zb < bottom + hgt for a, b, hgt in spans):
            continue  # already open air
        at_foot = zb - bottom < 0.6
        kind = "glass" if not at_foot or decision.get("ground_floor") == "glass" else "opening"
        panes[kind].append((sa, sb, max(zb, bottom), zt))
    extra_meshes, extra_mats, glb_parts = [], [], []
    for kind, rects in panes.items():
        if not rects:
            continue
        pm = material(kind)
        pw, ph = pm["tile_m"]
        pv, pu, pt = [], [], []
        for sa, sb, zb, zt in rects:
            # a thin closed box (MuJoCo will not compile a flat mesh), its street face 2 cm proud of the wall
            c0, c1 = front0 + along * sa, front0 + along * sb
            corners = [(*(c0 + normal * 0.02), zb), (*(c1 + normal * 0.02), zb), (*(c1 + normal * 0.02), zt), (*(c0 + normal * 0.02), zt),
                       (*(c0 - normal * 0.01), zb), (*(c1 - normal * 0.01), zb), (*(c1 - normal * 0.01), zt), (*(c0 - normal * 0.01), zt)]
            # panes of ~pw m: st scaled so whole panes fit the gap
            nu, nv = max(1, round((sb - sa) / pw)), max(1, round((zt - zb) / ph))
            qu = [(0, 0), (nu, 0), (nu, nv), (0, nv)]
            for q in [(0, 1, 2, 3), (5, 4, 7, 6), (4, 0, 3, 7), (1, 5, 6, 2), (3, 2, 6, 7), (4, 5, 1, 0)]:
                order = [3, 2, 1, 0] if flip else [0, 1, 2, 3]
                base = len(pv)
                for o in order:
                    pv.append(corners[q[o]])
                    pu.append(qu[o])
                pt += [(base, base + 1, base + 2), (base, base + 2, base + 3)]
        pv, pu, pt = np.array(pv), np.array(pu, float), np.array(pt)
        extra_meshes.append(MESH.format(name=kind, schemas='prepend apiSchemas = ["MaterialBindingAPI"]', counts=", ".join(["3"] * len(pt)),
                                        indices=", ".join(map(str, pt.ravel())), points=", ".join(map(fmt, pv)),
                                        extra=(f"            texCoord2f[] primvars:st = [{', '.join(f'({u:.4f}, {v:.4f})' for u, v in pu)}] (interpolation = \"vertex\")\n"
                                               "            int mjc:contype = 0\n            int mjc:conaffinity = 0\n")))
        extra_mats.append(tinted_look(f"/{name}/Looks", kind, pm["name"], beside=out)[0])
        lod_bindings.append((f"visuals/{kind}", f"/{name}/Looks/{kind}", f"/{name}/Looks/{kind}_flat"))
        glb_parts.append((kind, pv, pt, pu, gltf_material(pm, out, roughness=pm.get("roughness_value"))))
    wall_meshes, wall_mats, wall_glb, tints = [], [], [], {}
    for key, (m_, t_) in looks.items():
        verts, uvs, tris = (np.array(x) for x in geometry[key])
        if not len(tris):
            continue
        target = [round(x) for x in np.array(m_["mean_rgb"]) + (np.array(t_) - np.array(m_["mean_rgb"])) * 0.7]
        tints[key] = target
        wall_meshes.append(MESH.format(name=key, schemas='prepend apiSchemas = ["MaterialBindingAPI"]', counts=", ".join(["3"] * len(tris)),
                           indices=", ".join(map(str, tris.ravel())), points=", ".join(map(fmt, verts)),
                           extra=(f"            texCoord2f[] primvars:st = [{', '.join(f'({u:.4f}, {v:.4f})' for u, v in uvs)}] (interpolation = \"vertex\")\n"
                                  f"            color3f[] primvars:displayColor = [({target[0] / 255:.3f}, {target[1] / 255:.3f}, {target[2] / 255:.3f})]\n"
                                  "            int mjc:contype = 0\n            int mjc:conaffinity = 0\n")))
        wall_mats.append(tinted_look(f"/{name}/Looks", key, m_["name"], t_, beside=out)[0])
        lod_bindings.append((f"visuals/{key}", f"/{name}/Looks/{key}", f"/{name}/Looks/{key}_flat"))
        wall_glb.append((key, verts, tris, uvs, gltf_material(m_, out, t_)))
    target = tints.get("wall", next(iter(tints.values())))
    wall = "".join(wall_meshes)
    lod_meta, lod_block = lod_variants(f"/{name}", lod_bindings)
    usd = f"""#usda 1.0
(
    defaultPrim = "{name}"
    doc = "Facade {f['id']}: {length:.1f} m long, {top - bottom:.1f} m tall wall of {decision['material']} ({mat.get('source', '')}, tinted toward its photographed color), {len(panes['glass'])} glass panes where the lidar went through it"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "{name}" (
{lod_meta})
{{
{lod_block}
    def Scope "visuals"
    {{
{wall}{"".join(extra_meshes)}    }}

    def Scope "collision"
    {{
{"".join(hulls)}    }}

    def Scope "Looks"
    {{
{"".join(wall_mats)}{"".join(extra_mats)}    }}
}}
"""
    (out / f"{name}.usda").write_text(usd)
    scene = trimesh.Scene()
    for key, verts, tris, uvs, pbr in wall_glb:
        scene.add_geometry(trimesh.Trimesh(verts, tris, visual=trimesh.visual.TextureVisuals(uv=uvs, material=pbr), process=False), node_name=key, geom_name=key)
    for kind, pv, pt, pu, pbr in glb_parts:
        scene.add_geometry(trimesh.Trimesh(pv, pt, visual=trimesh.visual.TextureVisuals(uv=pu, material=pbr), process=False), node_name=kind, geom_name=kind)
    scene.export(out / f"{name}.glb")
    print(f"{name}: {length:5.1f} x {top - bottom:4.1f} m, {decision['material']} tint {target}, {len(panes['glass'])} panes, {len(panes['opening'])} openings")
    return {"id": name, "facade": f["id"], "length": length, "bottom": bottom, "top": top, "offset": offset,
            "seen": float(seen.mean()), "look": "material", "material": decision["material"], "tint": target,
            "decided": name in decisions, "parts": [{"s": [p0_, p1_], "top": pt_, "material": looks[k][0]["name"], "tint": tints.get(k)} for (p0_, p1_, k), pt_ in zip(part_at, part_tops)], "panes": len(panes["glass"]), "openings": len(panes["opening"]),
            "box": {"front0": front0.tolist(), "front1": front1.tolist(), "normal": normal.tolist(), "thickness": args.thickness},
            "open": spans}


old_index = {e["id"]: e for e in json.loads((out / "index.json").read_text())} if args.only and (out / "index.json").exists() else {}
index = []
for f in facades:
    if f"f{f['id']:03d}" in skip:
        continue
    if args.only and f"f{f['id']:03d}" not in args.only:
        if f"f{f['id']:03d}" in old_index:
            index.append(old_index[f"f{f['id']:03d}"])
        continue
    p0, p1 = np.array(f["p0"], float), np.array(f["p1"], float)
    normal = np.array(f["normal"], float)
    along = (p1 - p0) / np.linalg.norm(p1 - p0)
    length = float(np.linalg.norm(p1 - p0))
    bottom, top = f["bottom_z"] - 0.3, f["top_z"]
    near = points_near(p0, p1, args.band + 0.5)
    rel = xyz[near, :2] - p0
    s = rel @ along
    d = rel @ normal
    keep = (s > -0.2) & (s < length + 0.2) & (np.abs(d) < args.band) & (xyz[near, 2] > bottom) & (xyz[near, 2] < top + 0.5)
    # the street face goes where the wall points are (their median offset), unless there are too few
    offset = float(np.median(d[keep])) if keep.sum() > 50 else 0.0
    w, h = max(2, int(np.ceil(length / args.texel))), max(2, int(np.ceil((top - bottom) / args.texel)))
    col = np.clip((s[keep] / args.texel).astype(int), 0, w - 1)
    row = np.clip(((top - xyz[near, 2][keep]) / args.texel).astype(int), 0, h - 1)
    sums = np.zeros((h * w, 3))
    np.add.at(sums, row * w + col, rgb[near][keep].astype(np.float64))
    counts = np.bincount(row * w + col, minlength=h * w).astype(np.float64)
    # splat each voxel over about its own size (normalized blur), so the sparse voxel lattice leaves no pattern
    splat = 0.12 / args.texel
    counts = cv2.GaussianBlur(counts.reshape(h, w).astype(np.float32), (0, 0), splat)
    sums = np.stack([cv2.GaussianBlur(sums[:, ch].reshape(h, w).astype(np.float32), (0, 0), splat) for ch in range(3)], -1)
    seen = counts > 0.05
    colored = np.zeros((h, w, 3))
    colored[seen] = sums[seen] / counts[seen, None]
    # wall color: what the camera saw on the highest stretch of wall it saw (storefronts sit lower)
    seen_rows = np.nonzero(seen.any(1))[0]
    if len(seen_rows):
        upper = seen[: seen_rows[0] + max(4, (seen_rows[-1] - seen_rows[0]) // 3)]
        wall_rgb = np.median(colored[: len(upper)][upper], axis=0)
    else:
        wall_rgb = np.array(f["rgb_median"] or [128, 124, 116], float)
    # windows: glass lets the lidar through, so enclosed gaps in the wall's lidar points are painted as dark glass
    lnear = points_near(p0, p1, args.band + 0.5, lidar_index)
    lrel = lidar[lnear, :2] - p0
    ls, ld, lz = lrel @ along, lrel @ normal, lidar[lnear, 2]
    lkeep = (ls > 0) & (ls < length) & (np.abs(ld - offset) < args.band) & (lz > bottom) & (lz < top)
    lcol = np.clip((ls[lkeep] / args.texel).astype(int), 0, w - 1)
    lrow = np.clip(((top - lz[lkeep]) / args.texel).astype(int), 0, h - 1)
    density = np.bincount(lrow * w + lcol, minlength=h * w).reshape(h, w).astype(np.float32)
    density = cv2.GaussianBlur(density, (0, 0), 0.1 / args.texel)
    solid = density > 0.25 * np.median(density[density > 0]) if (density > 0).any() else np.ones((h, w), bool)
    solid = cv2.morphologyEx(solid.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    glass = ndimage.binary_fill_holes(solid) & ~solid
    if args.photo:
        glass &= ~seen  # where the camera saw it, the photo says what it is
    name = f"f{f['id']:03d}"
    if not args.photo:
        entry = build_material_facade(f, name, p0, p1, normal, along, length, bottom, top, offset, glass, wall_rgb, seen)
        index.append(entry)
        continue
    rng = np.random.default_rng(f["id"])
    grain = cv2.GaussianBlur(rng.normal(0, 5, (h, w)).astype(np.float32), (0, 0), 1.0)[..., None]
    photo = np.broadcast_to(wall_rgb, (h, w, 3)) + grain
    glass_soft = cv2.GaussianBlur(glass.astype(np.float32), (0, 0), 0.7)[..., None]
    photo = photo * (1 - glass_soft) + np.array([38, 42, 52]) * glass_soft
    edge = cv2.GaussianBlur(seen.astype(np.float32), (0, 0), 1.5)[..., None]
    photo = colored * edge + photo * (1 - edge)
    median = wall_rgb
    image = photo.clip(0, 255).astype(np.uint8)
    name = f"f{f['id']:03d}"
    cv2.imwrite(str(out / f"{name}.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))

    # slabs: street face at the wall, back face --thickness behind it; one per wall piece, so a stretch whose street
    # level is open (build_objects.py's facades_open.json) starts above the opening
    front0, front1 = p0 + normal * offset, p1 + normal * offset
    spans = open_floor.get(f"f{f['id']:03d}", [])
    # faces wind outward: the street face's winding normal is along x up, so when the wall line runs the other way
    # (that normal pointing into the building), every face is reversed; the photo's mapping is by position, so it stays
    flip = along[1] * normal[0] - along[0] * normal[1] < 0
    verts, uvs, tris, hulls = [], [], [], []
    for s0, s1, opened in pieces(length, spans):
        a0, a1 = front0 + along * s0, front0 + along * s1
        b0, b1 = a0 - normal * args.thickness, a1 - normal * args.thickness
        z0 = bottom + opened
        corners = [(*a0, z0), (*a1, z0), (*a1, top), (*a0, top), (*b0, z0), (*b1, z0), (*b1, top), (*b0, top)]
        # street face textured (its part of the photo); the other faces take the wall's color (one texel of it)
        corner_uv = [(s0 / length, (z0 - bottom) / (top - bottom)), (s1 / length, (z0 - bottom) / (top - bottom)), (s1 / length, 1.0), (s0 / length, 1.0)]
        quads = [(0, 1, 2, 3), (5, 4, 7, 6), (4, 0, 3, 7), (1, 5, 6, 2), (3, 2, 6, 7), (4, 5, 1, 0)]
        if flip:
            quads = [q[::-1] for q in quads]
        for qi, q in enumerate(quads):
            base = len(verts)
            for v in q:
                verts.append(corners[v])
                uvs.append(corner_uv[v] if qi == 0 else (0.5, 0.5))
            tris += [(base, base + 1, base + 2), (base, base + 2, base + 3)]
        hulls.append(
            MESH.format(
                name=f"h{len(hulls)}",
                schemas='apiSchemas = ["PhysicsCollisionAPI", "MjcCollisionAPI"]',
                counts=", ".join(["4"] * 6),
                indices=", ".join(str(v) for q in quads for v in q),
                points=", ".join(map(fmt, corners)),
                extra="            color3f[] primvars:displayColor = [(0.5, 0.5, 0.5)]\n            float[] primvars:displayOpacity = [0]\n",
            )
        )
    verts, uvs, tris = np.array(verts), np.array(uvs), np.array(tris)
    visual = MESH.format(
        name="wall",
        schemas='prepend apiSchemas = ["MaterialBindingAPI"]',
        counts=", ".join(["3"] * len(tris)),
        indices=", ".join(map(str, tris.ravel())),
        points=", ".join(map(fmt, verts)),
        extra=(
            f"            texCoord2f[] primvars:st = [{', '.join(f'({u:.5f}, {v:.5f})' for u, v in uvs)}] (interpolation = \"vertex\")\n"
            f"            color3f[] primvars:displayColor = [({median[0] / 255:.3f}, {median[1] / 255:.3f}, {median[2] / 255:.3f})]\n"
            f"            rel material:binding = </{name}/Looks/photo>\n"
            "            int mjc:contype = 0\n            int mjc:conaffinity = 0\n"
        ),
    )
    hull = "".join(hulls)
    usd = f"""#usda 1.0
(
    defaultPrim = "{name}"
    doc = "Facade {f['id']}: {length:.1f} m long, {top - bottom:.1f} m tall wall, its street face painted from the camera-colored map ({seen.mean():.0%} seen)"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "{name}"
{{
    def Scope "visuals"
    {{
{visual}    }}

    def Scope "collision"
    {{
{hull}    }}

    def Scope "Looks"
    {{
        def Material "photo"
        {{
            token outputs:surface.connect = </{name}/Looks/photo/surface.outputs:surface>
            def Shader "surface"
            {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor.connect = </{name}/Looks/photo/image.outputs:rgb>
                float inputs:roughness = 0.85
                token outputs:surface
            }}
            def Shader "image"
            {{
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @{name}.png@
                float2 inputs:st.connect = </{name}/Looks/photo/uv.outputs:result>
                float3 outputs:rgb
            }}
            def Shader "uv"
            {{
                uniform token info:id = "UsdPrimvarReader_float2"
                string inputs:varname = "st"
                float2 outputs:result
            }}
        }}
    }}
}}
"""
    (out / f"{name}.usda").write_text(usd)
    from PIL import Image

    material = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray(image), roughnessFactor=0.85, metallicFactor=0.0)
    mesh = trimesh.Trimesh(verts, tris, visual=trimesh.visual.TextureVisuals(uv=uvs, material=material), process=False)
    mesh.export(out / f"{name}.glb")
    index.append(
        {
            "id": name,
            "facade": f["id"],
            "length": length,
            "bottom": bottom,
            "top": top,
            "offset": offset,
            "seen": float(seen.mean()),
            "box": {"front0": front0.tolist(), "front1": front1.tolist(), "normal": normal.tolist(), "thickness": args.thickness},
            "open": spans,
            "look": "photo",
        }
    )
    print(f"{name}: {length:5.1f} x {top - bottom:4.1f} m, {keep.sum():7,} points, offset {offset:+.2f} m, {seen.mean():.0%} seen")
(out / "index.json").write_text(json.dumps(index, indent=1))
# textures no facade names any more (an old tint, the old photo look) would only be copied into every scene
import re  # noqa: E402

named = {m for u in out.glob("*.usda") for m in re.findall(r"@([^@]+\.png)@", u.read_text())}
stale = [t for t in out.glob("*.png") if t.name not in named]
for t in stale:
    t.unlink()
print(f"wrote {len(index)} facades to {out} ({len(stale)} unused textures removed)")
