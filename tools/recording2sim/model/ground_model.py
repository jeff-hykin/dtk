"""The ground as one modelled surface: a terrain mesh over stage A's 0.25 m height grid, split at curbs (a step over
--curb m between cells becomes a vertical face), plus convex collision slabs. Its look: generic PBR materials
(materials.py: asphalt on road cells, scored concrete on sidewalk cells, smooth concrete on curb and edge faces), tiled
at real scale with the texture's axes along the streets; road/sidewalk come from <out>/ground/labels.npz
(ground_labels.py) when present, else stage A's color labels. --photo paints it instead with a top-down photo made
from the colored voxels (the old look: blurry, with every street-light cast and car smear in it).
Writes <out>/ground/{ground.usda, ground.glb, textures, meta.json}.

usage: python ground_model.py <sim_build> <out> [--photo]
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage
import trimesh

parser = argparse.ArgumentParser()
parser.add_argument("sim_build", type=Path)
parser.add_argument("out", type=Path)
parser.add_argument("--curb", type=float, default=0.06, help="height step (m) between cells that is a curb face")
parser.add_argument("--skirt", type=float, default=0.3, help="how far (m) edge faces reach down")
parser.add_argument("--texel", type=float, default=0.1, help="ground photo resolution (m per pixel)")
parser.add_argument("--fill-sigma", type=float, default=3.0, help="m over which unseen ground takes nearby seen color")
parser.add_argument("--tile", type=int, default=4, help="collision slab size in cells")
parser.add_argument("--photo", action="store_true", help="paint with the top-down photo instead of materials")
parser.add_argument("--extend", type=float, default=40.0, help="m the visual road reaches past the ground the lidar saw (no collision there)")
args = parser.parse_args()
import sys  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from materials import gltf_material, lod_variants, material, tinted_look  # noqa: E402

out = args.out / "ground"
out.mkdir(parents=True, exist_ok=True)
from scipy.spatial import cKDTree  # noqa: E402


def curb_runs() -> list:
    """ground_labels.py's curb lines (curbs.json), each run's points lightly smoothed ([1, 2, 1]): rows of x, y, top z,
    bottom z, inward x, inward y, paint. The terrain cut and the curb models use these same lines."""
    path = out / "curbs.json"
    if args.photo or not path.exists():
        return []
    runs = []
    for run in json.loads(path.read_text())["curbs"]:
        run = np.array(run, float)
        if len(run) >= 5:
            run[1:-1, :2] = (run[:-2, :2] + 2 * run[1:-1, :2] + run[2:, :2]) / 4
        runs.append(run)
    return runs

for old in [*out.glob("*.png"), *out.glob("ground.*")]:
    if old.name != "labels.png":
        old.unlink()
g = np.load(args.sim_build / "ground.npz")
height, labels, cell, origin = g["height"], g["labels"], float(g["cell"]), g["origin_xy"].astype(np.float64)
if (out / "labels.npz").exists():
    labels = np.load(out / "labels.npz")["labels"]
valid = ~np.isnan(height)
nx, ny = height.shape
height_seen = height.copy()  # collision stays on the ground the lidar saw
if not args.photo and args.extend > 0:
    # the look reaches --extend m past the seen ground (holes filled, the far side of the street, a clean round edge
    # instead of ragged black gaps): height from the nearest seen cell, smoothed; road unless a hole's
    # neighbours say otherwise
    dist, (ni, nj) = ndimage.distance_transform_edt(~valid, return_indices=True)
    grow = (dist * cell <= args.extend) & ~valid
    near_h = height[ni, nj]
    w = cv2.GaussianBlur(valid.astype(np.float32), (0, 0), 4)
    smooth_h = cv2.GaussianBlur(np.nan_to_num(height).astype(np.float32), (0, 0), 4) / np.maximum(w, 1e-3)
    height = np.where(grow, np.where(w > 0.05, smooth_h, near_h), height)
    enclosed = ndimage.binary_fill_holes(valid) & ~valid
    labels = labels.copy()
    labels[grow] = np.where(enclosed[grow], labels[ni, nj][grow], 1)
    valid = ~np.isnan(height)
    print(f"road extended over {grow.sum():,} unseen cells (look only)")

# raised platforms (dock.py's docks.json): each is a solid block of its own, standing on the ground. The ground runs
# on under it, flat at the street's level: the cells under it and within 1 m of it take the plane of the ground
# 1-3 m around it (where they stand over it: a dock's top, or the step the 0.25 m grid smeared down its face), so the
# block's own face is the edge, exactly along its footprint, and the ground meets it at ground level (cutting the
# cells under it left the grid's stair-stepped outline at 32 degrees to the dock, vf20's sawtooth)
dock_json = args.out / "dock" / "docks.json"
if dock_json.exists():
    flattened = 0
    for d in json.loads(dock_json.read_text())["platforms"]:
        u = np.array(d["u"])
        v = np.array([-u[1], u[0]])
        c0 = np.array(d["corners"]).mean(0)
        half = np.array(d["size"]) / 2
        bb0, bb1 = np.array(d["corners"]).min(0) - 3.5, np.array(d["corners"]).max(0) + 3.5
        i0, j0 = np.clip(np.floor((bb0 - origin) / cell).astype(int), 0, None)
        i1, j1 = np.minimum(np.ceil((bb1 - origin) / cell).astype(int), height.shape)
        ii, jj = np.mgrid[i0:i1, j0:j1]
        xy = np.stack([origin[0] + (ii + 0.5) * cell, origin[1] + (jj + 0.5) * cell], -1)
        out_ = np.maximum(np.abs((xy - c0) @ u) - half[0], np.abs((xy - c0) @ v) - half[1])  # m outside the footprint
        top = xy @ np.array(d["plane"][:2]) + d["plane"][2]
        h = height[i0:i1, j0:j1]
        band = (out_ > 1.0) & (out_ < 3.0) & ~np.isnan(h) & (h < top - 0.3)
        if band.sum() < 10:
            continue
        A = np.c_[xy[band], np.ones(band.sum())]
        coef, *_ = np.linalg.lstsq(A, h[band], rcond=None)
        res = np.abs(A @ coef - h[band])
        keep = res < max(np.percentile(res, 80), 0.03)
        coef, *_ = np.linalg.lstsq(A[keep], h[band][keep], rcond=None)
        street = np.c_[xy.reshape(-1, 2), np.ones(xy[..., 0].size)] @ coef
        street = street.reshape(h.shape)
        near = out_ <= 1.0
        fix = near & ((out_ <= 0) | (~np.isnan(h) & (h > street + 0.05)))
        for hh in (height, height_seen):
            hh[i0:i1, j0:j1][fix] = street[fix]
        flattened += int(fix.sum())
    valid = ~np.isnan(height)
    print(f"{flattened:,} cells under and around {len(json.loads(dock_json.read_text())['platforms'])} raised platforms set to the street's plane (dock.py)")

seen = np.zeros(1)
if args.photo:
    # ---- top-down ground photo: mean color of the colored voxels lying on the ground, per texel; holes from the nearest
    c = np.load(args.sim_build / "colored_voxels.npz")
    xyz, rgb = c["xyz"], c["rgb"]
    ci = np.floor((xyz[:, 0] - origin[0]) / cell).astype(int)
    cj = np.floor((xyz[:, 1] - origin[1]) / cell).astype(int)
    inside = (ci >= 0) & (ci < nx) & (cj >= 0) & (cj < ny)
    on_ground = np.zeros(len(xyz), bool)
    ground_z = height[ci[inside], cj[inside]]
    on_ground[inside] = np.abs(xyz[inside, 2] - ground_z) < 0.12
    scale = cell / args.texel
    tx, ty = int(round(nx * scale)), int(round(ny * scale))
    pi = np.floor((xyz[on_ground, 0] - origin[0]) / args.texel).astype(int).clip(0, tx - 1)
    pj = np.floor((xyz[on_ground, 1] - origin[1]) / args.texel).astype(int).clip(0, ty - 1)
    flat = pi * ty + pj
    sums = np.zeros((tx * ty, 3))
    np.add.at(sums, flat, rgb[on_ground].astype(np.float64))
    counts = np.bincount(flat, minlength=tx * ty).astype(np.float64)
    seen = counts > 0
    photo = np.zeros((tx * ty, 3))
    photo[seen] = sums[seen] / counts[seen, None]
    photo, seen = photo.reshape(tx, ty, 3), seen.reshape(tx, ty)
    # close pinholes in what the camera saw, then fill the rest per surface kind (road, sidewalk, grass) with the local
    # average color of that kind (a normalized blur, ~--fill-sigma m), so unseen road reads as the road nearby
    closed = cv2.morphologyEx(seen.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool)
    _, (ni, nj) = ndimage.distance_transform_edt(~seen, return_indices=True)
    photo = np.where((closed & ~seen)[..., None], photo[ni, nj], photo)
    seen = closed
    kind = labels.copy()
    known = kind > 0
    _, (ki, kj) = ndimage.distance_transform_edt(~known, return_indices=True)
    kind = kind[ki, kj]  # unknown cells take the nearest labelled cell's kind
    texel_kind = cv2.resize(kind, (ty, tx), interpolation=cv2.INTER_NEAREST)
    fill = np.zeros_like(photo)
    sigma = args.fill_sigma / args.texel
    for k in np.unique(texel_kind):
        mask = (texel_kind == k).astype(np.float32)
        weight = seen * mask
        if weight.sum() == 0:
            continue
        median = np.median(photo[weight > 0], axis=0)
        den = cv2.GaussianBlur(weight, (0, 0), sigma)
        for ch in range(3):
            num = cv2.GaussianBlur((photo[..., ch] * weight).astype(np.float32), (0, 0), sigma)
            local = np.where(den > 1e-3, num / np.maximum(den, 1e-6), median[ch])
            fill[..., ch] = np.where(mask > 0, local, fill[..., ch])
    # a little grain so filled surface isn't flat paint
    rng = np.random.default_rng(0)
    grain = cv2.GaussianBlur(rng.normal(0, 6, (tx, ty)).astype(np.float32), (0, 0), 1.0)
    fill = fill + grain[..., None]
    # soften the seam between photo and fill
    edge = cv2.GaussianBlur(seen.astype(np.float32), (0, 0), 2.0)
    photo = photo * edge[..., None] + fill * (1 - edge[..., None])
    print(f"ground photo {tx}x{ty} px at {args.texel} m, {seen.mean():.0%} of texels seen by the camera")
    # image rows = +y down from the top, cols = +x; u = x, v = y
    image = np.flipud(np.transpose(photo, (1, 0, 2))).clip(0, 255).astype(np.uint8)
    cv2.imwrite(str(out / "ground_color.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))


# ---- terrain: one vertex per (grid corner, group of the 4 surrounding cells within --curb of each other)
cells = np.argwhere(valid)
index_of = -np.ones(height.shape, int)
index_of[valid] = np.arange(len(cells))
vertices, faces, vertex_key = [], [], {}


def corner_vertex(ci: int, cj: int, k: int, z: float) -> int:
    """The vertex at grid corner (ci, cj) for cell k: averaged over the corner's cells close in height to cell k."""
    near = []
    for di in (-1, 0):
        for dj in (-1, 0):
            a, b = ci + di, cj + dj
            if 0 <= a < nx and 0 <= b < ny and valid[a, b] and abs(height[a, b] - z) < args.curb:
                near.append(index_of[a, b])
    key = (ci, cj, min(near))
    if key not in vertex_key:
        zs = [height[tuple(cells[n])] for n in near]
        vertex_key[key] = len(vertices)
        vertices.append((origin[0] + ci * cell, origin[1] + cj * cell, float(np.mean(zs))))
    return vertex_key[key]


corner_ids = np.zeros((len(cells), 4), int)
for k, (i, j) in enumerate(cells):
    z = height[i, j]
    ids = [corner_vertex(i, j, k, z), corner_vertex(i + 1, j, k, z), corner_vertex(i + 1, j + 1, k, z), corner_vertex(i, j + 1, k, z)]
    corner_ids[k] = ids
    faces += [(ids[0], ids[1], ids[2]), (ids[0], ids[2], ids[3])]
top_count = len(vertices)

# edge faces: where a cell's edge has no neighbor, or the neighbor sits lower by a curb, a face reaches down from it
edges = [((1, 0), (1, 2)), ((-1, 0), (3, 0)), ((0, 1), (2, 3)), ((0, -1), (0, 1))]
skirts = 0
for k, (i, j) in enumerate(cells):
    for (di, dj), (a, b) in edges:
        n = (i + di, j + dj)
        inside_grid = 0 <= n[0] < nx and 0 <= n[1] < ny
        neighbor = inside_grid and valid[n]
        if neighbor and height[n] > height[i, j] - args.curb:
            continue
        va, vb = corner_ids[k, a], corner_ids[k, b]
        bottom = (height[n] if neighbor else height[i, j] - args.skirt) - 0.01
        pa, pb = vertices[va], vertices[vb]
        la, lb = len(vertices), len(vertices) + 1
        vertices += [(pa[0], pa[1], bottom), (pb[0], pb[1], bottom)]
        faces += [(va, lb, vb), (va, la, lb)]
        skirts += 1
vertices = np.array(vertices)
faces = np.array(faces)
face_kind = np.full(len(faces), "curb", object)  # edge faces: concrete
cell_label = labels[cells[:, 0], cells[:, 1]]
face_kind[: 2 * len(cells)] = np.repeat(np.where(cell_label == 1, "road", "sidewalk"), 2)
uv = np.stack([(vertices[:, 0] - origin[0]) / (nx * cell), (vertices[:, 1] - origin[1]) / (ny * cell)], 1)
print(f"terrain: {len(cells):,} cells, {len(vertices):,} vertices, {len(faces):,} triangles, {skirts:,} edge faces")

# ---- collision: per tile of --tile cells, convex slabs; a tile with a curb in it is split per height group
slabs = []
for ti in range(0, nx, args.tile):
    for tj in range(0, ny, args.tile):
        block = height_seen[ti : ti + args.tile, tj : tj + args.tile]
        ok = ~np.isnan(block)
        if not ok.any():
            continue
        zs = block[ok]
        x0, y0 = origin[0] + ti * cell, origin[1] + tj * cell
        # a slab tilted with the tile (corner heights from a plane fit), unless a curb in it leaves cells off the plane
        ii, jj = np.nonzero(ok)
        A = np.c_[ii, jj, np.ones(len(ii))]
        plane = np.linalg.lstsq(A, zs, rcond=None)[0] if len(ii) >= 3 else np.array([0, 0, zs.mean()])
        if np.abs(A @ plane - zs).max() < args.curb / 2:
            corners = []
            for ci_, cj_ in ((0, 0), (block.shape[0], 0), (block.shape[0], block.shape[1]), (0, block.shape[1])):
                corners.append((x0 + ci_ * cell, y0 + cj_ * cell, float(plane @ (ci_ - 0.5, cj_ - 0.5, 1))))
            slabs.append(corners)
        else:
            for ii, jj in np.argwhere(ok):
                cx, cy, z = x0 + ii * cell, y0 + jj * cell, float(block[ii, jj])
                slabs.append([(cx, cy, z), (cx + cell, cy, z), (cx + cell, cy + cell, z), (cx, cy + cell, z)])
print(f"collision: {len(slabs):,} slabs")

# ---- USD: the visual (seen, touched by nothing) and the slabs (touched, seen by nothing)
fmt = lambda p: f"({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f})"
slab_counts, slab_indices, slab_points = [], [], []
for corners in slabs:
    base = len(slab_points)
    slab_points += corners + [(x, y, z - args.skirt) for x, y, z in corners]
    quads = [(4, 5, 6, 7), (3, 2, 1, 0), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    for q in quads:
        slab_counts.append("4")
        slab_indices += [str(base + v) for v in q]

# ---- the look: one mesh per surface kind, each with its own material, st in texture repeats (tiled at real scale,
# axes along the streets: the facades' dominant direction)
if args.photo:
    parts = {"photo": (np.arange(len(faces)), vertices, faces, uv)}
    looks = {"photo": None}
else:
    index_path = args.out / "facades" / "index.json"
    yaws, weights = [], []
    if index_path.exists():
        for e in json.loads(index_path.read_text()):
            d = np.array(e["box"]["front1"]) - np.array(e["box"]["front0"])
            yaws.append(np.arctan2(d[1], d[0]))
            weights.append(np.linalg.norm(d))
    yaws, weights = np.array(yaws), np.array(weights)
    street = 0.25 * np.arctan2((weights * np.sin(4 * yaws)).sum(), (weights * np.cos(4 * yaws)).sum()) if len(yaws) else 0.0
    ca, sa = np.cos(street), np.sin(street)
    # each kind's tint: the camera's median color of the ground voxels with that label
    c = np.load(args.sim_build / "colored_voxels.npz")
    xyz, rgb = c["xyz"], c["rgb"]
    ci = np.floor((xyz[:, 0] - origin[0]) / cell).astype(int)
    cj = np.floor((xyz[:, 1] - origin[1]) / cell).astype(int)
    inside = (ci >= 0) & (ci < nx) & (cj >= 0) & (cj < ny)
    ci, cj, z, rgb = ci[inside], cj[inside], xyz[inside, 2], rgb[inside]
    on = np.abs(z - height[ci, cj]) < 0.08
    photo_rgb = {k: np.median(rgb[on & (labels[ci, cj] == lab)], axis=0) for k, lab in (("road", 1), ("sidewalk", 2))}
    photo_rgb["curb"] = photo_rgb["sidewalk"]
    names = {"road": "asphalt", "sidewalk": "sidewalk", "curb": "curb"}
    parts, looks = {}, {}
    for kind in ("road", "sidewalk", "curb"):
        sel = np.nonzero(face_kind == kind)[0]
        if not len(sel):
            continue
        m = material(names[kind])
        tw, th = m["tile_m"]
        if kind == "curb":
            # vertical faces: every corner its own vertex, u along the face (a grid edge runs along x or y), v up
            v = vertices[faces[sel].ravel()]
            f = np.arange(len(v)).reshape(-1, 3)
            st = np.stack([(v[:, 0] + v[:, 1]) / tw, v[:, 2] / th], 1)
        else:
            used, f = np.unique(faces[sel], return_inverse=True)
            f = f.reshape(-1, 3)
            v = vertices[used]
            st = np.stack([(v[:, 0] * ca + v[:, 1] * sa) / tw, (-v[:, 0] * sa + v[:, 1] * ca) / th], 1)
        parts[kind] = (sel, v, f, st)
        looks[kind] = (m, tuple(float(x) for x in photo_rgb[kind]))
    print(f"streets run at {np.degrees(street):.1f} deg; tints {({k: [round(x) for x in t] for k, (_, t) in looks.items()})}")

# curbs: a closed prism along each curb line of ground_labels.py (curbs.json), its face from the curb's top down to
# below the road and a 0.35 m top band, so the curb is a clean line over the 0.25 m terrain's stair-stepped edge;
# painted where the photos showed paint
paint_rgb = {"yellow": (225, 185, 40), "red": (175, 40, 35), "white": (225, 225, 220), "blue": (40, 80, 170)}
curbs_path = out / "curbs.json"
if not args.photo and curbs_path.exists():
    curb_data = json.loads(curbs_path.read_text())
    groups = {}
    for run in curb_runs():
        # split the run where its paint changes; neighbours share their end point
        cuts = [0] + [i for i in range(1, len(run)) if run[i, 6] != run[i - 1, 6]] + [len(run)]
        for c0, c1 in zip(cuts[:-1], cuts[1:]):
            piece = run[max(0, c0 - 1 if c0 else 0) : c1]
            if len(piece) >= 2:
                groups.setdefault(curb_data["paint_names"][int(run[c0, 6])], []).append(piece)
    cm = material("curb")
    tw, th = cm["tile_m"]
    for paint, pieces_ in groups.items():
        cv_, cf_, cst = [], [], []
        for piece in pieces_:
            # smooth the line a little (the points are 0.5 m apart, 10 cm raster)
            xy = piece[:, :2].copy()
            inw = piece[:, 4:6]
            top = piece[:, 2] + 0.015
            bot = np.minimum(piece[:, 3], piece[:, 2] - 0.08) - 0.05
            along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
            # cross-section: front-top, back-top, back-bottom, front-bottom; the front 0.15 m street-side of the curb
            # line and the back 0.2 m in, so it covers the terrain's own stair-stepped edge faces (cells of 0.25 m)
            xy = xy - 0.15 * inw
            ring = lambda i: [(*xy[i], top[i]), (*(xy[i] + 0.35 * inw[i]), top[i]), (*(xy[i] + 0.35 * inw[i]), bot[i]), (*xy[i], bot[i])]
            ring_st = lambda i: [(along[i] / tw, (top[i] - bot[i]) / th + 0.35 / th), (along[i] / tw, (top[i] - bot[i]) / th), (along[i] / tw, 0.0), (along[i] / tw, 0.0)]
            base = len(cv_)
            for i in range(len(xy)):
                cv_ += ring(i)
                cst += ring_st(i)
            # the side faces between consecutive rings, wound outward (the inward direction tells the street side)
            turn = np.cross(np.r_[xy[1] - xy[0], 0], np.r_[inw[0], 0])[2] > 0
            for i in range(len(xy) - 1):
                a_, b_ = base + 4 * i, base + 4 * (i + 1)
                for e0, e1 in ((0, 1), (1, 2), (2, 3), (3, 0)):
                    q = (a_ + e0, b_ + e0, b_ + e1, a_ + e1)
                    q = q if turn else q[::-1]
                    cf_ += [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
            for ring_base, flip_cap in ((base, True), (base + 4 * (len(xy) - 1), False)):
                q = (ring_base, ring_base + 1, ring_base + 2, ring_base + 3)
                q = q if (flip_cap != turn) else q[::-1]
                cf_ += [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
        key = f"curb_{paint}"
        parts[key] = (None, np.array(cv_), np.array(cf_), np.array(cst))
        looks[key] = (cm, paint_rgb.get(paint, tuple(float(x) for x in photo_rgb["curb"])))
    print("curb models: " + ", ".join(f"{k} {len(v)} lines" for k, v in groups.items()))

# road paint (crosswalk stripes, lane lines, stop bars): where the camera saw road markings, as clean decals (one
# rectangle per marking, 1.5 cm over the road), never as photo pixels: a 0.1 m raster of the ground voxels' colors
# over road, a marking = brighter than the road around it and grey (white paint) or saturated yellow; each blob that
# fills most of its best-fit rectangle and is stripe-shaped becomes that rectangle
if not args.photo:
    r_ = 0.1
    c_all = np.load(args.sim_build / "colored_voxels.npz")
    vx, vrgb = c_all["xyz"], c_all["rgb"]
    gi_ = np.floor((vx[:, 0] - origin[0]) / cell).astype(int)
    gj_ = np.floor((vx[:, 1] - origin[1]) / cell).astype(int)
    ins = (gi_ >= 0) & (gi_ < nx) & (gj_ >= 0) & (gj_ < ny)
    vx, vrgb, gi_, gj_ = vx[ins], vrgb[ins], gi_[ins], gj_[ins]
    on_road = (np.abs(vx[:, 2] - np.nan_to_num(height_seen[gi_, gj_], nan=-99)) < 0.08) & (labels[gi_, gj_] == 1)
    vx, vrgb = vx[on_road], vrgb[on_road]
    rx, ry = int(nx * cell / r_), int(ny * cell / r_)
    pi_ = np.clip(((vx[:, 0] - origin[0]) / r_).astype(int), 0, rx - 1)
    pj_ = np.clip(((vx[:, 1] - origin[1]) / r_).astype(int), 0, ry - 1)
    flat_ = pi_ * ry + pj_
    cnt = np.bincount(flat_, minlength=rx * ry).astype(np.float32)
    img_ = np.stack([np.bincount(flat_, vrgb[:, ch].astype(float), rx * ry) for ch in range(3)], -1).astype(np.float32)
    seen_px = cnt > 0
    img_[seen_px] /= cnt[seen_px, None]
    img_ = img_.reshape(rx, ry, 3)
    seen_px = seen_px.reshape(rx, ry)
    hsv_ = cv2.cvtColor(img_.clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    # the road around: a normalized 1.5 m blur of the value over seen pixels
    wsum = cv2.GaussianBlur(seen_px.astype(np.float32), (0, 0), 15)
    bg_v = cv2.GaussianBlur(hsv_[..., 2] * seen_px, (0, 0), 15) / np.maximum(wsum, 1e-3)
    bg_s = cv2.GaussianBlur(hsv_[..., 1] * seen_px, (0, 0), 15) / np.maximum(wsum, 1e-3)
    white = seen_px & (hsv_[..., 2] - bg_v > 40) & (hsv_[..., 1] < 60)
    yellow = seen_px & (hsv_[..., 0] >= 14) & (hsv_[..., 0] <= 35) & (hsv_[..., 1] > 90) & (hsv_[..., 1] - bg_s > 40)
    decals = {"white": [], "yellow": []}
    for name_, mask in (("white", white), ("yellow", yellow)):
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        n_, lab_, st_, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for k_ in range(1, n_):
            if st_[k_, cv2.CC_STAT_AREA] < 15:
                continue
            ys_, xs_ = np.nonzero(lab_ == k_)
            rect = cv2.minAreaRect(np.c_[xs_, ys_].astype(np.float32))
            (cx_, cy_), (w_, h_), ang = rect
            short, long_ = sorted((w_ * r_, h_ * r_))
            fill = len(xs_) / max(w_ * h_, 1)
            if fill < 0.5 or short < 0.08 or short > 1.0 or long_ < 0.6 or long_ > 25 or long_ / short < 2:
                continue
            box = cv2.boxPoints(rect)  # (x=col=j, y=row=i) in raster pixels
            decals[name_].append([(origin[0] + (b[1] + 0.5) * r_, origin[1] + (b[0] + 0.5) * r_) for b in box])
    cmat = material("curb")
    for name_, rects in decals.items():
        if not rects:
            continue
        dv, df, dst = [], [], []
        for q in rects:
            base_ = len(dv)
            for x_, y_ in q:
                i_ = int(np.clip((x_ - origin[0]) / cell, 0, nx - 1))
                j_ = int(np.clip((y_ - origin[1]) / cell, 0, ny - 1))
                z_ = height[i_, j_] if not np.isnan(height[i_, j_]) else np.nanmean([height[min(nx - 1, max(0, i_ + a)), min(ny - 1, max(0, j_ + b))] for a in (-1, 0, 1) for b in (-1, 0, 1)])
                dv.append((x_, y_, float(z_) + 0.015))
                dst.append((x_ / 1.1, y_ / 1.1))
            # wound to face up
            v0, v1, v2 = (np.array(dv[base_ + t]) for t in range(3))
            up = np.cross(v1 - v0, v2 - v0)[2] > 0
            order = (0, 1, 2, 3) if up else (3, 2, 1, 0)
            df += [(base_ + order[0], base_ + order[1], base_ + order[2]), (base_ + order[0], base_ + order[2], base_ + order[3])]
        key = f"paint_{name_}"
        parts[key] = (None, np.array(dv), np.array(df), np.array(dst))
        looks[key] = (cmat, {"white": (232, 232, 228), "yellow": (228, 188, 45)}[name_])
    print("road paint decals: " + ", ".join(f"{k} {len(v)}" for k, v in decals.items()))

meshes, materials_usd, lod_bindings = [], [], []
for kind, (sel, v, f, st) in parts.items():
    if kind == "photo":
        mat_name, mat_usd = "photo", f"""        def Material "photo"
        {{
            token outputs:surface.connect = </ground/Looks/photo/surface.outputs:surface>
            def Shader "surface"
            {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor.connect = </ground/Looks/photo/image.outputs:rgb>
                float inputs:roughness = 0.9
                token outputs:surface
            }}
            def Shader "image"
            {{
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @ground_color.png@
                float2 inputs:st.connect = </ground/Looks/photo/uv.outputs:result>
                float3 outputs:rgb
            }}
            def Shader "uv"
            {{
                uniform token info:id = "UsdPrimvarReader_float2"
                string inputs:varname = "st"
                float2 outputs:result
            }}
        }}
"""
    else:
        m, tint = looks[kind]
        mat_name = kind if kind.startswith(("curb_", "paint_")) else m["name"]
        # paint takes its color fully; asphalt only partly (the night camera lifts the road's color toward the
        # sidewalk's under the street lights)
        strength = 1.0 if kind.startswith(("curb_", "paint_")) and kind != "curb_plain" else 0.55 if kind == "road" else 0.85
        # the material's shared texture set (asset cache) with this surface's color as a tint, not a recolored copy
        mat_usd, _ = tinted_look("/ground/Looks", mat_name, m["name"], tint, strength=strength, beside=out)
        lod_bindings.append((f"visuals/{kind}", f"/ground/Looks/{mat_name}", f"/ground/Looks/{mat_name}_flat"))
    materials_usd.append(mat_usd)
    meshes.append(f"""        def Mesh "{kind}" (
            prepend apiSchemas = ["MaterialBindingAPI"]
        )
        {{
            int[] faceVertexCounts = [{", ".join(["3"] * len(f))}]
            int[] faceVertexIndices = [{", ".join(map(str, f.ravel()))}]
            point3f[] points = [{", ".join(map(fmt, v))}]
            texCoord2f[] primvars:st = [{", ".join(f"({a:.4f}, {b:.4f})" for a, b in st)}] (interpolation = "vertex")
            color3f[] primvars:displayColor = [(0.35, 0.35, 0.35)]
{"" if lod_bindings and lod_bindings[-1][0] == f"visuals/{kind}" else f"            rel material:binding = </ground/Looks/{mat_name}>{chr(10)}"}            int mjc:contype = 0
            int mjc:conaffinity = 0
        }}
""")
# the lod variant set: low = each surface's flat average color, medium/high = its PBR material (none for --photo)
lod_meta, lod_block = lod_variants("/ground", lod_bindings) if lod_bindings else ("", "")
look_doc = "painted with a top-down photo made from the camera-colored map" if args.photo else "asphalt road, scored concrete sidewalk and concrete curbs (ambientCG PBR materials, tiled at real scale)"
usd = f"""#usda 1.0
(
    defaultPrim = "ground"
    doc = "The walked ground as one terrain: {len(cells):,} cells of {cell} m, curbs as faces where cells step by {args.curb} m or more, {look_doc}; {len(slabs):,} convex slabs for collision"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "ground" (
{lod_meta})
{{
{lod_block}
    def Scope "visuals"
    {{
{"".join(meshes)}    }}

    def Scope "collision"
    {{
        def Mesh "slabs" (
            apiSchemas = ["PhysicsCollisionAPI", "MjcCollisionAPI"]
        )
        {{
            int[] faceVertexCounts = [{", ".join(slab_counts)}]
            int[] faceVertexIndices = [{", ".join(slab_indices)}]
            point3f[] points = [{", ".join(map(fmt, slab_points))}]
            color3f[] primvars:displayColor = [(0.5, 0.5, 0.5)]
            float[] primvars:displayOpacity = [0]
        }}
    }}

    def Scope "Looks"
    {{
{"".join(materials_usd)}    }}
}}
"""
(out / "ground.usda").write_text(usd)

# ---- glb for the viewer (y up there is the viewer's business; this stays in odom, z up)
from PIL import Image

scene = trimesh.Scene()
for kind, (sel, v, f, st) in parts.items():
    if kind == "photo":
        pbr = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.open(out / "ground_color.png"), roughnessFactor=0.9, metallicFactor=0.0)
    else:
        m, tint = looks[kind]
        pbr = gltf_material(m, out, tint, roughness=0.9, strength=1.0 if kind.startswith(("curb_", "paint_")) and kind != "curb_plain" else 0.55 if kind == "road" else 0.85)
    scene.add_geometry(trimesh.Trimesh(v, f, visual=trimesh.visual.TextureVisuals(uv=st, material=pbr), process=False), node_name=kind, geom_name=kind)
scene.export(out / "ground.glb")
(out / "meta.json").write_text(
    json.dumps(
        {
            "id": "ground",
            "kind": "ground",
            "look": "photo" if args.photo else {k: {"material": looks[k][0]["name"], "source": looks[k][0]["source"], "license": looks[k][0]["license"], "tile_m": looks[k][0]["tile_m"], "tint": [round(x) for x in looks[k][1]], "triangles": int(len(parts[k][2]))} for k in parts},
            "street_deg": None if args.photo else float(np.degrees(street)),
            "labels": "model/ground/labels.npz (ground_labels.py)" if (out / "labels.npz").exists() else "ground.npz (stage A, color)",
            "cells": int(len(cells)),
            "triangles": int(len(faces)),
            "slabs": len(slabs),
            "seen_fraction": float(seen.mean()) if args.photo else None,
            "curb_m": args.curb,
            "bounds": [vertices.min(0).tolist(), vertices.max(0).tolist()],
        },
        indent=1,
    )
)
print(f"wrote {out}")
