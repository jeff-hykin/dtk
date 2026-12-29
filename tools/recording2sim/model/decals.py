"""The decals layer of a live scene: the grime that makes a street look lived in, placed by context from the laid
layout (slabs, road, curbs, wall bays) and the objects, plus each laid piece's cell of its variation atlas.

    python decals.py SIM_LIVE OUT.usda [--seed 0] [--density 1.0]
    scene_ws.py SIM_LIVE --agent decals put decals OUT.usda

What it writes, all under /<root>/decals (a `lod` variant set: hidden at `low`, which stays untextured):
- per laid slab, road slab and curb, the `tile` variant (layout_kit.py) of its variation atlas (surface_sets.py): the
  cell is picked from a world-scale dirt field (noise at 14 m and 4 m, dirtier by walls and curbs), the quarter turn at
  random, so no two neighbours repeat and dirt and wetness vary smoothly over the street.
- ground decals: oil stains in the parking lane (along the curbs, under parked cars), tire marks in the driving lanes,
  cracks, sealed cracks and patches on the asphalt, gum and stains on the sidewalk, wet patches by the curb and walls,
  drain grates at the curb, contact grime under poles, bins, planters and trees.
- wall decals: grime at the foot of every street-level bay, streaks under window sills and from bay tops.

Decals are thin meshes shaped like the mark itself (the camera reads one opacity per material and no texture alpha),
their corners set on the drawn ground (ground_surface.py) a few mm above it, or 8 mm in front of a wall face; a ground
decal whose corners would span a step (a curb) is dropped, so none pokes through or hangs in the air. Their color is
one shared 2K atlas (materials/decals/atlas.png: stain mottles, grates, rubber, grime) times a tint per kind.
"""

import argparse
import json
from pathlib import Path
import re
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from ground_surface import GroundSurface  # noqa: E402
import surface_sets  # noqa: E402
from scene_assets import library_ref  # noqa: E402

ROOT = "dimpi5_loop"
ATLAS = Path.home() / ".cache" / "recording2sim" / "materials" / "decals" / "atlas.png"
ATLAS_VERSION = 2
G = 4  # atlas cells per side
STAIN, GRATE, RUBBER, GRIME = range(0, 8), (8, 9), (10, 11), range(12, 16)

# kind: (tint sRGB, opacity, atlas cells or None = flat, lift m)
KINDS = {
    "stain": ((90, 84, 76), 0.08, STAIN, 0.006),
    "wet": ((38, 38, 40), 0.12, STAIN, 0.007),
    "patch": ((52, 52, 54), 0.30, STAIN, 0.006),
    "oil": ((30, 30, 32), 0.22, STAIN, 0.008),
    "tire": ((18, 18, 18), 0.16, RUBBER, 0.008),
    "crack": ((70, 68, 66), 0.22, None, 0.009),
    "sealant": ((35, 35, 37), 0.30, None, 0.0095),
    "gum": ((40, 38, 36), 0.70, None, 0.010),
    "contact": ((80, 75, 68), 0.12, STAIN, 0.0085),
    "contact_light": ((90, 85, 78), 0.07, STAIN, 0.0085),
    "grate": ((70, 70, 72), 1.0, GRATE, 0.012),
    "grime": ((34, 31, 27), 0.26, GRIME, 0.008),
    "streak": ((40, 37, 33), 0.18, None, 0.008),
}


def srgb_to_linear(c):
    c = np.asarray(c, float) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


# ------------------------------------------------------------------------------------------------------- the atlas
def make_atlas(force=False) -> Path:
    meta = ATLAS.with_suffix(".json")
    if ATLAS.exists() and not force and meta.exists() and json.loads(meta.read_text()).get("version") == ATLAS_VERSION:
        return ATLAS
    sys.path.insert(0, str(Path(__file__).parent))
    from surface_sets import periodic_noise

    rng = np.random.default_rng(7)
    side = 2048
    c = side // G
    out = np.zeros((side, side), np.float32)
    yy, xx = np.mgrid[0:c, 0:c].astype(np.float32) / c
    for k in range(G * G):
        r, col = divmod(k, G)
        if k in STAIN:  # mottled stain: darker toward its middle, blotchy
            n = periodic_noise((c, c), c * 0.05, rng) * 0.6 + periodic_noise((c, c), c * 0.012, rng) * 0.25
            core = np.exp(-(((xx - 0.5) ** 2 + (yy - 0.5) ** 2) / 0.12))
            cell = 1.0 + 0.18 * n - 0.35 * core
        elif k in GRATE:  # a cast-iron curb inlet grate: frame, bars across, dark slots between
            cell = np.full((c, c), 0.9, np.float32)
            bars = 9 if k == GRATE[0] else 13
            slot = ((xx * bars) % 1 > 0.42) & (yy > 0.12) & (yy < 0.88) & (xx > 0.06) & (xx < 0.94)
            cell[slot] = 0.08
            cell *= 1 + 0.12 * periodic_noise((c, c), c * 0.01, rng)
        elif k in RUBBER:  # rubber streaks running along u
            n = cv2.resize(rng.normal(size=(c, 24)).astype(np.float32), (c, c), interpolation=cv2.INTER_CUBIC)
            cell = 0.85 + 0.25 * n
        else:  # grime rising from a wall's foot: darkest at v = 0 (texture bottom), ragged
            v = 1 - yy
            n = periodic_noise((c, c), c * 0.03, rng)
            drip = cv2.resize(rng.normal(size=(1, 48)).astype(np.float32), (c, c), interpolation=cv2.INTER_CUBIC)
            cell = 0.55 + 0.6 * np.clip(v + 0.12 * n + 0.1 * drip, 0, 1)
        out[r * c:(r + 1) * c, col * c:(col + 1) * c] = cell
    ATLAS.parent.mkdir(parents=True, exist_ok=True)
    tmp = ATLAS.with_name(".atlas.tmp.png")
    cv2.imwrite(str(tmp), cv2.cvtColor((np.clip(out * 0.85, 0, 1) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR))
    tmp.replace(ATLAS)
    meta.write_text(json.dumps({"version": ATLAS_VERSION, "grid": G, "cells": {"stain": list(STAIN), "grate": list(GRATE),
                                "rubber": list(RUBBER), "grime": list(GRIME)}, "license": "CC0 (procedural, decals.py)"}, indent=1))
    return ATLAS


def cell_uv(uv, cell):
    """uv in 0-1 over a decal, into atlas cell `cell` (row-major from the top-left), kept off its edges."""
    r, c = divmod(cell, G)
    uv = np.clip(np.asarray(uv, float), 0.01, 0.99)
    return np.c_[(c + uv[:, 0]) / G, (G - 1 - r + uv[:, 1]) / G]


# ------------------------------------------------------------------------------------------------------- the scene
class Scene:
    def __init__(self, sim_live: Path):
        from pxr import Usd, UsdGeom

        live = sim_live / "live"
        ref = re.search(r"@\.\./(layout\.v\d+)/layout\.usda@", (live / "layers" / "layout.usda").read_text())
        self.layout_dir = live / ref.group(1)
        data = json.loads((self.layout_dir / "pieces.json").read_text())
        self.curb_lines = [np.array(c, float) for c in data["curb_lines"]]
        # a piece's prim name: pieces.json's "name" (a hash of the piece), k<NNNNN> in older layouts
        by_name = {p.get("name", f"k{i:05d}"): p for i, p in enumerate(data["pieces"])}
        mask = Usd.StagePopulationMask([f"/{ROOT}/ground"])
        stage = Usd.Stage.OpenMasked(str(live / "scene.usda"), mask)
        cache = UsdGeom.XformCache()
        self.pieces = []
        for part in ("ground", "walls"):
            scope = stage.GetPrimAtPath(f"/{ROOT}/ground/laid/{part}")
            if not scope:
                continue
            for prim in scope.GetChildren():
                spec = by_name.get(prim.GetName())
                if spec is None or not prim.IsActive() or UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible:
                    continue
                self.pieces.append({"path": str(prim.GetPath()), "kind": spec["kind"],
                                    "M": np.asarray(cache.GetLocalToWorldTransform(prim), float)})
        self.ground = GroundSurface.from_prims([stage.GetPrimAtPath(f"/{ROOT}/ground")])
        self.stage = stage
        objects = json.loads((live / "objects" / "index.json").read_text())
        self.objects = [(o["build"], np.array(o["pose"], float)) for o in objects]

    def by_kind(self, *kinds):
        return [p for p in self.pieces if p["kind"] in kinds]


def to_world(M, local):
    local = np.atleast_2d(np.asarray(local, float))
    return local @ M[:3, :3] + M[3, :3]


# ------------------------------------------------------------------------------------------------------- geometry
class Batch:
    """Triangles of one decal kind, with faceVarying st."""

    def __init__(self):
        self.tris, self.st = [], []

    def add(self, tris, st):
        self.tris.append(np.asarray(tris, float).reshape(-1, 3, 3))
        self.st.append(np.asarray(st, float).reshape(-1, 3, 2))

    def text(self, name, material):
        if not self.tris:
            return ""
        t = np.concatenate(self.tris)
        s = np.concatenate(self.st)
        n = len(t)
        pts = ", ".join(f"({a:.4f}, {b:.4f}, {c:.4f})" for a, b, c in t.reshape(-1, 3))
        sts = ", ".join(f"({a:.4f}, {b:.4f})" for a, b in s.reshape(-1, 2))
        return f"""        def Mesh "{name}" (
            prepend apiSchemas = ["MaterialBindingAPI"]
        )
        {{
            int[] faceVertexCounts = [{", ".join(["3"] * n)}]
            int[] faceVertexIndices = [{", ".join(map(str, range(3 * n)))}]
            point3f[] points = [{pts}]
            texCoord2f[] primvars:st = [{sts}] (interpolation = "faceVarying")
            rel material:binding = <{material}>
            uniform token subdivisionScheme = "none"
            bool doubleSided = 1
            int mjc:contype = 0
            int mjc:conaffinity = 0
        }}
"""


def blob(rng, r, n=20, rough=0.35, aspect=1.0):
    """A star-shaped stain outline (n points around 0, radius r with smooth noise), as local xy."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    f = np.ones(n)
    for k in (2, 3, 5):
        f += rough / k * np.cos(k * a + rng.uniform(0, 2 * np.pi)) * rng.uniform(0.5, 1)
    return np.c_[r * f * np.cos(a) * aspect, r * f * np.sin(a)]


def strip(points, widths):
    """A ribbon along a polyline (its local xy), widths per point: (quads as point lists, v along 0-1)."""
    p = np.asarray(points, float)
    d = np.gradient(p, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
    nrm = np.c_[-d[:, 1], d[:, 0]] * (np.asarray(widths)[:, None] / 2)
    left, right = p + nrm, p - nrm
    return left, right


def walk(rng, start, heading, length, step=0.15, wiggle=0.25):
    pts, h = [np.asarray(start, float)], heading
    for _ in range(max(2, int(length / step))):
        h += rng.normal(0, wiggle)
        pts.append(pts[-1] + step * np.array([np.cos(h), np.sin(h)]))
    return np.array(pts)


class Decals:
    def __init__(self, scene: Scene, rng):
        self.s, self.rng = scene, rng
        self.batches = {k: Batch() for k in KINDS}
        self.dropped = 0

    def ground_z(self, xy, zguess):
        return self.s.ground.top(xy, below=np.asarray(zguess) + 0.25)

    def on_ground(self, kind, xy, uv, zguess, tris_idx, max_step=0.05):
        """Set a decal's corners on the drawn ground; drop it where they span a step or miss the ground."""
        z = self.ground_z(xy, zguess)
        if np.isnan(z).any() or z.max() - z.min() > max_step + 0.04 * np.ptp(xy, axis=0).max():
            self.dropped += 1
            return False
        pts = np.c_[xy, z + KINDS[kind][3]]
        self.batches[kind].add(pts[tris_idx], uv[tris_idx])
        return True

    def blob_at(self, kind, center, zguess, r, aspect=1.0, angle=None, cell=None, n=20):
        rng = self.rng
        local = blob(rng, r, n=n, aspect=aspect)
        ang = rng.uniform(0, 2 * np.pi) if angle is None else angle
        R = np.array([[np.cos(ang), np.sin(ang)], [-np.sin(ang), np.cos(ang)]])
        xy = np.vstack([[0, 0], local]) @ R + center
        n = len(local)
        tris = np.array([[0, 1 + i, 1 + (i + 1) % n] for i in range(n)])
        span = np.abs(local).max() * 2
        uv = np.vstack([[0, 0], local]) / span + 0.5
        cells = KINDS[kind][2]
        uv = cell_uv(uv, cell if cell is not None else (int(rng.choice(list(cells))) if cells else 0))
        return self.on_ground(kind, xy, uv, np.full(len(xy), zguess), tris)

    def ribbon_at(self, kind, pts_xy, widths, zguess, cell=None):
        left, right = strip(pts_xy, widths)
        n = len(pts_xy)
        xy = np.vstack([left, right])
        along = np.linspace(0, 1, n)
        cells = KINDS[kind][2]
        uv = np.r_[np.c_[along, np.ones(n)], np.c_[along, np.zeros(n)]]
        uv = cell_uv(uv, cell if cell is not None else (int(self.rng.choice(list(cells))) if cells else 0))
        tris = []
        for i in range(n - 1):
            tris += [[i, n + i, n + i + 1], [i, n + i + 1, i + 1]]
        return self.on_ground(kind, xy, uv, np.full(len(xy), zguess), np.array(tris), max_step=0.05 + 0.02 * n * 0.15)

    def rect_at(self, kind, center, zguess, sx, sy, ang, nx=6, ny=4):
        u, v = np.meshgrid(np.linspace(0, 1, nx), np.linspace(0, 1, ny))
        local = np.c_[(u.ravel() - 0.5) * sx, (v.ravel() - 0.5) * sy]
        R = np.array([[np.cos(ang), np.sin(ang)], [-np.sin(ang), np.cos(ang)]])
        xy = local @ R + center
        cells = KINDS[kind][2]
        uv = cell_uv(np.c_[u.ravel(), v.ravel()], int(self.rng.choice(list(cells))) if cells else 0)
        tris = []
        for j in range(ny - 1):
            for i in range(nx - 1):
                a = j * nx + i
                tris += [[a, a + 1, a + nx + 1], [a, a + nx + 1, a + nx]]
        return self.on_ground(kind, xy, uv, np.full(len(xy), zguess), np.array(tris))

    def wall_quad(self, kind, M, x0, x1, z0_of_x, z1_of_x, n, cell=None):
        """A band on a wall bay's street face (local y = 0, outward -y), 8 mm proud, between z0(x) and z1(x)."""
        x = np.linspace(x0, x1, n)
        lo, hi = z0_of_x(x), z1_of_x(x)
        y = -KINDS[kind][3]
        local = np.r_[np.c_[x, np.full(n, y), lo], np.c_[x, np.full(n, y), hi]]
        pts = to_world(M, local)
        cells = KINDS[kind][2]
        span = max(float((hi - lo).max()), 1e-3)
        uv = np.r_[np.c_[(x - x0) / max(x1 - x0, 1e-3), np.zeros(n)], np.c_[(x - x0) / max(x1 - x0, 1e-3), (hi - lo) / span]]
        uv = cell_uv(uv, cell if cell is not None else (int(self.rng.choice(list(cells))) if cells else 0))
        tris = []
        for i in range(n - 1):
            tris += [[i, i + 1, n + i + 1], [i, n + i + 1, n + i]]
        tris = np.array(tris)
        self.batches[kind].add(pts[tris], uv[tris])


# ------------------------------------------------------------------------------------------------------- placement
class DirtField:
    """World-scale dirt and wetness, 0-1: smooth noise at 14 m and 4 m, plus a pull toward walls and curbs."""

    def __init__(self, scene: Scene, rng):
        self.rng = rng
        self.grids = [(14.0, rng.normal(size=(64, 64))), (4.0, rng.normal(size=(256, 256)))]
        walls = [p for p in scene.pieces if p["kind"].startswith("wall_")]
        self.wall_xy = np.array([p["M"][3, :2] for p in walls]) if walls else np.zeros((0, 2))
        curbs = np.vstack(scene.curb_lines) if scene.curb_lines else np.zeros((0, 2))
        from scipy.spatial import cKDTree

        self.wall_tree = cKDTree(self.wall_xy) if len(self.wall_xy) else None
        self.curb_tree = cKDTree(curbs) if len(curbs) else None

    def noise(self, xy, scale, grid):
        g = (np.asarray(xy, float) / scale) % grid.shape[0]
        i0 = np.floor(g).astype(int)
        f = g - i0
        f = f * f * (3 - 2 * f)
        n = grid.shape[0]
        a = grid[i0[..., 0] % n, i0[..., 1] % n]
        b = grid[(i0[..., 0] + 1) % n, i0[..., 1] % n]
        c = grid[i0[..., 0] % n, (i0[..., 1] + 1) % n]
        d = grid[(i0[..., 0] + 1) % n, (i0[..., 1] + 1) % n]
        return (a * (1 - f[..., 0]) + b * f[..., 0]) * (1 - f[..., 1]) + (c * (1 - f[..., 0]) + d * f[..., 0]) * f[..., 1]

    def __call__(self, xy):
        xy = np.atleast_2d(xy)
        v = 0.5 + 0.22 * self.noise(xy, *self.grids[0]) + 0.12 * self.noise(xy, *self.grids[1])
        if self.wall_tree is not None:
            v += 0.15 * np.exp(-self.wall_tree.query(xy)[0] / 2.0)
        if self.curb_tree is not None:
            v += 0.12 * np.exp(-self.curb_tree.query(xy)[0] / 1.5)
        return np.clip(v, 0, 1)


TILE = {"sidewalk_slab": ("slab", True), "road_slab": ("asphalt", True), "road_slab_concrete": ("slab", True), "curb": ("curb", False)}


def piece_rng(seed: int, kind: str, xy) -> np.random.Generator:
    """A piece's own random stream, keyed on what it is and where (its kind and its anchor to 5 cm), not on its index
    in the layout: a republished layout renumbers its pieces, and every unchanged piece keeps its cell and decals."""
    key = f"{seed}:{kind}:{round(float(xy[0]) * 20)}:{round(float(xy[1]) * 20)}"
    import hashlib

    return np.random.default_rng(int.from_bytes(hashlib.sha1(key.encode()).digest()[:8], "little"))


def tile_choices(scene: Scene, dirt: DirtField, seed: int) -> dict:
    out = {}
    for p in scene.pieces:
        if p["kind"] not in TILE:
            continue
        rng = piece_rng(seed, "tile:" + p["kind"], p["M"][3, :2])
        name, turn = TILE[p["kind"]]
        rank = surface_sets.get(name)["dirt_rank"]
        n = len(rank)
        d = float(dirt(p["M"][3, :2])[0])
        cell = rank[int(np.clip(round(d * (n - 1) + rng.normal(0, 0.12 * n)), 0, n - 1))]
        out[p["path"]] = f"c{cell:02d}r{int(rng.integers(0, 4)) if turn else 0}"
    return out


def place(scene: Scene, seed: int, density: float) -> Decals:
    D = Decals(scene, np.random.default_rng(seed))
    dirt = DirtField(scene, np.random.default_rng(seed))
    poisson = lambda lam: rng.poisson(lam * density)
    # sidewalk: gum, stains, wet patches (more where the dirt field is high)
    for p in scene.by_kind("sidewalk_slab"):
        M, c = p["M"], p["M"][3]
        rng = D.rng = piece_rng(seed, p["kind"], c[:2])
        d = float(dirt(c[:2])[0])
        for _ in range(poisson(0.9 + 1.2 * d)):
            D.blob_at("gum", to_world(M, [[*rng.uniform(-0.7, 0.7, 2), 0]])[0, :2], c[2], rng.uniform(0.01, 0.018), angle=0, n=7)
        for _ in range(poisson(0.04 + 0.08 * d)):
            D.blob_at("stain", to_world(M, [[*rng.uniform(-0.6, 0.6, 2), 0]])[0, :2], c[2], rng.uniform(0.06, 0.25), aspect=rng.uniform(0.6, 1.4))
        if density < 0:  # sidewalk wet patches read as dark clouds (v697); the curb's gutter keeps its wet strip
            D.blob_at("wet", c[:2] + rng.uniform(-0.4, 0.4, 2), c[2], rng.uniform(0.3, 0.7), aspect=rng.uniform(0.5, 1.5))
    # asphalt: cracks, sealed cracks, patches
    for p in scene.by_kind("road_slab"):
        M, c = p["M"], p["M"][3]
        rng = D.rng = piece_rng(seed, p["kind"], c[:2])
        ax = np.arctan2(M[0, 1], M[0, 0])
        if rng.random() < 0.15 * density:
            pts = walk(rng, c[:2] + rng.uniform(-1.2, 1.2, 2), rng.uniform(0, 2 * np.pi), rng.uniform(0.8, 3.0), wiggle=0.35)
            D.ribbon_at("crack", pts, np.full(len(pts), rng.uniform(0.02, 0.035)), c[2])
        if rng.random() < 0.05 * density:
            h = ax + rng.choice([0, np.pi / 2]) + rng.normal(0, 0.05)
            pts = walk(rng, c[:2] + rng.uniform(-1.2, 1.2, 2), h, rng.uniform(2.0, 5.0), step=0.25, wiggle=0.08)
            D.ribbon_at("sealant", pts, np.full(len(pts), rng.uniform(0.04, 0.08)), c[2])
        if rng.random() < 0.03 * density:
            D.rect_at("patch", c[:2] + rng.uniform(-0.8, 0.8, 2), c[2], rng.uniform(0.8, 2.4), rng.uniform(0.5, 1.4), ax + rng.choice([0, np.pi / 2]))
        if rng.random() < 0.08 * density:
            D.blob_at("stain", c[:2] + rng.uniform(-1, 1, 2), c[2], rng.uniform(0.3, 0.9), aspect=rng.uniform(0.5, 1.5))
    # along each curb: oil in the parking lane, wet gutter, grates, tire marks further out
    for p in scene.by_kind("curb"):
        M, c = p["M"], p["M"][3]
        rng = D.rng = piece_rng(seed, p["kind"], c[:2])
        road = lambda y, x=0.0: to_world(M, [[x, y, -0.15]])[0]
        if rng.random() < 0.18 * density:
            q = road(rng.uniform(-1.6, -0.8), rng.uniform(-0.4, 0.4))
            D.blob_at("oil", q[:2], q[2], rng.uniform(0.12, 0.35), aspect=rng.uniform(0.5, 1.3))
        if rng.random() < 0.06 * density:
            q = road(-0.45)
            D.blob_at("wet", q[:2], q[2], rng.uniform(0.35, 0.8), aspect=2.2, angle=np.arctan2(M[0, 1], M[0, 0]))
        if rng.random() < 1 / 31:
            q = road(-0.27)
            D.rect_at("grate", q[:2], q[2], 0.9, 0.42, np.arctan2(M[0, 1], M[0, 0]), nx=2, ny=2)
        if rng.random() < 0.04 * density:
            h = np.arctan2(M[0, 1], M[0, 0]) + rng.normal(0, 0.04)
            for off in (-4.6, -6.2):
                q = road(off)
                pts = walk(rng, q[:2], h, rng.uniform(3, 9), step=0.3, wiggle=0.015)
                D.ribbon_at("tire", pts, np.full(len(pts), 0.17), q[2])
    # under parked cars (engine end) and around street furniture
    ring = {"pole": 0.28, "sign_pole": 0.25, "bollard": 0.22, "hydrant": 0.32, "trash_can": 0.42, "wheelie_bin": 0.5,
            "planter": 0.75, "tree": 0.55}
    for build, pose in scene.objects:
        rng = D.rng = piece_rng(seed, build, pose[:2])
        if build == "car" and rng.random() < 0.6 * density:
            f = pose[:2] + np.array([np.cos(pose[3]), np.sin(pose[3])]) * rng.uniform(0.6, 1.4)
            D.blob_at("oil", f, pose[2], rng.uniform(0.15, 0.4), aspect=rng.uniform(0.6, 1.2))
        elif build in ring:
            # a planter's or tree bed's foot is a faint ring (a dark one read as a hole under vf24's planters)
            light = build in ("planter", "tree")
            D.blob_at("contact_light" if light else "contact", pose[:2], pose[2], ring[build] * (0.8 if light else 0.7))
    # walls: grime at street-level feet, streaks under sills and from bay tops
    holes = {"wall_window": (-0.7, 0.7, 0.9, 2.5), "wall_storefront": (-1.35, 1.35, 0.45, 2.75), "wall_door": (-0.5, 0.5, 0.0, 2.2),
             "wall_garage": (-1.3, 1.3, 0.0, 2.7)}
    for p in scene.by_kind("wall_solid", "wall_window", "wall_storefront", "wall_door", "wall_garage"):
        M = p["M"]
        rng = D.rng = piece_rng(seed, p["kind"], M[3, :2])
        sz = np.linalg.norm(M[2, :3])
        foot = to_world(M, [[0, 0, 0]])[0]
        front = to_world(M, [[0, -0.35, 0]])[0]
        gz = D.ground_z(front[None, :2], foot[2] + 0.6)[0]
        hole = holes.get(p["kind"])
        if not np.isnan(gz) and gz - foot[2] < 1.0 and gz - foot[2] > -0.6:
            z0 = max(0.0, (gz - foot[2]) / sz) - 0.02
            spans = [(-1.5, 1.5)] if not hole or hole[2] > 0.0 else [(-1.5, hole[0]), (hole[1], 1.5)]
            for a, b in spans:
                cap = (hole[2] - 0.05) / sz if hole and hole[2] > 0 else 3.0
                n = max(3, int((b - a) / 0.1))
                hn = rng.normal(size=n)
                h_of = lambda x, a=a, b=b, hn=hn: z0 + np.minimum(cap, (0.35 + 0.25 * float(dirt(foot[:2])[0])) / sz
                                                              + 0.10 / sz * np.interp(x, np.linspace(a, b, len(hn)), cv2.GaussianBlur(hn[None], (0, 0), 1.5)[0]))
                D.wall_quad("grime", M, a, b, lambda x, z0=z0: np.full(len(x), z0), h_of, n)
        if p["kind"] == "wall_window":
            for _ in range(rng.integers(1, 4)):
                x = rng.uniform(-0.65, 0.6)
                w = rng.uniform(0.04, 0.12)
                length = rng.uniform(0.25, 0.85)
                D.wall_quad("streak", M, x, x + w, lambda xx, top=0.9, L=length: top - L * (0.6 + 0.4 * np.sin(np.pi * (xx - xx[0]) / max(np.ptp(xx), 1e-3))),
                            lambda xx: np.full(len(xx), 0.9), 5)
        if rng.random() < 0.18 * density:
            x = rng.uniform(-1.3, 1.1)
            if not hole or not (hole[0] - 0.2 < x < hole[1] + 0.2):
                w = rng.uniform(0.06, 0.3)
                length = rng.uniform(0.4, 1.3)
                D.wall_quad("streak", M, x, x + w, lambda xx, L=length: 3.2 - L * (0.5 + 0.5 * np.sin(np.pi * (xx - xx[0]) / max(np.ptp(xx), 1e-3))),
                            lambda xx: np.full(len(xx), 3.19), 6)
    D.tiles = tile_choices(scene, dirt, seed)
    return D


# ------------------------------------------------------------------------------------------------------- the layer
def material_text(kind, atlas: str) -> str:
    tint, opacity, cells, _ = KINDS[kind]
    p = f"/{ROOT}/decals/Looks/{kind}"
    lin = "({:.4f}, {:.4f}, {:.4f})".format(*srgb_to_linear(tint))
    if cells is None:
        return f"""            def Material "{kind}"
            {{
                token outputs:surface.connect = <{p}/surface.outputs:surface>
                def Shader "surface"
                {{
                    uniform token info:id = "UsdPreviewSurface"
                    color3f inputs:diffuseColor = {lin}
                    float inputs:opacity = {opacity}
                    float inputs:roughness = 0.8
                    token outputs:surface
                }}
            }}
"""
    return f"""            def Material "{kind}"
            {{
                token outputs:surface.connect = <{p}/surface.outputs:surface>
                def Shader "surface"
                {{
                    uniform token info:id = "UsdPreviewSurface"
                    color3f inputs:diffuseColor.connect = <{p}/color.outputs:rgb>
                    float inputs:opacity = {opacity}
                    float inputs:roughness = {0.35 if kind in ("oil", "wet") else 0.8}
                    token outputs:surface
                }}
                def Shader "tint"
                {{
                    uniform token info:id = "UsdPrimvarReader_float3"
                    string inputs:varname = "decal_tint"
                    float3 inputs:fallback = {lin}
                    float3 outputs:result
                }}
                def Shader "color"
                {{
                    uniform token info:id = "UsdUVTexture"
                    asset inputs:file = @{atlas}@
                    float4 inputs:scale.connect = <{p}/tint.outputs:result>
                    token inputs:wrapS = "clamp"
                    token inputs:wrapT = "clamp"
                    float2 inputs:st.connect = <{p}/uv.outputs:result>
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


def layer_text(D: Decals, atlas: str) -> str:
    meshes = "".join(D.batches[k].text(k, f"/{ROOT}/decals/Looks/{k}") for k in KINDS)
    looks = "".join(material_text(k, atlas) for k in KINDS if D.batches[k].tris)
    # the tile overs, nested by path under the root
    tree: dict = {}
    for path, var in sorted(D.tiles.items()):
        parts = path.strip("/").split("/")[1:]
        node = tree
        for q in parts:
            node = node.setdefault(q, {})
        node["__tile__"] = var

    def emit(node, depth):
        out = ""
        pad = "    " * depth
        for key, child in node.items():
            if key == "__tile__":
                continue
            if "__tile__" in child:
                out += f'{pad}over "{key}" (\n{pad}    variants = {{\n{pad}        string tile = "{child["__tile__"]}"\n{pad}    }}\n{pad})\n{pad}{{\n{pad}}}\n'
            else:
                out += f'{pad}over "{key}"\n{pad}{{\n{emit(child, depth + 1)}{pad}}}\n'
        return out

    return f"""#usda 1.0
(
    defaultPrim = "{ROOT}"
    doc = "decals.py: street grime decals (their own lod variant: hidden at low) and each laid piece's variation-atlas cell (tile variant)"
    metersPerUnit = 1
    upAxis = "Z"
)

over "{ROOT}"
{{
    def Xform "decals" (
        variants = {{
            string lod = "high"
        }}
        prepend variantSets = "lod"
    )
    {{
        def Scope "Looks"
        {{
{looks}        }}
{meshes}        variantSet "lod" = {{
            "low" {{
                token visibility = "invisible"
            }}
            "medium" {{
            }}
            "high" {{
            }}
        }}
    }}
{emit(tree, 1)}}}
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sim_live", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--density", type=float, default=1.0)
    ap.add_argument("--force-atlas", action="store_true")
    a = ap.parse_args()
    atlas = make_atlas(a.force_atlas)
    scene = Scene(a.sim_live)
    D = place(scene, a.seed, a.density)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    # the atlas named relative to live/layers (where scene_ws puts this layer), never by its cache path
    live = a.sim_live.resolve() / "live"
    a.out.write_text(layer_text(D, library_ref(atlas, live / "library", live / "layers")))
    counts = {k: int(sum(len(t) for t in b.tris)) for k, b in D.batches.items()}
    print(json.dumps({"layout": scene.layout_dir.name, "pieces": len(scene.pieces), "tiles": len(D.tiles), "triangles": counts,
                      "dropped_off_ground": D.dropped, "bytes": a.out.stat().st_size}))


if __name__ == "__main__":
    main()
