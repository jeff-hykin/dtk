"""Weather a USD model: chipped edges, grime in its cavities, dust and scratches, painted into new textures.

Smart-material style (Substance / Borderlands), at a scale a camera a few metres away sees (features of 1-5 cm, high
contrast): the model's meshes get one texture atlas (Blender's Smart UV Project, every mesh packed into one square), its
current look (each material's colour, roughness, metallic and normal map, sampled at its own texture coordinates) is
baked into that atlas, and wear is painted over it from the shape:

- edge wear: chips along convex corners (the mesh's dihedral angles summed over --edge-width, so a tessellated fillet
  counts as the corner it is and ribs or grooves, convex beside concave, cancel), their outline broken by 3D noise, showing an underlayer colour (--underlayer-*), with a light rim right on the edge (--edge-light)
  and a dark lip around each chip;
- grime: concave corners and occluded places (ambient occlusion baked by Cycles within --grime-width and 5x that)
  darkened toward --grime-color;
- dust on upward faces (--dust) and scratches (--scratch), both optional;
- road spray (--road-grime, --road-height): grime on the lowest part (a vehicle's sills and arches), fading upward;
- a normal-map tweak (--normal-strength): the chips and scratches sunk by the paint's thickness.

The noise is 3D (from each texel's position), so it is seamless across the atlas's seams; everything is seeded (--seed)
and deterministic.

Output: OUT (a copy of the model's folder, or the folder itself with --in-place) where the weathered meshes' `st` is the
atlas (authored in the layer that holds each mesh's points; points, topology, physics untouched), textures/
weathered_{albedo,orm,normal}.png (or --textures-dir), and each weathered mesh's material rewritten to read them (in place when every mesh
bound to it is weathered and the material is defined in the root layer, else as a new "<name>_weathered" beside it). A
material that colours from a primvar (a library model's tint, e.g. body_color) keeps its tint: the tint multiplies the
weathered texture, whose clean paint is scaled by --tint-headroom so chips can read lighter than it (--bake-tint bakes the
tint's fallback colour in instead: real underlayer chips, but placements can no longer recolour it).
Materials left alone: transparent ones (opacity < 1, or an opacity texture), any not a UsdPreviewSurface, and any
--exclude names.

    python weather_model.py MODEL.usda --out OUT_DIR [--sublayer BASE.usda] [knobs]
    python weather_model.py MODEL_DIR/visuals.usda --in-place --sublayer m20.usda --wear 0.5 ...

(the dimos venv's python: pxr, numpy, scipy, PIL; `blender` on PATH)

--sublayer composes the model over another layer (an "over"-only layer such as the M20's visuals.usda over m20.usda)
without writing it. --zone scales the wear in part of the model: "material=GLOB" (bound material's path),
"mesh=GLOB" (mesh prim path), "st_u=LO:HI", "st_v=LO:HI" (the mesh's own texture coordinates, e.g. one band of an
atlas), and any of wear=, grime=, dust=, scratch=, light= multipliers, e.g. --zone "st_v=0.125:0.281,wear=0,scratch=0".
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
from PIL import Image, ImageDraw
from pxr import Sdf, Usd, UsdGeom, UsdShade, UsdUtils, Vt
from scipy import ndimage

HERE = Path(__file__).resolve().parent
LEVELS = {  # presets for --level; any knob given on its own wins
    "light": dict(wear=0.1, grime=0.22, dust=0.05, scratch=0.08, edge_light=0.1),
    "medium": dict(wear=0.48, grime=0.6, dust=0.2, scratch=0.3, edge_light=0.16),
    "heavy": dict(wear=0.8, grime=0.85, dust=0.4, scratch=0.55, edge_light=0.22),
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("usd", help="the model's root layer (.usda / .usdc / .usd)")
    p.add_argument("--out", help="output folder: a copy of the root layer's folder, weathered")
    p.add_argument("--in-place", action="store_true", help="weather the root layer's folder itself (a build step)")
    p.add_argument("--sublayer", action="append", default=[], help="a layer composed under the model, read only")
    p.add_argument("--prims", default="*", help="glob of mesh prim paths to weather")
    p.add_argument("--exclude", action="append", default=[], help="glob of mesh prim or material paths to leave alone")
    p.add_argument("--level", choices=list(LEVELS), help="preset for --wear/--grime/--dust/--scratch")
    p.add_argument("--wear", type=float, help="edge wear 0..1: how far along the edges chips spread (default 0.5)")
    p.add_argument("--edge-coverage", type=float, default=0.55, help="fraction of edge runs with tapered scrapes (0..1)")
    p.add_argument("--profile-edge-width", type=float, default=0.0008, help="metres: half-width of crisp material-profile edge strips")
    p.add_argument("--edge-width", type=float, default=0.025, help="metres: about how far from a corner chips can reach")
    p.add_argument("--edge-light", type=float, help="lightening of worn convex edges, 0..1 (default 0.16)")
    p.add_argument("--grime", type=float, help="cavity grime 0..1 (default 0.5)")
    p.add_argument("--grime-width", type=float, default=0.03, help="metres: grime's reach from concave edges and its occlusion radius")
    p.add_argument("--road-grime", type=float, default=0.0, help="0..1 road spray: dirt on the lowest part of the model (a vehicle's sills, arches, bumpers), fading up to --road-height")
    p.add_argument("--road-height", type=float, default=0.5, help="metres above the model's lowest point where road spray fades out")
    p.add_argument("--dust", type=float, help="dust on upward faces 0..1 (default 0.2)")
    p.add_argument("--scratch", type=float, help="scratches 0..1 (default 0.3)")
    p.add_argument("--noise-scale", type=float, default=0.03, help="metres: size of the noise breaking the wear up")
    p.add_argument("--underlayer-color", default="110,108,103", help="sRGB 0-255 under the paint (chips, scratches)")
    p.add_argument("--underlayer-roughness", type=float, default=0.5)
    p.add_argument("--underlayer-metallic", type=float, default=0.0)
    p.add_argument("--grime-color", default="48,40,32", help="sRGB 0-255")
    p.add_argument("--dust-color", default="150,145,136", help="sRGB 0-255")
    p.add_argument("--normal-strength", type=float, default=1.0, help="chips' and scratches' bump (0: original normals only)")
    p.add_argument("--tint-headroom", type=float, default=0.7, help="clean paint's level under a primvar tint (chips at 1)")
    p.add_argument("--bake-tint", action="store_true", help="bake a primvar tint's fallback colour in (chips then show the underlayer; placements can no longer recolour it)")
    p.add_argument("--rubber-patches", type=float, default=0.0, help="0..1 patchy rubber-only dirt/abrasion in albedo and roughness; keeps normals and metallic unchanged")
    p.add_argument("--edge-only", action="store_true", help="ablation: exact narrow edge strips everywhere; no broad chips, grime or dust (use --scratch 0 for edges alone)")
    p.add_argument("--debug-masks", help="optional folder for CPU edge/chip mask diagnostics")
    p.add_argument("--zone", action="append", default=[], help='e.g. "material=*Glass*,wear=0" (see the doc)')
    p.add_argument("--size", type=int, default=2048, help="atlas texture size (pixels per side)")
    p.add_argument("--samples", type=int, default=16, help="Cycles samples for the occlusion bake")
    p.add_argument("--threads", type=int, default=4, help="CPU threads for the headless Blender bake")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--keep-textures", action="store_true", help="don't delete the textures the rewritten materials no longer read (other layers sharing the folder, e.g. a model's other detail levels, may still read them)")
    p.add_argument("--textures-dir", default="textures", help="folder (under the output folder) the weathered textures go in: give each model sharing a folder its own")
    p.add_argument("--up", choices=["x", "y", "z"], help="the model's up axis (default: its stage's upAxis)")
    p.add_argument("--blender", default=os.environ.get("BLENDER", "blender"))
    p.add_argument("--keep-bake", help="keep (or reuse, when it exists) the Blender bake .npz at this path")
    args = p.parse_args(argv)
    preset = LEVELS.get(args.level, {})
    for k, default in dict(wear=0.5, grime=0.5, dust=0.2, scratch=0.3, edge_light=0.16).items():
        if getattr(args, k) is None:
            setattr(args, k, preset.get(k, default))
    if bool(args.out) == bool(args.in_place):
        p.error("give one of --out DIR or --in-place")
    for name in ("wear", "grime", "road_grime", "dust", "scratch", "edge_light", "underlayer_roughness", "underlayer_metallic", "tint_headroom", "rubber_patches", "edge_coverage"):
        if not math.isfinite(getattr(args, name)) or not 0 <= getattr(args, name) <= 1:
            p.error(f"--{name} must be between 0 and 1")
    for name in ("edge_width", "profile_edge_width", "grime_width", "noise_scale"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            p.error(f"--{name.replace('_', '-')} must be positive")
    if args.size < 64 or args.size % 2 or args.samples < 1 or args.threads < 1:
        p.error("--size must be even and >=64; --samples and --threads must be positive")
    if not math.isfinite(args.normal_strength) or args.normal_strength < 0:
        p.error("--normal-strength must be finite and nonnegative")
    for name in ("underlayer_color", "grime_color", "dust_color"):
        try:
            values = [float(x) for x in getattr(args, name).split(",")]
            if len(values) != 3 or not all(math.isfinite(x) and 0 <= x <= 255 for x in values):
                raise ValueError
        except ValueError:
            p.error(f"--{name.replace('_', '-')} must be three sRGB values in 0..255")
    return args


# ---------------------------------------------------------------- colour and noise


def srgb_to_linear(c):
    c = np.asarray(c, np.float32)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def rgb(text):
    return srgb_to_linear(np.array([float(x) for x in text.split(",")], np.float32) / 255)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def edge_highlight(albedo, rim, light, wear, breakup):
    """A restrained highlight only on worn stretches; zero wear is exactly unchanged.

    Adding a large white offset to every convex edge made the light preset look
    chalked, especially on black plastic. Keep the highlight relative to the paint
    and gate it with the same seeded breakup as the chips.
    """
    amount = np.clip(rim * light * wear * breakup, 0, 1)
    target = np.minimum(albedo * 1.35 + 0.015, 1)
    return albedo + (target - albedo) * amount[:, None]


def rubber_patch_response(color, roughness, middle_noise, broad_noise, amount):
    """Rubber dirt/scuff variation only; no exposed silver or texture-normal edit."""
    pale = smoothstep(-.05, .4, middle_noise + .35 * broad_noise) * amount
    dark = smoothstep(.15, .65, -broad_noise) * amount
    target = rgb("85,78,66")
    out = color * (1 - .22 * dark[:, None])
    out += (target - out) * (.6 * pale[:, None])
    rough = np.clip(roughness + .12 * pale - .04 * dark, .75, 1)
    if amount == 0:
        return color.copy(), roughness.copy()
    return out, rough


def blend_relief_normal(base, dx, dy, slope):
    """Whiteout blend, OpenGL tangent +v opposite image rows; unit-length result."""
    bump = np.stack([-dx * slope, dy * slope, np.ones_like(dx)], 1)
    result = np.stack([base[:, 0] + bump[:, 0], base[:, 1] + bump[:, 1],
                       base[:, 2] * bump[:, 2]], 1)
    return result / np.maximum(np.linalg.norm(result, axis=1, keepdims=True), 1e-6)


class Noise3:
    """Value noise on a hashed integer lattice, smooth (quintic) between: deterministic per seed, any number of points."""

    def __init__(self, seed: int):
        rng = np.random.default_rng(seed)
        self.perm = rng.permutation(1024).astype(np.int64)
        self.values = rng.uniform(-1, 1, 1024).astype(np.float32)
        self.offset = rng.uniform(0, 1000, 3)

    def __call__(self, p: np.ndarray) -> np.ndarray:
        p = p + self.offset
        i = np.floor(p).astype(np.int64)
        f = (p - i).astype(np.float32)
        f = f * f * f * (f * (f * 6 - 15) + 10)
        out = np.zeros(len(p), np.float32)
        perm, values = self.perm, self.values
        for dx in (0, 1):
            hx = perm[(i[:, 0] + dx) & 1023]
            wx = f[:, 0] if dx else 1 - f[:, 0]
            for dy in (0, 1):
                hy = perm[(hx + i[:, 1] + dy) & 1023]
                wy = f[:, 1] if dy else 1 - f[:, 1]
                for dz in (0, 1):
                    h = perm[(hy + i[:, 2] + dz) & 1023]
                    wz = f[:, 2] if dz else 1 - f[:, 2]
                    out += values[h] * wx * wy * wz
        return out

    def fbm(self, p: np.ndarray, octaves: int = 4) -> np.ndarray:
        """Sum of octaves (each half the size, half the weight), scaled to about unit spread."""
        total = np.zeros(len(p), np.float32)
        amp, norm = 1.0, 0.0
        for o in range(octaves):
            total += amp * self(p * (2.0**o) + o * 17.31)
            norm += amp * amp
            amp *= 0.5
        return total / math.sqrt(norm) * 2.2


# ---------------------------------------------------------------- reading the model


def open_stage(usd: Path, sublayers: list[str]):
    """The model composed over its sublayers; edits go to its own root layer."""
    root = Sdf.Layer.FindOrOpen(str(usd))
    if not sublayers:
        return Usd.Stage.Open(root), root
    top = Sdf.Layer.CreateAnonymous(".usda")
    top.subLayerPaths = [root.identifier] + [str(Path(s).resolve()) for s in sublayers]
    for layer in [root] + [Sdf.Layer.FindOrOpen(str(Path(s).resolve())) for s in sublayers]:
        for key in ("upAxis", "metersPerUnit", "defaultPrim"):
            if layer.pseudoRoot.HasInfo(key) and not top.pseudoRoot.HasInfo(key):
                top.pseudoRoot.SetInfo(key, layer.pseudoRoot.GetInfo(key))
    stage = Usd.Stage.Open(top)
    stage.SetEditTarget(Usd.EditTarget(root))
    return stage, root


def source_of(inp: UsdShade.Input):
    """(shader prim, output name) feeding an input, or None."""
    if not inp or not inp.HasConnectedSource():
        return None
    sources = inp.GetConnectedSources()[0]
    if not sources:
        return None
    return sources[0].source.GetPrim(), str(sources[0].sourceName)


def shader_id(prim) -> str:
    return str(UsdShade.Shader(prim).GetIdAttr().Get() or "")


def resolved(prim, name):
    v = prim.GetAttribute(name).Get()
    if v is None:
        return None
    return v.resolvedPath or v.path


class Map:
    """A UsdUVTexture read by one input: sampled at texture coordinates as the camera reads it."""

    def __init__(self, tex_prim, output: str):
        self.prim = tex_prim
        self.file = resolved(tex_prim, "inputs:file")
        self.output = output
        get = lambda n, d: tex_prim.GetAttribute(n).Get() if tex_prim.GetAttribute(n).HasAuthoredValue() else d
        self.scale = np.array(get("inputs:scale", (1, 1, 1, 1)), np.float32)
        self.bias = np.array(get("inputs:bias", (0, 0, 0, 0)), np.float32)
        self.wrap = [str(get("inputs:wrapS", "repeat")), str(get("inputs:wrapT", "repeat"))]
        space = str(get("inputs:sourceColorSpace", "auto"))
        image = Image.open(self.file)
        self.srgb = space == "sRGB" or (space == "auto" and image.mode in ("RGB", "RGBA", "P", "L", "LA") and "normal" not in output)
        arr = np.asarray(image.convert("RGBA"), np.float32) / 255
        self.image = arr
        self.st_transform = None
        st_in = UsdShade.Shader(tex_prim).GetInput("st")
        src = source_of(st_in)
        if src and shader_id(src[0]) == "UsdTransform2d":
            t = src[0]
            s = np.array(t.GetAttribute("inputs:scale").Get() or (1, 1), np.float64)
            r = math.radians(t.GetAttribute("inputs:rotation").Get() or 0)
            tr = np.array(t.GetAttribute("inputs:translation").Get() or (0, 0), np.float64)
            c, sn = math.cos(r), math.sin(r)
            self.st_transform = np.array([[c * s[0], -sn * s[1], tr[0]], [sn * s[0], c * s[1], tr[1]]])

    def sample(self, st: np.ndarray, decode_srgb: bool = True) -> np.ndarray:
        """rgba at st (bilinear), scale and bias applied; colour decoded to linear when the file is sRGB."""
        if self.st_transform is not None:
            st = st @ self.st_transform[:, :2].T + self.st_transform[:, 2]
        h, w = self.image.shape[:2]
        x = st[:, 0] * w - 0.5
        y = (1 - st[:, 1]) * h - 0.5
        x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
        fx, fy = (x - x0).astype(np.float32)[:, None], (y - y0).astype(np.float32)[:, None]

        def wrap(i, n, mode):
            if mode == "repeat":
                return i % n
            if mode == "mirror":
                i = i % (2 * n)
                return np.where(i >= n, 2 * n - 1 - i, i)
            return np.clip(i, 0, n - 1)

        xs = [wrap(x0, w, self.wrap[0]), wrap(x0 + 1, w, self.wrap[0])]
        ys = [wrap(y0, h, self.wrap[1]), wrap(y0 + 1, h, self.wrap[1])]
        img = self.image
        out = (img[ys[0], xs[0]] * (1 - fx) + img[ys[0], xs[1]] * fx) * (1 - fy) + (img[ys[1], xs[0]] * (1 - fx) + img[ys[1], xs[1]] * fx) * fy
        if self.srgb and decode_srgb:
            out[:, :3] = srgb_to_linear(out[:, :3])
        return out * self.scale + self.bias

    def channel(self, st):
        v = self.sample(st, decode_srgb=False)
        return v[:, "rgba".index(self.output)] if self.output in "rgba" and len(self.output) == 1 else v[:, 0]


class Look:
    """A material's UsdPreviewSurface as values and maps, enough to bake it and to rebuild it on the atlas."""

    def __init__(self, material: UsdShade.Material):
        self.material = material
        self.path = material.GetPath()
        self.ok = False
        surface = material.ComputeSurfaceSource()[0]
        if not surface or shader_id(surface.GetPrim()) != "UsdPreviewSurface":
            self.why = "not a UsdPreviewSurface"
            return
        self.surface = surface
        self.color = np.array([0.18, 0.18, 0.18], np.float32)
        self.color_map = None
        self.tint = None  # (primvar name, fallback, reader prim): a primvar colour multiplying (or being) the colour
        self.roughness, self.roughness_map = 0.5, None
        self.metallic, self.metallic_map = 0.0, None
        self.normal_map = None
        self.constants = {}
        for name in ("opacity", "emissiveColor", "ior", "clearcoat", "clearcoatRoughness", "specularColor", "useSpecularWorkflow", "opacityThreshold"):
            inp = surface.GetInput(name)
            if inp and inp.Get() is not None and not inp.HasConnectedSource():
                self.constants[name] = (inp.Get(), inp.GetTypeName())
        op = surface.GetInput("opacity")
        if op and (op.HasConnectedSource() or (op.Get() is not None and op.Get() < 0.999)):
            self.why = "transparent"
            return
        diffuse = surface.GetInput("diffuseColor")
        src = source_of(diffuse)
        if src is None:
            if diffuse and diffuse.Get() is not None:
                self.color = np.array(diffuse.Get(), np.float32)
        elif shader_id(src[0]) == "UsdUVTexture":
            self.color_map = Map(src[0], src[1])
            self.color = np.ones(3, np.float32)
            scale_src = source_of(UsdShade.Shader(src[0]).GetInput("scale"))
            if scale_src and shader_id(scale_src[0]).startswith("UsdPrimvarReader"):
                self.tint = self.reader(scale_src[0])
                self.color_map.scale[:] = 1  # the tint is the scale; the texture is baked untinted
        elif shader_id(src[0]).startswith("UsdPrimvarReader"):
            self.tint = self.reader(src[0])
            self.color = np.ones(3, np.float32)
        else:
            self.why = f"diffuseColor from {shader_id(src[0])}"
            return
        for name in ("roughness", "metallic"):
            inp = surface.GetInput(name)
            s = source_of(inp)
            if s and shader_id(s[0]) == "UsdUVTexture":
                setattr(self, name + "_map", Map(s[0], s[1]))
            elif inp and inp.Get() is not None:
                setattr(self, name, float(inp.Get()))
        s = source_of(surface.GetInput("normal"))
        if s and shader_id(s[0]) == "UsdUVTexture":
            self.normal_map = Map(s[0], s[1])
        self.ok = True

    @staticmethod
    def reader(prim):
        sh = UsdShade.Shader(prim)
        fallback = sh.GetInput("fallback")
        return (str(sh.GetInput("varname").Get()), fallback.Get() if fallback else None, fallback.GetTypeName() if fallback else None)


def corner_values(primvar, counts, indices):
    """A primvar expanded to one value per face corner."""
    vals = np.array(primvar.Get(), np.float64)
    idx = primvar.GetIndicesAttr().Get() if primvar.IsIndexed() else None
    interp = primvar.GetInterpolation()
    n_corners = len(indices)
    if interp == "faceVarying":
        at = np.arange(n_corners)
    elif interp in ("vertex", "varying"):
        at = indices
    elif interp == "uniform":
        at = np.repeat(np.arange(len(counts)), counts)
    else:
        at = np.zeros(n_corners, int)
    if idx is not None:
        at = np.array(idx)[at]
    return vals[at]


class MeshItem:
    def __init__(self, prim, look_index):
        self.prim = prim
        self.look = look_index
        mesh = UsdGeom.Mesh(prim)
        self.counts = np.array(mesh.GetFaceVertexCountsAttr().Get(), np.int64)
        self.indices = np.array(mesh.GetFaceVertexIndicesAttr().Get(), np.int64)
        pts = np.array(mesh.GetPointsAttr().Get(), np.float64)
        xf = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), np.float64)
        self.points = (np.c_[pts, np.ones(len(pts))] @ xf)[:, :3]
        st = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
        self.st = corner_values(st, self.counts, self.indices) if st and st.HasValue() else np.zeros((len(self.indices), 2))
        # the layer and spec to write the atlas's st into: the strongest one authoring st or points
        self.spec = None
        for spec in prim.GetPrimStack():
            if "primvars:st" in spec.attributes or "points" in spec.attributes:
                self.spec = spec
                break


def collect(stage, args):
    looks, meshes, seen, skipped = [], [], {}, {}
    look_of = {}
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or not UsdGeom.Imageable(prim).ComputeVisibility() == "inherited":
            continue
        if UsdGeom.Imageable(prim).ComputePurpose() in ("guide", "proxy"):
            continue
        path = str(prim.GetPath())
        if not fnmatch.fnmatch(path, args.prims) or any(fnmatch.fnmatch(path, g) for g in args.exclude):
            continue
        material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        if not material:
            skipped[path] = "no material"
            continue
        mpath = str(material.GetPath())
        if any(fnmatch.fnmatch(mpath, g) for g in args.exclude):
            skipped[path] = "excluded material"
            continue
        if mpath not in look_of:
            look = Look(material)
            look_of[mpath] = len(looks) if look.ok else -1
            if look.ok:
                looks.append(look)
            else:
                print(f"  leaving {mpath} alone: {look.why}")
        if look_of[mpath] < 0:
            skipped[path] = "material left alone"
            continue
        item = MeshItem(prim, look_of[mpath])
        if not len(item.indices) or item.spec is None:
            continue
        key = (item.spec.layer.identifier, str(item.spec.path))
        if key in seen:  # one authored mesh placed twice: weathered once, as placed first
            seen[key].append(item)
            continue
        seen[key] = [item]
        meshes.append(item)
    return looks, meshes, seen, skipped


# ---------------------------------------------------------------- shape: sharp edges


def signed_edges(points, counts, indices, tol, face_weight, with_faces=False):
    """Every edge between two faces (vertices welded by position) with its signed bend in degrees (+ convex, - concave),
    and open edges (a sheet's rim) as a 60 degree convex bend: segment ends a, b and the bend, scaled by the lesser
    face_weight of its faces (how exposed they are: parts buried inside a shell add nothing)."""
    q = np.round(points / tol).astype(np.int64)
    _, weld = np.unique(q, axis=0, return_inverse=True)
    weld = weld.ravel()
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    tri, tri_face = [], []
    for k in range(1, counts.max() - 1):
        f = np.nonzero(counts > k + 1)[0]
        tri.append(np.stack([indices[starts[f]], indices[starts[f] + k], indices[starts[f] + k + 1]], 1))
        tri_face.append(f)
    tri, tri_face = np.concatenate(tri), np.concatenate(tri_face)
    P = points
    fn = np.cross(P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]])
    area2 = np.linalg.norm(fn, axis=1)
    fn = fn / np.maximum(area2, 1e-30)[:, None]
    centre = P[tri].mean(1)
    wt = weld[tri]
    n_w = int(weld.max()) + 1
    t_idx = np.nonzero(area2 > 1e-14)[0]
    ea = np.concatenate([wt[t_idx, 0], wt[t_idx, 1], wt[t_idx, 2]])
    eb = np.concatenate([wt[t_idx, 1], wt[t_idx, 2], wt[t_idx, 0]])
    ia = np.concatenate([tri[t_idx, 0], tri[t_idx, 1], tri[t_idx, 2]])
    ib = np.concatenate([tri[t_idx, 1], tri[t_idx, 2], tri[t_idx, 0]])
    owner = np.tile(t_idx, 3)
    lo, hi = np.minimum(ea, eb), np.maximum(ea, eb)
    keep = lo != hi
    key = lo[keep] * n_w + hi[keep]
    ia, ib, owner = ia[keep], ib[keep], owner[keep]
    order = np.argsort(key, kind="stable")
    key, ia, ib, owner = key[order], ia[order], ib[order], owner[order]
    _, first, count = np.unique(key, return_index=True, return_counts=True)
    two = first[count == 2]
    f1, f2 = owner[two], owner[two + 1]
    ang = np.degrees(np.arccos(np.clip((fn[f1] * fn[f2]).sum(1), -1, 1)))
    sign = np.where(((centre[f2] - centre[f1]) * fn[f1]).sum(1) < 0, 1.0, -1.0)
    bent = ang > 2  # polygon diagonals and near-flat steps add nothing
    one = first[count == 1]
    a = np.r_[P[ia[two]][bent], P[ia[one]]]
    b = np.r_[P[ib[two]][bent], P[ib[one]]]
    w2 = np.minimum(face_weight[tri_face[f1]], face_weight[tri_face[f2]])
    w1 = face_weight[tri_face[owner[one]]]
    bend = np.r_[(sign * ang * w2)[bent], 60.0 * w1]
    if with_faces:
        owners = np.r_[np.stack([tri_face[f1[bent]], tri_face[f2[bent]]], 1),
                       np.stack([tri_face[owner[one]], tri_face[owner[one]]], 1)]
        return a, b, bend, owners
    return a, b, bend


def incident_edge_distance(pos, face_ids, edges, min_bend=20):
    """Exact distance only to sharp edges owned by each sampled surface face.

    Internal edges cannot stamp through another surface, even inside one mesh.
    Polygon triangulation diagonals were removed by signed_edges before this.
    """
    a, b, bend, owners = edges
    keep = bend >= min_bend
    a, b, owners = a[keep], b[keep], owners[keep]
    if not len(a):
        return np.full(len(pos), np.inf, np.float32)
    pairs = np.unique(np.stack([owners.ravel(), np.repeat(np.arange(len(a)), 2)], 1), axis=0)
    nface = max(int(face_ids.max()) + 1, int(owners.max()) + 1)
    counts = np.bincount(pairs[:, 0], minlength=nface)
    table = np.full((nface, max(int(counts.max()), 1)), -1, int)
    slots = np.arange(len(pairs)) - np.repeat(np.cumsum(counts) - counts, counts)
    table[pairs[:, 0], slots] = pairs[:, 1]
    out = np.full(len(pos), np.inf, np.float32)
    for start in range(0, len(pos), 50000):
        q = pos[start:start+50000]
        ids = table[face_ids[start:start+len(q)]]
        safe = np.maximum(ids, 0)
        delta = q[:, None, :] - a[safe]
        ab = b[safe] - a[safe]
        t = np.clip((delta * ab).sum(2) / np.maximum((ab**2).sum(2), 1e-20), 0, 1)
        d = np.sqrt(((delta - ab * t[..., None])**2).sum(2))
        d[ids < 0] = np.inf
        out[start:start+len(q)] = d.min(1)
    return out


def bounded_strip_width(inradius, footprint, requested):
    """Keep a bevel-cap face's centre clean, including coverage AA support."""
    return np.minimum(requested, .25 * inradius), inradius > .9 * footprint


def edge_strip(distance, pos, amount, seed, width=0.0018, footprint=0.0003, coverage_fraction=1.0):
    """Crisp scraped edge lines, interrupted by angular notches along the edge.

    Coarse triangular waves alter width only inside a bounded physical strip;
    they never scatter rounded islands across central faces.
    """
    direction = np.array([.71, -.39, .58])
    phase = pos @ direction / .018 + seed * .173
    triangle = 1 - np.abs(2 * (phase % 1) - 1)
    notch = np.clip((triangle - .65) / .15, 0, 1)
    w = width * (.65 + .65 * amount) * (1 - .8 * notch)
    active = np.ones(len(pos), bool)
    if coverage_fraction < 1:
        # Short tapered scrape runs rather than a nearly continuous painted border.
        phase = pos @ direction / .035 + seed * .173
        f = phase % 1
        span = coverage_fraction * (.5 + .5 * amount)
        active = (f < span) & (amount > 0)
        taper = np.clip(np.minimum(f, span - f) / .07, 0, 1)
        w *= taper
    coverage = np.clip((w - distance) / np.maximum(footprint, .00015) + .5, 0, 1)
    gap = ((np.floor(phase / 2) * 17 + seed) % 13) < (1.5 - amount)
    coverage *= (~gap) * active * (amount > 0)
    lip_width = np.minimum(.00025, np.asarray(width) * .3)
    lip = np.clip((w + lip_width - distance) / np.maximum(footprint, .00015) + .5, 0, 1) * (1 - coverage)
    return coverage, lip * (~gap) * active * (amount > 0)


def curvature_field(texel_pos, edges, sigma, lo, hi):
    """Signed bend per unit length around each texel, in degrees: each edge's bend spread by a Gaussian of size sigma.
    A lone 90 degree corner reads 90 on it (falling to 0 a few sigma away); a tessellated fillet adds up its steps to the
    same; ribs and grooves (convex and concave side by side) cancel. Splatted into a voxel grid and blurred."""
    a, b, bend = edges
    voxel = max(sigma / 2.5, float((hi - lo).max()) / 500)
    pad = 4 * sigma
    origin = lo - pad
    shape = np.ceil((hi - lo + 2 * pad) / voxel).astype(int) + 1
    grid = np.zeros(shape, np.float32)
    seg = b - a
    length = np.linalg.norm(seg, axis=1)
    n = np.maximum(1, np.ceil(length / (voxel / 2)).astype(np.int64))
    rep = np.repeat(np.arange(len(a)), n)
    t = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + 0.5) / np.repeat(n, n)
    samples = a[rep] + seg[rep] * t[:, None]
    weight = (bend * length / n)[rep]  # degrees x metres of edge
    cell = np.clip(np.round((samples - origin) / voxel).astype(int), 0, shape - 1)
    np.add.at(grid, (cell[:, 0], cell[:, 1], cell[:, 2]), weight.astype(np.float32))
    grid = ndimage.gaussian_filter(grid, sigma / voxel, mode="constant", truncate=3.0)
    # the blurred grid is sum(bend x length x gaussian density x voxel^3); along a line the density integrates to 1 / (2 pi sigma^2)
    grid *= 2 * math.pi * sigma**2 / voxel**3
    coords = ((texel_pos - origin) / voxel).T
    return ndimage.map_coordinates(grid, coords, order=1, mode="nearest").astype(np.float32)


# ---------------------------------------------------------------- scratches


def scratch_planes(lo, hi, texel_m, amount, rng, max_length=0.09):
    """One scratch image per axis plane over the model's box (metres per pixel = texel_m)."""
    planes = []
    for axis in range(3):
        a1, a2 = [i for i in range(3) if i != axis]
        ext = hi[[a1, a2]] - lo[[a1, a2]]
        res = max(texel_m, float(ext.max()) / 4096)
        w, h = (np.ceil(ext / res).astype(int) + 2).tolist()
        img = Image.new("L", (w, h), 0)
        draw = ImageDraw.Draw(img)
        count = int(amount * 900 * float(ext[0] * ext[1]))
        for _ in range(count):
            x, y = rng.uniform(0, w), rng.uniform(0, h)
            ang = rng.uniform(0, math.pi) if rng.uniform() < 0.5 else rng.normal(0.3, 0.25)  # many run roughly one way
            length = rng.uniform(0.015, max_length) / res
            bend = rng.normal(0, 0.15)
            pts = []
            for s in np.linspace(0, 1, 5):
                a = ang + bend * s
                pts.append((x + math.cos(a) * length * s, y + math.sin(a) * length * s))
            width = max(1, int(round(rng.uniform(0.0012, 0.003) / res)))
            draw.line(pts, fill=int(rng.uniform(120, 255)), width=width)
        planes.append((a1, a2, res, np.asarray(img, np.float32) / 255))
    return planes


def scratches_at(pos, normal, lo, planes):
    out = np.zeros(len(pos), np.float32)
    weights = np.abs(normal) ** 4
    weights /= np.maximum(weights.sum(1, keepdims=True), 1e-6)
    for axis, (a1, a2, res, img) in enumerate(planes):
        x = np.clip(((pos[:, a1] - lo[a1]) / res).astype(np.int64), 0, img.shape[1] - 1)
        y = np.clip(((pos[:, a2] - lo[a2]) / res).astype(np.int64), 0, img.shape[0] - 1)
        out += weights[:, axis] * img[y, x]
    return out


# ---------------------------------------------------------------- tangent frames


def face_frames(points, counts, indices, uv):
    """Each face's tangent (along +u), bitangent (along +v) and normal, from its first triangle."""
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    i0, i1, i2 = starts, starts + 1, starts + 2
    p0, p1, p2 = points[indices[i0]], points[indices[i1]], points[indices[i2]]
    t0, t1, t2 = uv[i0], uv[i1], uv[i2]
    e1, e2 = p1 - p0, p2 - p0
    d1, d2 = t1 - t0, t2 - t0
    n = np.cross(e1, e2)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    det = np.where(np.abs(det) < 1e-20, 1e-20, det)
    T = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) / det[:, None]
    B = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) / det[:, None]
    T -= n * (T * n).sum(1, keepdims=True)
    B -= n * (B * n).sum(1, keepdims=True)
    T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-20)
    B /= np.maximum(np.linalg.norm(B, axis=1, keepdims=True), 1e-20)
    return T.astype(np.float32), B.astype(np.float32), n.astype(np.float32)


# ---------------------------------------------------------------- zones


def zone_scales(args, texel_face, texel_st, face_mesh, meshes, looks):
    keys = ("wear", "grime", "dust", "scratch", "light")
    scale = {k: np.ones(len(texel_face), np.float32) for k in keys}
    scale["profile"] = np.zeros(len(texel_face), np.int8)
    mesh_paths = [str(m.prim.GetPath()) for m in meshes]
    for spec in args.zone:
        conds, mults = {}, {}
        for part in spec.split(","):
            k, v = part.split("=", 1)
            k = k.strip()
            (mults if k in keys else conds)[k] = v.strip()
        hit = np.ones(len(texel_face), bool)
        if "mesh" in conds:
            ok = np.array([fnmatch.fnmatch(p, conds["mesh"]) for p in mesh_paths])
            hit &= ok[face_mesh[texel_face]]
        if "material" in conds:
            ok = np.array([fnmatch.fnmatch(str(looks[m.look].path), conds["material"]) for m in meshes])
            hit &= ok[face_mesh[texel_face]]
        for axis, name in ((0, "st_u"), (1, "st_v")):
            if name in conds:
                lo, hi = (float(x) for x in conds[name].split(":"))
                hit &= (texel_st[:, axis] >= lo) & (texel_st[:, axis] <= hi)
        unknown = set(conds) - {"mesh", "material", "st_u", "st_v", "profile"}
        if unknown:
            raise SystemExit(f"--zone {spec!r}: unknown keys {sorted(unknown)}")
        if "profile" in conds:
            profiles = {"default": 0, "painted-metal": 1, "plastic": 2, "rubber": 3}
            if conds["profile"] not in profiles:
                raise SystemExit(f"unknown weathering profile: {conds['profile']}")
            scale["profile"][hit] = profiles[conds["profile"]]
        for k, v in mults.items():
            value = float(v)
            if not np.isfinite(value) or value < 0:
                raise SystemExit(f"zone multiplier {k} must be finite and nonnegative")
            scale[k][hit] *= value
    return scale


# ---------------------------------------------------------------- main


def weather(args):
    t_start = time.time()
    timing = {}
    src = Path(args.usd).resolve()
    if args.in_place:
        root_path = src
    else:
        out = Path(args.out).resolve()
        if out == src.parent or out.is_relative_to(src.parent) or src.parent.is_relative_to(out):
            raise SystemExit("--out must be separate from the input folder")
        if out.exists():
            raise SystemExit(f"output already exists: {out}; choose a new folder")
        shutil.copytree(src.parent, out, copy_function=shutil.copyfile)
        root_path = out / src.name
    out_dir = root_path.parent
    stage, root = open_stage(root_path, args.sublayer)
    mpu = UsdGeom.GetStageMetersPerUnit(stage) or 1.0
    up = "xyz".index((args.up or UsdGeom.GetStageUpAxis(stage)).lower())
    looks, meshes, instances, skipped = collect(stage, args)
    if not meshes:
        raise SystemExit("no meshes to weather")
    for item in meshes:
        layer = item.spec.layer
        if not Path(layer.realPath).resolve().is_relative_to(out_dir):
            raise SystemExit(f"{item.prim.GetPath()}'s points live in {layer.realPath}, outside {out_dir}: copy that model in first")
    print(f"weathering {len(meshes)} meshes ({sum(len(v) for v in instances.values())} placed), {len(looks)} materials; left alone: {len(skipped)}")

    # one concatenated model, in metres
    points = np.concatenate([m.points for m in meshes]) * mpu
    offs = np.cumsum([0] + [len(m.points) for m in meshes])[:-1]
    counts = np.concatenate([m.counts for m in meshes])
    indices = np.concatenate([m.indices + o for m, o in zip(meshes, offs)])
    corner_st = np.concatenate([m.st for m in meshes])
    mesh_faces = np.array([len(m.counts) for m in meshes])
    face_mesh = np.repeat(np.arange(len(meshes)), mesh_faces)
    face_look = np.array([m.look for m in meshes])[face_mesh]
    lo, hi = points.min(0), points.max(0)
    diag = float(np.linalg.norm(hi - lo))

    # ---- Blender: atlas and bakes
    t = time.time()
    size = args.size
    with tempfile.TemporaryDirectory() as tmp:
        bake_path = Path(args.keep_bake) if args.keep_bake else Path(tmp) / "bake.npz"
        digest = hashlib.sha256()
        for array in (points, counts, indices, corner_st, mesh_faces):
            digest.update(np.ascontiguousarray(array).tobytes())
        digest.update(json.dumps([size, args.samples, args.grime_width]).encode())
        # Compression changes storage only, not bake math. Canonicalize that
        # spelling so existing uncompressed caches keep their exact signature.
        bake_code = (HERE / "weather_model_blender.py").read_bytes()
        digest.update(bake_code.replace(b"np.savez_compressed(", b"np.savez("))
        signature = digest.hexdigest()
        if bake_path.exists():
            with np.load(bake_path) as cached:
                if "signature" not in cached or str(cached["signature"]) != signature:
                    raise SystemExit("bake cache does not match geometry/UVs/settings; choose a new --keep-bake path")
        else:
            bake_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(Path(tmp) / "in.npz", points=points, counts=counts, indices=indices, corner_st=corner_st, mesh_faces=mesh_faces)
            cmd = [args.blender, "-b", "--threads", str(args.threads), "--factory-startup", "--python", str(HERE / "weather_model_blender.py"), "--",
                   str(Path(tmp) / "in.npz"), str(bake_path), str(size), str(args.samples),
                   str(args.grime_width), str(args.grime_width * 5), "1.5"]
            run = subprocess.run(cmd, capture_output=True, text=True)
            if run.returncode != 0 or not bake_path.exists():
                print(run.stdout[-3000:], run.stderr[-3000:], file=sys.stderr)
                raise SystemExit("the Blender bake failed")
            with np.load(bake_path) as baked:
                payload = dict(baked)
            np.savez_compressed(bake_path, **payload, signature=signature)
        with np.load(bake_path) as baked:
            bake = dict(baked)
    timing["blender (unwrap + bake)"] = time.time() - t

    t = time.time()
    ao_img = bake["ao"]
    missing = np.isnan(ao_img[..., 0])
    if missing.any() and (~missing).any():
        _, (ay, ax) = ndimage.distance_transform_edt(missing, return_indices=True)
        ao_img = ao_img[ay, ax]
    bake["ao"] = np.nan_to_num(ao_img, nan=1.0)
    face_img = bake["face"]
    valid = (face_img >= 0) & (face_img < len(counts))
    if not valid.any():
        raise SystemExit("Blender bake contains no covered faces")
    vy, vx = np.nonzero(valid)
    texel_face = face_img[valid].astype(np.int64)
    pos = bake["position"][valid].astype(np.float64)
    nrm = bake["normal"][valid]
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-6)
    tst = bake["st"][valid].astype(np.float64)
    ao_near, ao_far = bake["ao"][valid, 0], bake["ao"][valid, 1]
    uv = bake["uv"]
    n_tex = len(texel_face)
    # metres per texel, from the surface's area over the texels covering it
    tri_area = 0.0
    face_area = np.zeros(len(counts))
    face_uv_area = np.zeros(len(counts))
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    for k in range(1, counts.max() - 1):
        f = np.nonzero(counts > k + 1)[0]
        p0, p1, p2 = points[indices[starts[f]]], points[indices[starts[f] + k]], points[indices[starts[f] + k + 1]]
        area = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
        tri_area += area.sum()
        face_area[f] += area
        u0, u1, u2 = uv[starts[f]], uv[starts[f] + k], uv[starts[f] + k + 1]
        a, b = u1 - u0, u2 - u0
        face_uv_area[f] += .5 * np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    texel_m = math.sqrt(tri_area / max(n_tex, 1))
    next_corner = np.arange(len(indices)) + 1
    next_corner[starts + counts - 1] = starts
    lengths = np.linalg.norm(points[indices[next_corner]] - points[indices], axis=1)
    perimeter = np.add.reduceat(lengths, starts)
    face_inradius = 2 * face_area / np.maximum(perimeter, 1e-15)
    face_footprint = np.sqrt(face_area / np.maximum(face_uv_area, 1e-18)) / size
    face_footprint = np.where(face_uv_area > 1e-15, face_footprint, texel_m)
    print(f"atlas {size}px: {n_tex / size**2:.0%} covered, {texel_m * 1000:.2f} mm a texel over {tri_area:.2f} m²")

    # ---- the clean look, per texel
    albedo = np.zeros((n_tex, 3), np.float32)
    rough = np.zeros(n_tex, np.float32)
    metal = np.zeros(n_tex, np.float32)
    tnormal = np.zeros((n_tex, 3), np.float32)
    tnormal[:, 2] = 1
    texel_look = face_look[texel_face]
    tinted = np.zeros(n_tex, bool)
    T_new, B_new, N_f = face_frames(points, counts, indices, uv.astype(np.float64))
    T_old, B_old, _ = face_frames(points, counts, indices, corner_st)
    for li, look in enumerate(looks):
        sel = np.nonzero(texel_look == li)[0]
        if not len(sel):
            continue
        st = tst[sel]
        albedo[sel] = look.color_map.sample(st)[:, :3] if look.color_map else look.color
        rough[sel] = look.roughness_map.channel(st) if look.roughness_map else look.roughness
        metal[sel] = look.metallic_map.channel(st) if look.metallic_map else look.metallic
        if look.tint is not None and args.bake_tint:
            albedo[sel] *= np.array(look.tint[1] if look.tint[1] is not None else (1, 1, 1), np.float32)
        elif look.tint is not None:
            tinted[sel] = True
            albedo[sel] *= args.tint_headroom
        if look.normal_map:
            n = look.normal_map.sample(st, decode_srgb=False)[:, :3]
            f = texel_face[sel]
            world = T_old[f] * n[:, :1] + B_old[f] * n[:, 1:2] + N_f[f] * n[:, 2:3]
            world /= np.maximum(np.linalg.norm(world, axis=1, keepdims=True), 1e-6)
            tnormal[sel] = np.stack([(world * T_new[f]).sum(1), (world * B_new[f]).sum(1), (world * N_f[f]).sum(1)], 1)
    timing["clean look"] = time.time() - t

    # ---- shape masks
    t = time.time()
    # how exposed each face is (its texels' far occlusion against the model's open surfaces): CAD parts buried in a shell weigh nothing
    open_far = max(float(np.percentile(ao_far, 90)), 1e-3)
    n_per_face = np.bincount(texel_face, minlength=len(counts))
    face_ao = np.bincount(texel_face, ao_far, minlength=len(counts)) / np.maximum(n_per_face, 1)
    face_weight = np.where(n_per_face > 0, np.clip(face_ao / open_far * 1.6 - 0.2, 0, 1), 0.5)
    edges = signed_edges(points, counts, indices, diag * 1e-6, face_weight)
    # bend per unit length at a quarter of the edge width (chips) and half the grime width (cavities); a 90 degree corner reads 1
    curve = curvature_field(pos, edges, args.edge_width / 4, lo, hi) / 90
    convex = np.clip(curve, 0, 1)
    concave = np.clip(-curvature_field(pos, edges, args.grime_width / 2, lo, hi) / 90, 0, 1)
    timing["edges"] = time.time() - t

    t = time.time()
    noise = Noise3(args.seed)
    ns = args.noise_scale
    n_big = noise.fbm(pos / (ns * 2.5), 3)
    n_mid = Noise3(args.seed + 1).fbm(pos / ns, 4)
    n_fine = Noise3(args.seed + 2)(pos / (ns * 0.25)) * 1.6
    timing["noise"] = time.time() - t

    t = time.time()
    zs = zone_scales(args, texel_face, tst, face_mesh, meshes, looks)
    under = rgb(args.underlayer_color)
    grime_c = rgb(args.grime_color)
    dust_c = rgb(args.dust_color)

    # edge wear: a chip where the edge's falloff, broken by noise, clears a threshold the amount lowers
    wear_amt = np.clip(args.wear * zs["wear"], 0, 1)
    # only on corners (a 90 degree corner reads 1; a wide cylinder's facets about 0.3), noise choosing which stretches chip
    on_corner = smoothstep(0.35, 0.5, convex)
    field = convex + 0.35 * n_mid + 0.12 * n_fine
    thr = 1.25 - 0.8 * wear_amt
    breakup = smoothstep(0.7 - 1.1 * wear_amt, 1.05 - 1.1 * wear_amt, n_mid)
    chips = smoothstep(thr, thr + 0.04, field) * on_corner * breakup * (wear_amt > 0)
    lip = np.clip(smoothstep(thr - 0.12, thr, field) * on_corner - chips, 0, 1) * (wear_amt > 0)
    lip *= breakup
    rim = smoothstep(0.55, 0.95, convex) * np.clip(0.7 + 0.5 * n_fine, 0, 1)  # the crest of a corner

    # grime: concave edges and occlusion, gathered in noisy patches
    grime_amt = np.clip(args.grime * zs["grime"], 0, 1)
    # occlusion is judged against the model's own open surfaces (its 90th percentile), since the bake reads a little dark everywhere
    open_near, open_far = np.percentile(ao_near, 90), np.percentile(ao_far, 90)
    crevice = smoothstep(0.55 * open_near, 0.1 * open_near, ao_near)
    hollow = smoothstep(0.6 * open_far, 0.1 * open_far, ao_far)
    cavity = np.clip(np.maximum(concave, crevice) + 0.3 * hollow, 0, 1)
    grime = cavity * np.clip(0.7 + 0.35 * n_big + 0.15 * n_fine, 0, 1.3)
    grime = smoothstep(1 - grime_amt, 1.3 - 0.6 * grime_amt, grime) * (grime_amt > 0)
    if args.road_grime > 0:
        # road spray: dirt thrown up by the wheels, thickest at the bottom and fading out by --road-height, in streaky patches
        height = (pos[:, up] - lo[up]) / max(args.road_height, 1e-6)
        streak = np.clip(0.55 + 0.45 * n_big + 0.25 * n_mid, 0, 1)
        road = smoothstep(1.0, 0.15, height) * streak * np.clip(args.road_grime * zs["grime"], 0, 1)
        grime = np.maximum(grime, road)

    # dust on what faces up
    dust_amt = np.clip(args.dust * zs["dust"], 0, 1)
    facing_up = np.clip(nrm[:, up], 0, 1) ** 2
    dust = facing_up * smoothstep(1.4 - 1.6 * dust_amt, 1.8 - 1.2 * dust_amt, n_mid + 0.4 * n_fine) * 0.4 * (dust_amt > 0)

    # scratches
    scr_amt = np.clip(args.scratch * zs["scratch"], 0, 1)
    if args.scratch > 0:
        planes = scratch_planes(lo, hi, texel_m, args.scratch, np.random.default_rng(args.seed))
        scratch = scratches_at(pos, nrm, lo, planes) * np.clip(zs["scratch"], 0, 1) * smoothstep(-0.6, 0.4, n_big)
    else:
        scratch = np.zeros(n_tex, np.float32)

    # Material-aware profiles are explicit: dark colour alone cannot distinguish
    # coated metal from rubber. Keep default/white-shell behaviour untouched.
    profile = zs["profile"]
    special = (profile > 0) | args.edge_only
    distances = np.full(n_tex, np.inf, np.float32)
    if np.any(special):
        face_offsets = np.cumsum([0] + [len(m.counts) for m in meshes])
        for mi, mesh in enumerate(meshes):
            select = special & (face_mesh[texel_face] == mi)
            if not select.any():
                continue
            local_edges = signed_edges(mesh.points * mpu, mesh.counts, mesh.indices,
                diag * 1e-6, np.ones(len(mesh.counts)), with_faces=True)
            distances[select] = incident_edge_distance(pos[select],
                texel_face[select] - face_offsets[mi], local_edges)
        # Tiny triangular bevel caps used to fill completely where edge strips
        # overlap. Cap strip width to25%of face inradius; skip unresolved caps.
        strip_width, resolved = bounded_strip_width(face_inradius[texel_face],
            face_footprint[texel_face], args.profile_edge_width)
        nick, boundary = edge_strip(distances, pos, wear_amt, args.seed, strip_width,
                                    face_footprint[texel_face], args.edge_coverage)
        nick *= resolved
        boundary *= resolved
        chips[special] = nick[special]
        lip[special] = boundary[special]
        rim[special] = 0
        # Sparse directional face scuffs, 1.5–5 cm long, preferentially exposed.
        scuff_planes = scratch_planes(lo, hi, texel_m, 0.65, np.random.default_rng(args.seed + 37), max_length=0.05)
        scuff = scratches_at(pos, nrm, lo, scuff_planes)
        scuff = smoothstep(0.08, 0.18, scuff) * smoothstep(-0.15, 0.15, n_big)
        scuff *= np.clip(ao_far / max(open_far, 1e-3), 0, 1)
        scratch[special] = scuff[special]
        scr_amt[special] = np.sqrt(scr_amt[special])
        dust[special] *= 0.2
        rubber = profile == 3
        chips[rubber] = 0
        lip[rubber] = 0

    if args.edge_only:
        grime.fill(0)
        dust.fill(0)

    if args.debug_masks:
        debug = Path(args.debug_masks)
        debug.mkdir(parents=True, exist_ok=True)
        sample = np.arange(0, n_tex, 8)
        np.savez_compressed(debug / "masks.npz", position=pos[sample],
            normal=nrm[sample], albedo=albedo[sample], chips=chips[sample],
            scratch=(scratch * scr_amt)[sample], profile=profile[sample],
            edge_distance=distances[sample])
        _, (fill_y, fill_x) = ndimage.distance_transform_edt(~valid, return_indices=True)
        for name, values in [("chips", chips), ("scuffs", scratch * scr_amt),
                              ("edge_strip", (distances < args.profile_edge_width).astype(float))]:
            mask = np.zeros((size, size), np.uint8)
            mask[vy, vx] = (np.clip(values, 0, 1) * 255).astype(np.uint8)
            # Match production texture padding; black UV-island gutters made the
            # old CPU proof look artificially chopped at every atlas seam.
            mask = mask[fill_y, fill_x]
            Image.fromarray(mask).save(debug / (name + ".png"))

    # ---- composite
    a = albedo.copy()
    under_t = np.where(tinted[:, None], np.float32(1.0), under)  # under a tint, chips are the tint itself, lighter than the paint
    under_t = np.broadcast_to(under_t, albedo.shape).copy()
    under_t[profile == 1] = rgb("168,170,172")
    under_t[profile == 2] = np.minimum(albedo[profile == 2] * 1.8 + 0.012, 0.1)
    under_t[profile == 3] = np.minimum(albedo[profile == 3] * 1.3 + 0.006, 0.035)
    light = np.clip(args.edge_light * zs["light"], 0, 1)
    a = edge_highlight(a, rim, light, wear_amt, breakup)
    a = a * (1 - 0.45 * lip)[:, None]
    a = a + (under_t - a) * chips[:, None]
    a = a + (under_t - a) * (0.85 * scratch * scr_amt)[:, None]
    a = a + (a * grime_c / np.maximum(grime_c.max(), 1e-3) * 0.25 + grime_c * 0.75 - a) * (0.65 * grime)[:, None]
    a = a + (dust_c - a) * (0.8 * dust)[:, None]
    r = rough.copy()
    r = r + (args.underlayer_roughness - r) * chips
    r = np.clip(r + 0.25 * scratch * scr_amt + 0.3 * grime, 0.04, 1)
    r = r + (0.92 - r) * dust
    m = metal + (args.underlayer_metallic - metal) * chips
    m[profile == 1] = metal[profile == 1] + (0.6 - metal[profile == 1]) * chips[profile == 1]
    m[(profile == 2) | (profile == 3)] = 0
    r[profile == 3] = np.maximum(r[profile == 3], 0.8)
    m = m * (1 - dust) * (1 - 0.7 * grime)

    # Explicit exception to edge-only: Jeff requested patchy rubber dirt while
    # keeping other surfaces clean. This path changes no normals or metalness.
    rubber = profile == 3
    if args.rubber_patches > 0 and rubber.any():
        a[rubber], r[rubber] = rubber_patch_response(a[rubber], r[rubber],
            n_mid[rubber], n_big[rubber], args.rubber_patches)

    # normal tweak: chips and scratches sunk below the paint, as a height field in texel space
    if args.normal_strength > 0:
        height_img = np.zeros((size, size), np.float32)
        height_img[vy, vx] = -(0.5 * chips + 0.6 * scratch * scr_amt)
        known = np.zeros((size, size), bool)
        known[vy, vx] = True
        dx = np.zeros_like(height_img)
        dy = np.zeros_like(height_img)
        ok_x = known[:, 2:] & known[:, :-2]
        dx[:, 1:-1] = np.where(ok_x, (height_img[:, 2:] - height_img[:, :-2]) / 2, 0)
        ok_y = known[2:, :] & known[:-2, :]
        dy[1:-1, :] = np.where(ok_y, (height_img[2:, :] - height_img[:-2, :]) / 2, 0)
        # paint about 0.4 mm thick over a texel: slope = depth / texel size
        s = args.normal_strength * 0.4e-3 / texel_m * 2
        tn = blend_relief_normal(tnormal, dx[vy, vx], dy[vy, vx], s)
    else:
        tn = tnormal
    timing["composite"] = time.time() - t

    # ---- write textures, filled past the islands so mips and filtering don't bleed the background in
    t = time.time()
    _, (iy, ix) = ndimage.distance_transform_edt(~valid, return_indices=True)
    tex_dir = out_dir / args.textures_dir
    tex_dir.mkdir(exist_ok=True)
    index_img = np.full((size, size), -1, np.int64)
    index_img[vy, vx] = np.arange(n_tex)
    fill = index_img[iy, ix]

    def save(values, name):
        img = values[fill].reshape(size, size, -1)
        Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8).squeeze()).save(tex_dir / name)

    save(linear_to_srgb(a), "weathered_albedo.png")
    save(np.stack([np.ones(n_tex, np.float32), r, m], 1), "weathered_orm.png")
    save(r, "weathered_roughness.png")
    save(tn * 0.5 + 0.5, "weathered_normal.png")
    timing["textures"] = time.time() - t

    # ---- the atlas into the meshes, and their materials
    t = time.time()
    uv_offs = np.cumsum([0] + [len(m.indices) for m in meshes])
    touched = set()
    for i, item in enumerate(meshes):
        st = uv[uv_offs[i] : uv_offs[i + 1]].astype(np.float32)
        spec = item.spec
        layer = spec.layer
        if "primvars:st" in spec.attributes:
            spec.RemoveProperty(spec.attributes["primvars:st"])
        attr = Sdf.AttributeSpec(spec, "primvars:st", Sdf.ValueTypeNames.TexCoord2fArray)
        attr.default = Vt.Vec2fArray.FromNumpy(st)
        attr.SetInfo("interpolation", "faceVarying")
        for s in item.prim.GetPrimStack():
            if "primvars:st:indices" in s.attributes and Path(s.layer.realPath or "").resolve().is_relative_to(out_dir):
                s.RemoveProperty(s.attributes["primvars:st:indices"])
                touched.add(s.layer)
        touched.add(layer)
    rel_tex = os.path.relpath(tex_dir, out_dir)
    if args.bake_tint:
        for look in looks:
            look.tint = None
    rewritten = rewrite_materials(stage, root, looks, meshes, instances, rel_tex)
    for layer in touched | {root}:
        layer.Save()
    if not args.keep_textures:
        prune_textures(root_path, args.sublayer, out_dir, rewritten)
    timing["usd"] = time.time() - t
    timing["total"] = time.time() - t_start
    report = {
        "source": str(src), "output": str(root_path), "bake_signature": signature,
        "meshes": len(meshes), "materials": len(looks), "skipped": skipped,
        "atlas_size": size, "atlas_coverage": n_tex / size**2, "texel_m": texel_m,
        "surface_fraction": {"chips_over_half": float(np.mean(chips > 0.5)),
                             "grime_over_015": float(np.mean(grime > 0.15)),
                             "scratches_over_01": float(np.mean(scratch * scr_amt > 0.1))},
        "settings": vars(args), "timing_seconds": timing,
    }
    (out_dir / "weathering_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("timing: " + ", ".join(f"{k} {v:.1f}s" for k, v in timing.items()))
    return root_path, timing


def rewrite_materials(stage, root, looks, meshes, instances, rel_tex):
    """Each weathered mesh's material made to read the atlas: rewritten where it stands when every mesh bound to it is
    weathered and the root layer defines it, else a new <name>_weathered beside it bound to the weathered meshes."""
    weathered_paths = {str(m.prim.GetPath()) for ms in instances.values() for m in ms}
    users = {}
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Gprim):
            mat = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
            if mat:
                users.setdefault(str(mat.GetPath()), []).append(str(prim.GetPath()))
    old_textures = []
    for li, look in enumerate(looks):
        mpath = look.path
        spec = root.GetPrimAtPath(mpath)
        everyone = all(u in weathered_paths for u in users.get(str(mpath), []))
        in_place = everyone and spec is not None and spec.specifier == Sdf.SpecifierDef
        for mp in (look.color_map, look.roughness_map, look.metallic_map, look.normal_map):
            if mp is not None:
                old_textures.append(mp.file)
        if in_place:
            for name in [c.name for c in spec.nameChildren]:
                del spec.nameChildren[name]
            for prop in list(spec.properties):
                spec.RemoveProperty(prop)
            target = mpath
        else:
            target = mpath.GetParentPath().AppendChild(mpath.name + "_weathered")
        mat = UsdShade.Material.Define(stage, target)
        surf = UsdShade.Shader.Define(stage, target.AppendChild("PreviewSurface"))
        surf.CreateIdAttr("UsdPreviewSurface")
        mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), "surface")
        reader = UsdShade.Shader.Define(stage, target.AppendChild("st"))
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        reader_out = reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)

        def texture(name, file, space):
            tex = UsdShade.Shader.Define(stage, target.AppendChild(name))
            tex.CreateIdAttr("UsdUVTexture")
            tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(f"./{rel_tex}/{file}")
            tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(space)
            tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader_out)
            tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("clamp")
            tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("clamp")
            return tex

        albedo = texture("Albedo", "weathered_albedo.png", "sRGB")
        surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(albedo.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
        if look.tint is not None:
            varname, fallback, ftype = look.tint
            tint = UsdShade.Shader.Define(stage, target.AppendChild(varname))
            tint.CreateIdAttr("UsdPrimvarReader_float3")
            tint.CreateInput("varname", Sdf.ValueTypeNames.String).Set(varname)
            if fallback is not None:
                tint.CreateInput("fallback", Sdf.ValueTypeNames.Float3).Set(fallback)
            albedo.CreateInput("scale", Sdf.ValueTypeNames.Float4).ConnectToSource(tint.CreateOutput("result", Sdf.ValueTypeNames.Float3))
        orm = texture("Orm", "weathered_orm.png", "raw")
        surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(orm.CreateOutput("g", Sdf.ValueTypeNames.Float))
        surf.CreateInput("metallic", Sdf.ValueTypeNames.Float).ConnectToSource(orm.CreateOutput("b", Sdf.ValueTypeNames.Float))
        normal = texture("Normal", "weathered_normal.png", "raw")
        normal.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set((2, 2, 2, 1))
        normal.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set((-1, -1, -1, 0))
        surf.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(normal.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
        for name, (value, tname) in look.constants.items():
            if name != "opacity" or value < 0.999:
                surf.CreateInput(name, tname).Set(value)
        mat.GetPrim().SetDocumentation(f"{mpath.name}, weathered (weather_model.py): its look baked into one atlas with edge wear, grime, dust and scratches.")
        if not in_place:
            for item in (m for ms in instances.values() for m in ms if m.look == li):
                UsdShade.MaterialBindingAPI.Apply(item.prim).Bind(mat)
        print(f"  {mpath} -> {target}{' (in place)' if in_place else ''}")
    return old_textures


def prune_textures(root_path, sublayers, out_dir, old_textures):
    """Delete the old textures under OUT that no layer refers to any more."""
    layers, assets, _ = UsdUtils.ComputeAllDependencies(str(root_path))
    used = {Path(a).resolve() for a in assets}
    for f in set(old_textures):
        p = Path(f).resolve() if f else None
        if p and p.is_relative_to(out_dir) and p.exists() and p not in used:
            p.unlink()
            print(f"  removed unused {p.relative_to(out_dir)}")


def main(argv=None):
    weather(parse_args(argv))


if __name__ == "__main__":
    main()
