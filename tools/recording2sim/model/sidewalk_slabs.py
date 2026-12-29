"""Sidewalk looks: a Poly Haven concrete (CC0) laid as US poured slabs with a tooled joint every SLAB_M.

Each joint: a groove 13 mm wide, 6 mm deep, rounded edges, dirt packed in it (darker, rougher), and the edger's
smoother 4 cm strip either side. The groove's normal and the concrete's are combined by reoriented normal mapping
(not averaged). The concrete keeps its real size; the tile is the smallest one that repeats with both the
concrete and the slab grid (brushed 2.5 m + 1.5 m slabs -> 7.5 m), at most MAX_PX a side, one slight tint per slab.

Baked into the street looks' store (street_looks.OWN) as sidewalk_<look>_{color,normal,roughness}.jpg (normal:
OpenGL, raw; roughness: raw) + sidewalk_<look>.json, so street_looks' _own(f"sidewalk_{look}", tile_m) reads it.
The Poly Haven sources download on demand into ~/.cache/recording2sim/materials/polyhaven/ (never committed).

    python sidewalk_slabs.py [LOOK ...] [--slab 1.5] [--force]
    from sidewalk_slabs import SIDEWALK_LOOKS, bake, tile_m
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import urllib.request

import numpy as np
from PIL import Image

from street_looks import MAT, OWN

SRC = MAT / "polyhaven"
SLAB_M = 1.5  # the scene's sidewalk slabs (street_looks: "1.5 m scored joints")
MAX_PX = 4096
# look: the Poly Haven asset (CC0) and its listed real size in m
SIDEWALK_LOOKS = {
    "normal": {"asset": "brushed_concrete", "real_m": 2.5},
    "yellowish": {"asset": "concrete_floor_worn_02", "real_m": 2.0},
    "rough": {"asset": "concrete_floor_damaged_01", "real_m": 5.0},
}
GROOVE_HALF, GROOVE_FLOOR, GROOVE_DEPTH = 0.0065, 0.002, 0.006  # 13 mm wide, 4 mm rounded floor, 6 mm deep
EDGER_BAND, EDGER_LIP = 0.04, 0.0003  # the edger's smooth strip, and the faint ridge at its outer edge


def tile_m(real_m, slab_m=SLAB_M):
    """The smallest tile holding whole copies of the concrete and whole slabs."""
    k = next(k for k in range(1, 64) if abs(k * real_m / slab_m - round(k * real_m / slab_m)) < 1e-6)
    return k * real_m


def fetch(asset):
    """The asset's 2k diffuse (jpg), GL normal and roughness (png) from the Poly Haven API, cached in SRC."""
    SRC.mkdir(parents=True, exist_ok=True)
    get = lambda url: urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "recording2sim"}))
    files = json.load(get(f"https://api.polyhaven.com/files/{asset}"))
    paths = []
    for key, fmt in (("Diffuse", "jpg"), ("nor_gl", "png"), ("Rough", "png")):
        url = files[key]["2k"][fmt]["url"]
        path = SRC / url.rsplit("/", 1)[1]
        if not path.exists():
            path.write_bytes(get(url).read())
        paths.append(path)
    return paths


def _load(path, px, copies, gray=False):
    """The image at px a side (16-bit sources as 16-bit), tiled copies x copies, in 0-1."""
    im = Image.open(path)
    if gray:
        im = im.getchannel(0) if im.mode in ("RGB", "RGBA") else im
    else:
        im = im.convert("RGB")
    a = np.asarray(im.resize((px, px), Image.LANCZOS)).astype(np.float32)
    a /= 65535.0 if a.max() > 255 else 255.0
    return np.tile(a, (copies, copies) + ((1,) if a.ndim == 3 else ()))


def _srgb_to_lin(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _lin_to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def _height(d):
    """Groove + edger-lip height (m) at distance d (m) from the joint line."""
    t = np.clip((d - GROOVE_FLOOR) / (GROOVE_HALF - GROOVE_FLOOR), 0, 1)
    return -GROOVE_DEPTH * 0.5 * (1 + np.cos(np.pi * t)) + EDGER_LIP * np.exp(-0.5 * ((d - GROOVE_HALF - EDGER_BAND) / 0.002) ** 2)


def _joint_profile(n_px, px_m, slab_m):
    """Per pixel along one axis: box-filtered height and slope (9 sub-samples), groove depth fraction, edger band, dirt spill."""
    dist = lambda x: np.abs(x / slab_m - np.round(x / slab_m)) * slab_m
    d = dist((np.arange(n_px) + 0.5) / px_m)
    sub = (np.arange(n_px)[None, :] + (np.arange(9)[:, None] + 0.5) / 9) / px_m
    h_sub = _height(dist(sub))
    slope = np.gradient(h_sub, 1 / (9 * px_m), axis=0).mean(0)
    h = h_sub.mean(0)
    depth = np.clip(-h / GROOVE_DEPTH, 0, 1)
    band = np.clip((GROOVE_HALF + EDGER_BAND + 0.003 - d) / 0.003, 0, 1)
    spill = np.exp(-(np.maximum(d - GROOVE_HALF, 0) / 0.008) ** 2) * (d >= GROOVE_HALF)
    return h, slope, depth, band, spill


def _rnm(base, detail):
    """Reoriented normal mapping (Barre-Brisebois & Hill 2012): detail rotated onto base, both unit tangent-space normals."""
    t = base + np.array([0, 0, 1.0], np.float32)
    u = detail * np.array([-1, -1, 1.0], np.float32)
    r = t * (np.sum(t * u, -1, keepdims=True) / t[..., 2:3]) - u
    return r / np.linalg.norm(r, axis=-1, keepdims=True)


def bake(look, slab_m=SLAB_M, force=False):
    """Bake one look into OWN; returns its street_looks entry ({color, normal, roughness, tile_m})."""
    spec = SIDEWALK_LOOKS[look]
    tile = tile_m(spec["real_m"], slab_m)
    copies = round(tile / spec["real_m"])
    n_px = copies * (MAX_PX // copies)
    px_m = n_px / tile
    name = f"sidewalk_{look}"
    entry = {key: str(OWN / f"{name}_{key}.jpg") for key in ("color", "normal", "roughness")} | {"tile_m": tile}
    meta = {**spec, "slab_m": slab_m, "tile_m": tile, "px": n_px, "license": "CC0",
            "source": f"https://polyhaven.com/a/{spec['asset']}"}
    meta_path = OWN / f"{name}.json"
    if not force and meta_path.exists() and json.loads(meta_path.read_text()) == meta and Path(entry["color"]).exists():
        return entry
    diffuse, normal_gl, roughness = fetch(spec["asset"])
    albedo, normal = _load(diffuse, n_px // copies, copies), _load(normal_gl, n_px // copies, copies)
    rough = _load(roughness, n_px // copies, copies, gray=True)

    h_x, s_x, depth_x, band_x, spill_x = _joint_profile(n_px, px_m, slab_m)
    use_x = h_x[None, :] <= h_x[:, None]  # the lower of two crossing grooves owns the slope; rows run down (-v)
    groove_n = np.stack([np.where(use_x, -s_x[None, :], 0.0), np.where(use_x, 0.0, s_x[:, None]), np.ones((n_px, n_px))], -1)
    groove_n = (groove_n / np.linalg.norm(groove_n, axis=-1, keepdims=True)).astype(np.float32)
    depth, band, spill = (np.maximum(a[None, :], a[:, None]) for a in (depth_x, band_x, spill_x))

    detail = normal * 2 - 1
    keep = (1 - 0.55 * band - 0.25 * depth)[..., None]  # tooled surfaces keep less of the trowel/broom relief
    detail = detail * np.array([1, 1, 0], np.float32) * keep + np.array([0, 0, 1], np.float32) * detail[..., 2:3]
    n = _rnm(groove_n, detail / np.linalg.norm(detail, axis=-1, keepdims=True))

    slab = np.floor((np.arange(n_px) + 0.5) / px_m / slab_m).astype(int)
    per_slab = round(tile / slab_m)
    tints = 1 + np.random.default_rng(7).uniform(-0.05, 0.05, (per_slab, per_slab)).astype(np.float32)
    lin = _srgb_to_lin(albedo) * tints[slab[:, None], slab[None, :]][..., None]
    lin = lin * (1 + 0.04 * band * (1 - depth))[..., None]  # the edger strip a touch lighter
    lin = lin * (1 - (1 - np.array([0.40, 0.37, 0.33], np.float32)) * depth[..., None] ** 0.7)  # dirt packed in the joint
    lin = lin * (1 - 0.12 * spill)[..., None]  # and spilling onto the lip
    rough = np.clip(rough - 0.07 * band * (1 - depth) + 0.15 * depth, 0, 1)

    OWN.mkdir(parents=True, exist_ok=True)
    for key, img in (("color", _lin_to_srgb(lin)), ("normal", n * 0.5 + 0.5), ("roughness", rough)):
        Image.fromarray((img * 255 + 0.5).astype(np.uint8)).save(entry[key], quality=94)
    meta_path.write_text(json.dumps(meta, indent=1))
    return entry


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("looks", nargs="*", default=list(SIDEWALK_LOOKS))
    parser.add_argument("--slab", type=float, default=SLAB_M, help="slab size (joint spacing) in m")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    for look in args.looks:
        print(look, json.dumps(bake(look, args.slab, args.force)))
