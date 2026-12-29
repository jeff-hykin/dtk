"""Full 2K PBR sets for the ground and walls (albedo as detail, normal, roughness, AO; ambientCG, CC0), one shared set per
material in ~/.cache/recording2sim/materials/sets2k/<name>/, referenced by absolute path (never copied per piece).

The diffuse alone must already look right (the camera reads only a color texture times a tint today; normal and
roughness maps light up when it reads them), so each detail map has the AO and the normal map's relief baked in.

Ground sets are variation atlases: a g x g grid of cells, each one piece's worth of surface (a 1.5 m sidewalk slab, a
3 m road slab, 1 m of curb), cut from a different spot of the tileable source and given its own tone, roughness and
dirt (slabs: grime in the joints, a stain or a hairline crack on some; curbs: the gutter line). meta.json dirt_rank lists
the cells cleanest first, so a placed piece picks its cell from a world-scale dirt field (decals.py): one texture, every
piece different, dirt coherent over tens of metres. Wall sets tile at real scale with a faint periodic stain field.

    python surface_sets.py [--force] [--sheet out.jpg]
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

CACHE = Path.home() / ".cache" / "recording2sim" / "materials"
SRC = CACHE / "src2k"
SETS = CACHE / "sets2k"
SIDE = 2048
VERSION = 9

# name: ambientCG asset, metres its texture covers, atlas grid (cells per side) and metres per cell, or tile_m for a
# plain tiling set; relief = how much of the normal map's lit shading is baked into the albedo
CATALOG = {
    "slab": {"asset": "Concrete042A", "src_m": 2.0, "grid": 4, "cell_m": 1.5, "relief": 0.08, "tone": 0.012, "dirt": 0.025,
             "joint": True, "contrast": 0.25, "why": "SF poured sidewalk: worn grey concrete, one 1.5 m slab per cell, grime in its tooled joints"},
    "asphalt": {"asset": "Asphalt026C", "src_m": 2.5, "grid": 2, "cell_m": 3.0, "relief": 0.1, "tone": 0.015, "dirt": 0.04,
                "contrast": 0.3, "why": "worn street asphalt with fine cracks, one 3 m road slab per cell (patches and oil are decals)"},
    "curb": {"asset": "Concrete046", "src_m": 2.4, "grid": 4, "cell_m": 1.0, "relief": 0.15, "tone": 0.04, "dirt": 0.15,
             "gutter": True, "contrast": 0.6, "why": "cast curb concrete, 1 m of curb per cell, dark at the gutter line, chipped street edge"},
    "brick": {"asset": "Bricks085", "tile_m": (2.4, 1.2), "relief": 0.3, "stain": 0.10, "contrast": 0.7, "why": "weathered red running-bond brick, recessed mortar (ambientCG 2.4 x 1.2 m)"},
    "stucco": {"asset": "Plaster007", "tile_m": (2.5, 2.5), "relief": 0.2, "stain": 0.08, "contrast": 0.8, "why": "painted plaster with faint water marks"},
    "concrete": {"asset": "Concrete046", "tile_m": (2.4, 2.4), "relief": 0.15, "stain": 0.08, "contrast": 0.8, "why": "light cast/painted concrete wall with stains (ambientCG 2.4 m)"},
    "rollup": {"asset": "CorrugatedSteel005", "tile_m": (0.75, 0.75), "rotate": True, "relief": 0.6, "stain": 0.06, "why": "corrugated steel, slats horizontal like a roll-up door; 10 ridges a tile, so 0.75 m puts them 7.5 cm apart as a roll-up's slats (at 1.5 m they read as wood siding: vf07, vf13)"},
    "painted_metal": {"asset": "PaintedMetal004", "tile_m": (1.0, 1.0), "relief": 0.1, "stain": 0.0, "contrast": 0.2, "why": "painted steel with scratches and worn edges, tinted (poles, boxes, bins)"},
}


def _read(asset: str, suffix: str, gray=False):
    f = next(iter(sorted((SRC / asset).glob(f"*_{suffix}.jpg"))), None)
    if f is None:
        return None
    img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
    return img if gray else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def download(asset: str) -> None:
    """The 2K JPG set (Color, NormalGL, Roughness, AmbientOcclusion) into src2k/<asset>/, nothing else kept."""
    import io
    import urllib.request
    import zipfile

    folder = SRC / asset
    if any(folder.glob("*_Color.jpg")):
        return
    data = urllib.request.urlopen(urllib.request.Request(f"https://ambientcg.com/get?file={asset}_2K-JPG.zip",
                                                         headers={"User-Agent": "Mozilla/5.0"}), timeout=300).read()
    folder.mkdir(parents=True, exist_ok=True)
    zf = zipfile.ZipFile(io.BytesIO(data))
    for n in zf.namelist():
        if n.endswith(("_Color.jpg", "_NormalGL.jpg", "_Roughness.jpg", "_AmbientOcclusion.jpg")):
            (folder / Path(n).name).write_bytes(zf.read(n))


def periodic_noise(shape, sigma_px, rng) -> np.ndarray:
    """Smooth noise that wraps at the edges (white noise low-passed in the frequency domain), mean 0, std 1."""
    h, w = shape
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None, :]
    spec = np.fft.fft2(rng.normal(size=shape)) * np.exp(-2 * (np.pi * sigma_px) ** 2 * (fx**2 + fy**2))
    n = np.real(np.fft.ifft2(spec))
    return ((n - n.mean()) / (n.std() + 1e-9)).astype(np.float32)


def relief_shade(normal: np.ndarray, k: float) -> np.ndarray:
    n = normal.astype(np.float32) / 127.5 - 1
    light = np.array([0.0, 0.5, 0.85]) / np.linalg.norm([0.0, 0.5, 0.85])
    shade = (n @ light).clip(0, 1)
    return (1 + k * (shade - shade.mean())).astype(np.float32)


def ao_of(asset: str, normal: np.ndarray, side: int) -> np.ndarray:
    """The set's AO map (0-1), or a cavity term from the normal map where the set ships none."""
    ao = _read(asset, "AmbientOcclusion", gray=True)
    if ao is not None:
        return ao.astype(np.float32) / 255
    nz = normal[..., 2].astype(np.float32) / 127.5 - 1
    return np.clip(1 - 1.5 * (1 - nz) - 0.3 * (1 - cv2.GaussianBlur(nz, (0, 0), 6)), 0.4, 1).astype(np.float32)


def base_maps(name: str, spec: dict) -> dict:
    """The source's maps as float: luma albedo (1 = its mean), normal (uint8 rgb), roughness and ao (0-1)."""
    download(spec["asset"])
    color = _read(spec["asset"], "Color").astype(np.float32) / 255
    normal = _read(spec["asset"], "NormalGL")
    rough = _read(spec["asset"], "Roughness", gray=True).astype(np.float32) / 255
    ao = ao_of(spec["asset"], normal, color.shape[0])
    if ao.shape != rough.shape:
        ao = cv2.resize(ao, (rough.shape[1], rough.shape[0]))
    if spec.get("rotate"):
        color, rough, ao = (np.ascontiguousarray(np.rot90(x)) for x in (color, rough, ao))
        n = np.rot90(normal).astype(np.int16)
        normal = np.dstack([255 - n[..., 1], n[..., 0], n[..., 2]]).clip(0, 255).astype(np.uint8)
    luma = color @ np.array([0.299, 0.587, 0.114], np.float32)
    luma /= max(float(luma.mean()), 1e-3)
    if spec.get("contrast"):
        luma = 1 + (luma - 1) * spec["contrast"]
    luma *= relief_shade(normal, spec.get("relief", 0.0)) * ao**0.8
    return {"luma": luma.astype(np.float32), "normal": normal, "rough": rough, "ao": ao,
            "mean_rgb": [float(v) * 255 for v in color.reshape(-1, 3).mean(0)]}


def crack_mask(side: int, rng, width_px: float) -> np.ndarray:
    """A hairline crack: a jittered walk across the cell, a few px wide, soft."""
    m = np.zeros((side, side), np.float32)
    p = rng.uniform(0.1, 0.9, 2) * side
    ang = rng.uniform(0, 2 * np.pi)
    pts = [p.copy()]
    for _ in range(int(rng.integers(8, 20))):
        ang += rng.normal(0, 0.5)
        p = p + np.array([np.cos(ang), np.sin(ang)]) * rng.uniform(0.03, 0.08) * side
        pts.append(p.copy())
    cv2.polylines(m, [np.array(pts, np.int32)], False, 1.0, max(1, int(round(width_px))), cv2.LINE_AA)
    return cv2.GaussianBlur(m, (0, 0), 0.8)


def atlas(name: str, spec: dict, base: dict, rng) -> dict:
    """The variation atlas: g x g cells, each its own crop, tone, roughness and dirt; ordered cleanest first."""
    g, cell_m = spec["grid"], spec["cell_m"]
    src = base["luma"].shape[0]
    cpx = SIDE // g
    crop = int(round(cell_m / spec["src_m"] * src))
    tiled = {k: np.tile(base[k], (3, 3, 1) if base[k].ndim == 3 else (3, 3)) for k in ("luma", "normal", "rough")}
    out = {"luma": np.zeros((SIDE, SIDE), np.float32), "normal": np.zeros((SIDE, SIDE, 3), np.uint8), "rough": np.zeros((SIDE, SIDE), np.float32)}
    yy, xx = np.mgrid[0:cpx, 0:cpx].astype(np.float32) / cpx  # 0..1 across the cell
    edge = np.minimum.reduce([xx, 1 - xx, yy, 1 - yy]) * cell_m  # metres to the nearest joint
    n = g * g
    # dirt by cell, shuffled over the atlas (a surface tiling the atlas whole, a layout leftover, shows no clean-to-dirty
    # bands); dirt_rank lists the cells cleanest first, for a placed piece to pick from a dirt field
    dirt_levels = rng.permutation(np.linspace(0, 1, n))
    for k in range(n):
        r, c = divmod(k, g)
        oy, ox = rng.integers(0, src, 2)
        cut = {key: cv2.resize(v[oy:oy + crop, ox:ox + crop], (cpx, cpx), interpolation=cv2.INTER_AREA) for key, v in tiled.items()}
        d = dirt_levels[k]
        luma = cut["luma"] * (1 + rng.normal(0, spec["tone"]))
        rough = cut["rough"] * (1 + rng.normal(0, 0.06))
        blot = periodic_noise((cpx, cpx), cpx * 0.02, rng)  # fine grime (3 cm), not clouds: the real slabs are even
        luma *= 1 - spec["dirt"] * d * np.clip(blot * 0.5 + 0.4, 0, 1.4)
        if spec.get("joint"):
            # grime packed into the tooled joint and a few cm beside it, more on dirtier slabs; the groove itself
            luma *= 1 - (0.04 + 0.04 * d) * np.exp(-edge / 0.015)
            luma *= 1 - 0.2 * np.clip(1 - edge / 0.006, 0, 1)
            # no baked cracks or stains: drawn dark and thin they read as black hairs and clouds (v697 vf04, vf13,
            # vf23); the real slabs are even, their seams faint
        if spec.get("gutter"):
            # cell v = z + 0.45 on the curb's faces (layout_kit st): the visible street face is v 0.30-0.45; road grime
            # rises from the gutter line, the street edge of the top (v 0.45-0.50) is worn and chipped
            v = 1 - yy  # texture rows run top-down, st v bottom-up
            luma *= 1 - (0.25 + 0.2 * d) * np.clip((0.40 - v) / 0.10, 0, 1) * (v > 0.25)
            chips = (periodic_noise((cpx, cpx), cpx * 0.01, rng) > 1.6) & (np.abs(v - 0.455) < 0.012)
            luma *= 1 - 0.3 * chips
        out["luma"][r * cpx:(r + 1) * cpx, c * cpx:(c + 1) * cpx] = luma
        out["rough"][r * cpx:(r + 1) * cpx, c * cpx:(c + 1) * cpx] = rough
        out["normal"][r * cpx:(r + 1) * cpx, c * cpx:(c + 1) * cpx] = cut["normal"]
    out["ao"] = cv2.resize(np.tile(base["ao"], (2, 2))[: src * 2, : src * 2], (SIDE, SIDE), interpolation=cv2.INTER_AREA)
    out["dirt_rank"] = [int(k) for k in np.argsort(dirt_levels)]
    return out


def tiling(name: str, spec: dict, base: dict, rng) -> dict:
    h, w = base["luma"].shape
    luma = base["luma"]
    if spec.get("stain"):
        luma = luma * (1 - spec["stain"] * np.clip(periodic_noise((h, w), min(h, w) * 0.06, rng) * 0.5 + 0.5, 0, 1.5))
    return {"luma": luma, "normal": base["normal"], "rough": base["rough"], "ao": base["ao"]}


def build(name: str, force: bool = False, folder_name: str | None = None) -> dict:
    """folder_name: build into sets2k/<folder_name> instead (a preview the live scene does not read yet)."""
    spec = CATALOG[name]
    folder = SETS / (folder_name or name)
    meta_path = folder / "meta.json"
    if meta_path.exists() and not force and json.loads(meta_path.read_text()).get("version") == VERSION:
        return json.loads(meta_path.read_text())
    rng = np.random.default_rng(sum(map(ord, name)))
    base = base_maps(name, spec)
    maps = atlas(name, spec, base, rng) if "grid" in spec else tiling(name, spec, base, rng)
    detail = np.clip(maps["luma"] / max(float(maps["luma"].mean()), 1e-3) * 0.85, 0, 1)
    folder.mkdir(parents=True, exist_ok=True)
    import os

    def put(key, img):
        tmp = folder / f".{key}.{os.getpid()}.tmp.png"
        cv2.imwrite(str(tmp), img)
        os.replace(tmp, folder / f"{key}.png")

    # detail as RGB, color space left to the reader (as layout_kit's detail maps)
    put("detail", cv2.cvtColor((detail * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR))
    put("normal", cv2.cvtColor(maps["normal"], cv2.COLOR_RGB2BGR))
    put("roughness", (np.clip(maps["rough"], 0, 1) * 255).astype(np.uint8))
    put("ao", (np.clip(maps["ao"], 0, 1) * 255).astype(np.uint8))
    meta = {"name": name, "version": VERSION, "source": f"https://ambientcg.com/a/{spec['asset']}", "license": "CC0 1.0 (ambientCG)",
            "asset": spec["asset"], "why": spec["why"], "mean_rgb": base["mean_rgb"], "resolution": SIDE,
            **({"grid": spec["grid"], "cell_m": spec["cell_m"], "cells": "row-major from the top-left", "dirt_rank": maps["dirt_rank"]} if "grid" in spec
               else {"tile_m": list(spec["tile_m"])}),
            "files": {k: str(folder / f"{k}.png") for k in ("detail", "normal", "roughness", "ao")}}
    meta_path.write_text(json.dumps(meta, indent=1))
    return meta


# painted_metal is not worn: scene_looks.py binds it to car bodies too (build kind car), and chipped paint made every
# car camouflage-blotched (v976 vf04, vf05); it stays materials.py's clean brushed Metal055A
WEAR = {"concrete": "Concrete046", "plastic": None}
WEAR_VERSION = 3


def object_wear(force: bool = False) -> list:
    """Edge wear and grime for the objects scene_looks.py gives a shared material (poles, bollards, hydrants, columns,
    code-built planters and stairs, bins): their maps in materials/detail/<name>_{detail,normal,roughness}.png (the
    files every looks layer already references) rewritten at 2K with chipped and scratched paint, grime speckle and
    faint streaks. Their st are world metres box-projected, so no mask can find a mesh's edges: the wear is spread
    evenly at the density an edge would show, and the grime at a thing's foot is decals.py's contact decals."""
    import os

    detail_dir = CACHE / "detail"
    stamp = detail_dir / "wear.json"
    if stamp.exists() and not force and json.loads(stamp.read_text()).get("version") == WEAR_VERSION:
        return []
    rng = np.random.default_rng(11)
    written = []
    for name, asset in WEAR.items():
        if asset:
            download(asset)
            color = _read(asset, "Color").astype(np.float32) / 255
            normal = _read(asset, "NormalGL")
            rough = _read(asset, "Roughness", gray=True).astype(np.float32) / 255
            luma = color @ np.array([0.299, 0.587, 0.114], np.float32)
        else:  # the cached 1K plastic, upsampled
            src = CACHE / name
            luma = cv2.resize(cv2.imread(str(src / "color.png"), cv2.IMREAD_GRAYSCALE), (SIDE, SIDE)).astype(np.float32) / 255
            normal = cv2.cvtColor(cv2.resize(cv2.imread(str(src / "normal.png")), (SIDE, SIDE)), cv2.COLOR_BGR2RGB)
            rough = cv2.resize(cv2.imread(str(src / "roughness.png"), cv2.IMREAD_GRAYSCALE), (SIDE, SIDE)).astype(np.float32) / 255
        side = luma.shape[0]
        base = luma / max(float(np.median(luma)), 1e-3)
        if name == "painted_metal":
            # the source's chips (pixels far from the paint's own brightness) as dark worn spots, the paint itself flat
            chips = np.clip((np.abs(base - 1) - 0.25) / 0.3, 0, 1)
            detail = 1 - 0.25 * chips
            rough = rough * 0.6 + 0.4 * chips
        elif name == "concrete":
            detail = 1 + (base - 1) * 0.5
        else:
            detail = 1 + (base - 1) * 0.6
            scuff = np.zeros((side, side), np.float32)
            for _ in range(60):
                p = rng.uniform(0, side, 2)
                a = rng.uniform(0, np.pi)
                L = rng.uniform(0.02, 0.08) * side
                q = p + L * np.array([np.cos(a), np.sin(a)])
                cv2.line(scuff, tuple(int(v) for v in p), tuple(int(v) for v in q), 1.0, max(1, int(side * 0.0015)), cv2.LINE_AA)
            detail *= 1 - 0.18 * cv2.GaussianBlur(scuff, (0, 0), 1)
        grime = np.clip(periodic_noise((side, side), side * 0.004, rng) - 1.0, 0, None)  # speckle
        streak = cv2.resize(rng.normal(size=(8, side)).astype(np.float32), (side, side), interpolation=cv2.INTER_CUBIC)
        detail *= (1 - 0.12 * np.clip(grime, 0, 1)) * (1 - 0.04 * np.clip(streak, 0, None))
        detail = np.clip(detail / max(float(detail.mean()), 1e-3) * 0.85, 0, 1)
        maps = {"detail": cv2.cvtColor((detail * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR),
                "normal": cv2.cvtColor(normal, cv2.COLOR_RGB2BGR), "roughness": (np.clip(rough, 0, 1) * 255).astype(np.uint8)}
        for k, img in maps.items():
            dst = detail_dir / f"{name}_{k}.png"
            tmp = detail_dir / f".{name}_{k}.{os.getpid()}.tmp.png"
            cv2.imwrite(str(tmp), img)
            os.replace(tmp, dst)  # atomic: live layers reference this path while others render
            written.append(str(dst))
    stamp.write_text(json.dumps({"version": WEAR_VERSION, "sources": {k: v or "materials/plastic (Plastic013A)" for k, v in WEAR.items()},
                                 "license": "CC0 1.0 (ambientCG)", "files": written}, indent=1))
    return written


def get(name: str) -> dict:
    """The built set's meta (paths under 'files'), building it on first use."""
    return build(name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--sheet", type=Path)
    parser.add_argument("--preview", action="store_true", help="build into sets2k/<name>_preview (not read by the live scene)")
    parser.add_argument("--wear", action="store_true", help="also rewrite the objects' shared maps with edge wear")
    args = parser.parse_args()
    if args.wear:
        print("wear:", object_wear(args.force))
    tiles = []
    for name in args.only or CATALOG:
        m = build(name, args.force or args.preview, f"{name}_preview" if args.preview else None)
        print(f"{name:14s} {m['asset']:20s} {'grid %d x %.1f m' % (m['grid'], m['cell_m']) if 'grid' in m else 'tile %s m' % m['tile_m']}")
        img = cv2.resize(cv2.imread(m["files"]["detail"]), (512, 512))
        cv2.putText(img, name, (8, 28), 0, 0.9, (0, 0, 255), 2)
        tiles.append(img)
    if args.sheet:
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(args.sheet), np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))
