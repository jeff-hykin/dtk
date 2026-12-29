"""Skies (equirectangular HDRIs) for a recording2sim scene's dome: find them on Poly Haven, look at them next to the
real frames, cache them, and measure them for the DomeLight.

    python skies.py search night urban              Poly Haven HDRIs in every listed category (ids, categories, tags)
    python skies.py sheet OUT.jpg ID [ID ...]       their thumbnails on one sheet (to compare with the real frames)
    python skies.py fetch ID [--res 2k]             download to ~/.cache/recording2sim/skies/ID/ with meta.json
                                                    (a Poly Haven id, or an ambientCG one like NightSkyHDRI005)
    python skies.py mean PATH                       its mean radiance over the sphere (linear RGB)

Every Poly Haven and ambientCG HDRI is CC0. The cache is shared by every scene; assemble_scene.py copies the chosen file into the
scene folder (hashed like every other file a scene names).
"""

import argparse
import io
import json
import os
from pathlib import Path
import re
import sys
import urllib.request
import zipfile

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")  # ambientCG ships .exr
import cv2  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "verify"))
from labels import put_label  # noqa: E402

API = "https://api.polyhaven.com"
CACHE = Path.home() / ".cache" / "recording2sim" / "skies"


def get_json(url: str):
    request = urllib.request.Request(url, headers={"User-Agent": "recording2sim"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read())


def download(url: str, path: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "recording2sim"})
    with urllib.request.urlopen(request, timeout=300) as response:
        path.write_bytes(response.read())


def search(categories: list[str]) -> dict:
    """Poly Haven HDRIs in every one of `categories` (night, urban, outdoor, sunrise-sunset, overcast, ...)."""
    return get_json(f"{API}/assets?t=hdris&c={','.join(categories)}")


def fetch_ambientcg(sky_id: str, res: str = "2k") -> Path:
    """The cached .hdr of ambientCG HDRI `sky_id` (its zip's .exr, written as .hdr: the sim camera reads .hdr)."""
    folder = CACHE / sky_id
    path = folder / f"{sky_id}_{res}.hdr"
    if path.exists():
        return path
    folder.mkdir(parents=True, exist_ok=True)
    url = f"https://ambientcg.com/get?file={sky_id}_{res.upper()}.zip"
    request = urllib.request.Request(url, headers={"User-Agent": "recording2sim"})
    with urllib.request.urlopen(request, timeout=300) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    for name in archive.namelist():
        if name.lower().endswith(".exr"):
            (folder / "source.exr").write_bytes(archive.read(name))
        elif name.lower().endswith((".jpg", ".png")) and not (folder / "thumb.png").exists():
            preview = cv2.imdecode(np.frombuffer(archive.read(name), np.uint8), cv2.IMREAD_COLOR)
            cv2.imwrite(str(folder / "thumb.png"), cv2.resize(preview, (1024, 512)))
    cv2.imwrite(str(path), cv2.imread(str(folder / "source.exr"), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR))
    (folder / "source.exr").unlink()
    info = get_json(f"https://ambientcg.com/api/v2/full_json?type=HDRI&id={sky_id}")["foundAssets"][0]
    meta = {"id": sky_id, "name": sky_id, "source": "ambientCG", "page": f"https://ambientcg.com/a/{sky_id}",
            "file_url": url, "file": path.name, "format": "Radiance .hdr (from its .exr), equirectangular (latlong)",
            "license": "CC0 1.0 (public domain)", "tags": info.get("tags", [])}
    (folder / "meta.json").write_text(json.dumps(meta, indent=1))
    return path


def fetch(sky_id: str, res: str = "2k") -> Path:
    """The cached .hdr of HDRI `sky_id` at `res` (Poly Haven, or ambientCG for ids like NightSkyHDRI005),
    downloaded (with meta.json) when missing."""
    if re.fullmatch(r"[A-Z][A-Za-z]*HDRI\d+[A-Z]?", sky_id):
        return fetch_ambientcg(sky_id, res)
    folder = CACHE / sky_id
    found = sorted(folder.glob(f"*_{res}.hdr"))
    if found:
        return found[0]
    folder.mkdir(parents=True, exist_ok=True)
    info = get_json(f"{API}/info/{sky_id}")
    url = get_json(f"{API}/files/{sky_id}")["hdri"][res]["hdr"]["url"]
    path = folder / f"{sky_id}_{res}.hdr"
    download(url, path)
    download(f"https://cdn.polyhaven.com/asset_img/thumbs/{sky_id}.png?width=1024&height=512", folder / "thumb.png")
    meta = {"id": sky_id, "name": info["name"], "source": "Poly Haven", "page": f"https://polyhaven.com/a/{sky_id}",
            "file_url": url, "file": path.name, "format": "Radiance .hdr, equirectangular (latlong)",
            "license": "CC0 1.0 (public domain)", "authors": list(info["authors"]), "categories": info["categories"],
            "tags": info["tags"], "coords": info.get("coords"), "description": info.get("description"),
            "date_taken": info.get("date_taken")}
    (folder / "meta.json").write_text(json.dumps(meta, indent=1))
    return path


def mean_radiance(path: Path) -> np.ndarray:
    """Linear RGB averaged over the sphere (each row weighted by the solid angle it spans), as the sim camera
    lights a surface with a textured dome."""
    return mean_radiance_array(read_hdr(path))


def mean_radiance_array(rgb: np.ndarray) -> np.ndarray:
    rgb = rgb.astype(np.float64)
    weight = np.sin(np.pi * (np.arange(rgb.shape[0]) + 0.5) / rgb.shape[0])
    return (rgb * weight[:, None, None]).sum((0, 1)) / (weight.sum() * rgb.shape[1])


def read_hdr(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"cannot read {path}")
    return image[..., ::-1].astype(np.float32)


def sky_only(rgb: np.ndarray, ambient: np.ndarray, horizon_deg: float = 3.0, floor_deg: float = -5.0) -> np.ndarray:
    """The HDRI's sky without its place: above `horizon_deg` each row its median color (the sky's gradient from the
    zenith down to the horizon glow; lamps, moon, trees, buildings and clouds covering less than half a row are gone);
    from there down to `floor_deg` the horizon's color, so nothing of the HDRI's own streets stands at street level;
    below `floor_deg` (always under the scene's modelled ground) one color that makes the whole sphere's mean
    `ambient`, the light the scene gets from it."""
    height, width, _ = rgb.shape
    elevation = 90 - 180 * (np.arange(height) + 0.5) / height
    weight = np.cos(np.radians(elevation))
    profile = np.median(rgb, axis=1)
    profile = cv2.GaussianBlur(profile[:, None, :], (1, 0), sigmaX=0.1, sigmaY=height / 200)[:, 0, :]
    haze = profile[np.argmin(np.abs(elevation - horizon_deg))]
    profile[elevation <= horizon_deg] = haze
    floor = elevation <= floor_deg
    rest = (profile[~floor] * weight[~floor, None]).sum(0)
    profile[floor] = np.maximum((np.asarray(ambient) * weight.sum() - rest) / weight[floor].sum(), haze)
    return np.repeat(profile[:, None, :], width, axis=1).astype(np.float32)


def skyline(rgb: np.ndarray, ambient: np.ndarray, src_horizon: float = 0.0, scale: float = 1.0,
            floor_deg: float = -5.0, dim: float = 1.0, exposure: float = 0.0) -> np.ndarray:
    """The HDRI's sky and the far city on its horizon, nothing nearer: what it shows above `src_horizon` degrees (its
    horizon: below 0 for a skyline seen from a rooftop or a hill) is put on the scene's horizon and scaled up by
    `scale` (under 1 makes the skyline lower, so it reads farther); below the horizon the color just under the
    HDRI's horizon down to `floor_deg`, then one color that makes the sphere's mean `ambient` (as sky_only). `dim`
    scales what is brighter than each row's median (the city's lights and lit buildings), keeping the sky's glow.
    `exposure` (stops) scales all of it, e.g. -4 to turn a dusk sky into night; the floor still carries `ambient`."""
    height, width, _ = rgb.shape
    elevation = 90 - 180 * (np.arange(height) + 0.5) / height
    weight = np.cos(np.radians(elevation))
    source = np.clip(src_horizon + np.maximum(elevation, 0) / scale, -90, 90)
    rows = np.clip(np.round((90 - source) / 180 * height - 0.5).astype(int), 0, height - 1)
    out = rgb[rows].copy()
    glow = np.median(out, axis=1, keepdims=True)
    out = np.where(out > glow, glow + dim * (out - glow), out) * 2.0 ** exposure
    under = np.median(rgb[min(height - 1, int((90 - (src_horizon - 1)) / 180 * height))], axis=0)
    out[elevation <= 0] = under
    floor = elevation <= floor_deg
    rest = (out[~floor] * weight[~floor, None, None]).sum((0, 1))
    fill = (np.asarray(ambient) * weight.sum() * width - rest) / (weight[floor].sum() * width)
    out[floor] = np.maximum(fill, under)
    return out.astype(np.float32)


def sheet(out: Path, ids: list[str]) -> None:
    tiles = []
    for sky_id in ids:
        thumb = CACHE / sky_id / "thumb.png"
        if not thumb.exists() and re.fullmatch(r"[A-Z][A-Za-z]*HDRI\d+[A-Z]?", sky_id):
            fetch(sky_id)
        if not thumb.exists():
            thumb.parent.mkdir(parents=True, exist_ok=True)
            download(f"https://cdn.polyhaven.com/asset_img/thumbs/{sky_id}.png?width=640&height=320", thumb)
        tile = cv2.resize(cv2.imread(str(thumb)), (640, 320))
        tile = put_label(tile, sky_id, (8, 8), size=24, color=(255, 255, 0))
        tiles.append(tile)
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(str(out), np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("search").add_argument("categories", nargs="+")
    sheet_args = commands.add_parser("sheet")
    sheet_args.add_argument("out", type=Path)
    sheet_args.add_argument("ids", nargs="+")
    fetch_args = commands.add_parser("fetch")
    fetch_args.add_argument("id")
    fetch_args.add_argument("--res", default="2k", help="1k 2k 4k 8k 16k (2k-4k is plenty for a background)")
    commands.add_parser("mean").add_argument("path", type=Path)
    args = parser.parse_args()
    if args.command == "search":
        for sky_id, asset in search(args.categories).items():
            print(f"{sky_id:32s} {','.join(asset['categories'])}  [{','.join(asset['tags'][:8])}]")
    elif args.command == "sheet":
        sheet(args.out, args.ids)
        print(args.out)
    elif args.command == "fetch":
        print(fetch(args.id, args.res))
    else:
        print(mean_radiance(args.path).round(5).tolist())
