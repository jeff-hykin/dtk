"""Tune a texture's colours so a surface rendered by usdcam matches real photos from the same poses.

    python tune_texture_colour.py SIM_LIVE --texture T.jpg --surface SIM_LIVE/live/layers/street.usda --out OUT [--views vf01 vf07 ...]
        [--budget 160] [--scale 0.5] [--usdcam PATH] [--stage STAGE]

The surface is a library model (live/library/<name>) or a layer file: its material's diffuse texture is swapped for
the candidate texture (the asset in that layer with the same bytes as --texture, else --surface-texture, else the
first diffuse texture) in a shadow copy of the stage (only the layers on the way from the stage root to that layer are
copied, into OUT/shadow; the live scene is never written). The candidate is --texture through a colour transform:
gamma, contrast about the mean, saturation, then per-channel gain and offset (9 numbers, sRGB space); normal and
roughness maps are untouched. The stage renders with its own look (a night look layer renders as the sim's cameras
draw it), so the transform absorbs lighting differences too.

The surface's pixels are found by rendering it black and white (where they differ), eroded, and the same mask is
used on the photo (same pose, same lens). The loss per view is the sliced Wasserstein distance between the masked
pixel colours of render and photo in CIELAB (a distribution, not per pixel: texture detail and small pose errors do not
line up); the total is the mean over views. CMA-ES (pip `cma`, with an IPOP restart) searches the 9 numbers;
one `usdcam poses` process keeps the stage loaded and each evaluation only decodes the candidate texture again
(`{"reload": FILE}`) and draws the views at --scale (default 1/4: 320 x 200). Writes OUT/<texture stem>_tuned.jpg (full resolution),
OUT/params.json (transform, loss before/after per view, the curve), OUT/curve.json.
"""

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import time

import cv2
import numpy as np

NAMES = ["log_gamma", "log_contrast", "saturation", "log2_gain_r", "log2_gain_g", "log2_gain_b", "offset_r", "offset_g", "offset_b"]
IDENTITY = np.array([0, 0, 1, 0, 0, 0, 0, 0, 0], float)
LOW = np.array([-0.7, -0.7, 0.0, -2, -2, -2, -0.15, -0.15, -0.15])
HIGH = np.array([0.7, 0.7, 2.0, 1.5, 1.5, 1.5, 0.15, 0.15, 0.15])
ASSET = re.compile(r"@([^@\n]+)@")
USDCAM = next((p for p in (Path.home() / "repos/usdcam_wt_texture_reload/target/release/usdcam", Path.home() / "repos/usdcam/target/release/usdcam") if p.exists()), "usdcam")


def transform(rgb: np.ndarray, p: np.ndarray) -> np.ndarray:
    """rgb float [0,1] (sRGB) through gamma, contrast about the mean, saturation, gain and offset."""
    y = np.clip(rgb, 0, 1) ** np.exp(p[0])
    mean = y.reshape(-1, 3).mean(0)
    y = mean + (y - mean) * np.exp(p[1])
    luma = y @ np.array([0.2126, 0.7152, 0.0722])
    y = luma[..., None] + (y - luma[..., None]) * p[2]
    return np.clip(y * 2.0 ** p[3:6] + p[6:9], 0, 1)


def read_rgb(path) -> np.ndarray:
    return cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB).astype(np.float32) / 255


def write_rgb(path, rgb: np.ndarray, quality: int = 95) -> None:
    cv2.imwrite(str(path), cv2.cvtColor((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, quality])


def diffuse_texture(layer: Path) -> str:
    """The asset path (as authored) of the diffuse texture of the first textured Material in ``layer``."""
    from pxr import Usd, UsdShade

    stage = Usd.Stage.Open(str(layer))
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdShade.Material):
            continue
        for child in prim.GetChildren():
            shader = UsdShade.Shader(child)
            if not shader or shader.GetIdAttr().Get() != "UsdPreviewSurface":
                continue
            diffuse = shader.GetInput("diffuseColor")
            if diffuse and diffuse.HasConnectedSource():
                source = diffuse.GetConnectedSource()[0]
                file = UsdShade.Shader(source.GetPrim()).GetInput("file")
                if file and file.Get():
                    return file.Get().path
    raise SystemExit(f"{layer}: no Material with a textured UsdPreviewSurface diffuseColor")


def same_file(layer: Path, texture: Path) -> str | None:
    """The asset path in ``layer`` naming a file with the same bytes as ``texture`` (a content-addressed copy)."""
    import hashlib

    digest = lambda f: hashlib.sha1(f.read_bytes()).digest()
    want, size = digest(texture), texture.stat().st_size
    for asset in sorted(set(ASSET.findall(layer.read_text()))):
        file = (layer.parent / asset).resolve()
        if file.suffix.lower() in (".jpg", ".jpeg", ".png") and file.exists() and file.stat().st_size == size and digest(file) == want:
            return asset
    return None


def dependencies(layer: Path) -> list[Path]:
    from pxr import Sdf

    found = Sdf.Layer.FindOrOpen(str(layer))
    return [(layer.parent / d).resolve() for d in found.GetCompositionAssetDependencies() if Path(d).suffix.startswith(".usd")]


def shadow_stage(stage: Path, target: Path, texture_asset: str, candidate: Path, folder: Path) -> Path:
    """Copy the layers on every path from ``stage`` to ``target`` into ``folder`` (as usda, every other asset path
    made absolute), with ``target``'s ``texture_asset`` pointing at ``candidate``. Returns the shadow root."""
    from pxr import Sdf

    graph, todo = {}, [stage.resolve()]
    while todo:
        layer = todo.pop()
        if layer in graph or not layer.exists():
            continue
        graph[layer] = dependencies(layer)
        todo += graph[layer]
    dirty, changed = {target.resolve()}, True
    while changed:
        changed = False
        for layer, deps in graph.items():
            if layer not in dirty and any(d in dirty for d in deps):
                dirty.add(layer)
                changed = True
    if stage.resolve() not in dirty:
        raise SystemExit(f"{target} is not composed by {stage}")
    folder.mkdir(parents=True, exist_ok=True)
    shadow = {layer: folder / f"{n:02d}_{layer.stem}.usda" for n, layer in enumerate(sorted(dirty))}
    for layer, out in shadow.items():
        text = layer.read_text() if layer.suffix == ".usda" else Sdf.Layer.FindOrOpen(str(layer)).ExportToString()

        def swap(match, layer=layer):
            asset = match.group(1)
            if layer == target.resolve() and asset == texture_asset:
                return f"@{candidate}@"
            if asset.startswith(("/", "http")) or ":" in asset.split("/")[0]:
                return match.group(0)
            resolved = (layer.parent / asset).resolve()
            return f"@{shadow.get(resolved, resolved)}@"

        out.write_text(ASSET.sub(swap, text))
    return shadow[stage.resolve()]


class Views:
    """The viewframes, their photos (at ``scale``) and one usdcam process that keeps the stage loaded: each render
    decodes the candidate texture again (``{"reload": FILE}``) and draws every view."""

    def __init__(self, sim_live: Path, names, scale: float, usdcam: str, work: Path, stage: Path, candidate: Path):
        camera = json.loads((sim_live / "camera.json").read_text())
        views = json.loads((sim_live / "verify" / "viewframes.json").read_text())["viewframes"]
        if names:
            views = [v for v in views if any(v["name"].startswith(n) for n in names)]
        correction_file = sim_live / "verify" / "camera_correction.json"
        correction = np.array(json.loads(correction_file.read_text())["T_cam_corrected"]) if correction_file.exists() else np.eye(4)
        self.width, self.height = int(round(camera["width"] * scale)), int(round(camera["height"] * scale))
        k = np.array(camera["K"], float)
        k[:2] *= scale
        work.mkdir(parents=True, exist_ok=True)
        camera_info = work / f"camera_info_{scale:g}.json"
        camera_info.write_text(json.dumps({"width": self.width, "height": self.height, "K": k.tolist(), "D": camera["D"]}))
        self.views = views
        self.poses = [json.dumps({"name": v["name"], "T_world_cam": (np.array(v["T_map_cam"]) @ correction).tolist()}) for v in views]
        self.photos = [cv2.resize(read_rgb(sim_live / v["file"]), (self.width, self.height), interpolation=cv2.INTER_AREA) for v in views]
        self.reload = json.dumps({"reload": str(candidate)})
        self.process = subprocess.Popen([usdcam, "poses", str(stage), "--camera-info", str(camera_info)],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def keep(self, order) -> None:
        self.views, self.photos, self.poses = ([x[i] for i in order] for x in (self.views, self.photos, self.poses))

    def render(self, reload: bool = True) -> list[np.ndarray]:
        self.process.stdin.write(("\n".join(([self.reload] if reload else []) + self.poses) + "\n").encode())
        self.process.stdin.flush()
        n = self.width * self.height * 3
        out = []
        for _ in self.views:
            data = self.process.stdout.read(n)
            if len(data) != n:
                raise SystemExit(f"usdcam poses stopped (exit {self.process.poll()}); its stderr says why")
            out.append(np.frombuffer(data, np.uint8).reshape(self.height, self.width, 3).astype(np.float32) / 255)
        return out

    def close(self) -> None:
        self.process.stdin.close()
        self.process.wait()


def surface_masks(views: Views, draw) -> list[np.ndarray]:
    """The surface's pixels: where a black and a white texture draw differently (eroded: edges and small pose errors)."""
    black, white = draw(views, np.zeros((8, 8, 3))), draw(views, np.ones((8, 8, 3)))
    kernel = np.ones((5, 5), np.uint8) if views.width >= 480 else np.ones((3, 3), np.uint8)
    return [cv2.erode(((w - b).max(axis=2) > 6 / 255).astype(np.uint8), kernel) > 0 for b, w in zip(black, white)]


def lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb.reshape(-1, 1, 3).astype(np.float32), cv2.COLOR_RGB2Lab).reshape(-1, 3)


def sliced_wasserstein(a: np.ndarray, b: np.ndarray, directions: np.ndarray, quantiles: np.ndarray) -> float:
    """Mean over directions of the 1-D Wasserstein-1 distance between the projections (by quantiles)."""
    qa = np.quantile(a @ directions.T, quantiles, axis=0)
    qb = np.quantile(b @ directions.T, quantiles, axis=0)
    return float(np.abs(qa - qb).mean())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sim_live", type=Path)
    parser.add_argument("--texture", type=Path, required=True, help="the colour texture to tune")
    parser.add_argument("--surface", required=True, help="a library model name (live/library/<name>) or a layer file")
    parser.add_argument("--surface-texture", help="the asset path its material reads (default: its diffuse texture)")
    parser.add_argument("--stage", type=Path, help="default SIM_LIVE/live/scene.usda")
    parser.add_argument("--views", nargs="*", help="viewframe name prefixes (default: --pick per surface share)")
    parser.add_argument("--pick", type=int, default=4, help="without --views: the N viewframes where the surface covers most")
    parser.add_argument("--budget", type=int, default=160, help="renders (each draws every view)")
    parser.add_argument("--scale", type=float, default=0.25, help="render and photo scale for the loss")
    parser.add_argument("--sheet-scale", type=float, default=0.5, help="render and photo scale of the before/after panels")
    parser.add_argument("--tune-size", type=int, default=1024, help="the candidate texture's width while tuning")
    parser.add_argument("--usdcam", default=str(USDCAM), help="a usdcam whose `poses` takes {\"reload\": FILE} lines (0.2, usdcam branch jeff/feat/texture_reload until merged)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    import cma

    stage = args.stage or args.sim_live / "live" / "scene.usda"
    target = Path(args.surface) if Path(args.surface).suffix.startswith(".usd") else stage.parent / "library" / args.surface / "model.usda"
    texture_asset = args.surface_texture or same_file(target, args.texture) or diffuse_texture(target)
    args.out.mkdir(parents=True, exist_ok=True)
    candidate = (args.out / "candidate.png").resolve()
    root = shadow_stage(stage, target, texture_asset, candidate, args.out / "shadow")
    print(f"surface {target} reads {texture_asset}; shadow stage {root}")

    source = read_rgb(args.texture)
    small = cv2.resize(source, (args.tune_size, int(args.tune_size * source.shape[0] / source.shape[1])), interpolation=cv2.INTER_AREA)
    def draw(views, rgb):
        cv2.imwrite(str(candidate), cv2.cvtColor((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR))
        return views.render()

    started = time.time()
    cv2.imwrite(str(candidate), cv2.cvtColor((small * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    views = Views(args.sim_live, args.views, args.scale, args.usdcam, args.out, root, candidate)
    masks = surface_masks(views, draw)
    print(f"stage loaded and masks in {time.time() - started:.1f} s")
    if not args.views:
        share = [m.mean() for m in masks]
        order = [i for i in np.argsort(share)[::-1][:args.pick] if share[i] > 0.02]
        views.keep(order)
        masks = [masks[i] for i in order]
    print("views:", ", ".join(f"{v['name']} ({m.mean():.0%})" for v, m in zip(views.views, masks)))

    rng = np.random.default_rng(args.seed)
    directions = rng.normal(size=(48, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    quantiles = np.linspace(0.02, 0.98, 49)
    photo_lab = []
    for photo, mask in zip(views.photos, masks):
        pixels = lab(photo[mask])
        photo_lab.append(pixels[rng.choice(len(pixels), min(len(pixels), 6000), replace=False)])

    curve, best = [], {"loss": np.inf}

    def per_view(params):
        renders = draw(views, transform(small, params))
        return [sliced_wasserstein(lab(r[m]), p, directions, quantiles) for r, m, p in zip(renders, masks, photo_lab)]

    def objective(z):
        params = LOW + (HIGH - LOW) * np.clip(z, 0, 1)
        losses = per_view(params)
        loss = float(np.mean(losses))
        curve.append({"render": len(curve) + 1, "loss": loss, "best": min(loss, best["loss"]), "seconds": round(time.time() - started, 1)})
        if loss < best["loss"]:
            best.update(loss=loss, params=params, losses=losses)
        print(f"render {len(curve)}: loss {loss:.2f} best {best['loss']:.2f} ({time.time() - started:.0f} s)", flush=True)
        return loss

    z0 = (IDENTITY - LOW) / (HIGH - LOW)
    before = objective(z0)
    before_views = list(best["losses"])
    cma.fmin(objective, z0, 0.1, restarts=1, incpopsize=2,
             options={"bounds": [0, 1], "maxfevals": args.budget - 1, "seed": args.seed, "verbose": -9, "tolfun": 0.05})

    views.close()
    per_eval = (curve[-1]["seconds"] - curve[0]["seconds"]) / max(1, len(curve) - 1)
    tuned = args.out / f"{args.texture.stem}_tuned.jpg"
    write_rgb(tuned, transform(source, best["params"]))
    # the sheet's panels at --sheet-scale, from a second process (its own masks)
    sheet = Views(args.sim_live, [v["name"] for v in views.views], args.sheet_scale, args.usdcam, args.out, root, candidate)
    sheet_masks = surface_masks(sheet, draw)
    before_renders, after_renders = draw(sheet, small), draw(sheet, transform(small, best["params"]))
    sheet.close()
    for v, photo, b, a, m in zip(sheet.views, sheet.photos, before_renders, after_renders, sheet_masks):
        folder = args.out / "views" / v["name"]
        folder.mkdir(parents=True, exist_ok=True)
        for name, image in (("photo", photo), ("before", b), ("after", a)):
            write_rgb(folder / f"{name}.jpg", image, 85)
        cv2.imwrite(str(folder / "mask.png"), m.astype(np.uint8) * 255)
    result = {
        "texture": str(args.texture), "tuned": str(tuned), "surface": str(target), "surface_texture": texture_asset,
        "stage": str(stage), "renderer": f"usdcam poses ({args.usdcam}), the stage's own look", "scale": args.scale,
        "params": dict(zip(NAMES, best["params"].round(4).tolist())),
        "loss": {"metric": "sliced Wasserstein-1 in CIELAB (L 0-100), masked pixels, mean over views",
                 "before": before, "after": best["loss"],
                 "views": {v["name"]: {"before": round(b, 2), "after": round(a, 2), "surface_share": round(float(m.mean()), 3)}
                           for v, b, a, m in zip(views.views, before_views, best["losses"], masks)}},
        "renders": len(curve), "seconds_per_render": round(per_eval, 3),
    }
    (args.out / "params.json").write_text(json.dumps(result, indent=1))
    (args.out / "curve.json").write_text(json.dumps(curve))
    print(json.dumps(result["params"]), f"loss {before:.2f} -> {best['loss']:.2f}")


if __name__ == "__main__":
    sys.exit(main())
