"""Whether a library model's coarser levels (its model.usda "lod" variants) look like its high level, rendered with
usdcam: each level drawn alone (no level switching), from the side and from above, under one sun and sky, once as
the model ships (no primvars) and once with a body_color set (a placed copy's paint must reach every level).

    PY lod_match_check.py ASSET [ASSET ...] --out DIR --bench REPLAY_BENCH [--label L] [--size 480x360]
    PY lod_match_check.py --compare DIR/before DIR/after --out DIR      (before | after grids and the table)

ASSET: a folder name in the asset cache (or a path to a model folder). Writes DIR/<label>/: levels/ (each level
flattened), stage.usda, frames/, <asset>.png (rows: side, top, side painted, top painted; columns: the levels, high
first) and result.json: per asset and level, delta E (CIE76, of the mean color of the model's pixels) against high, per
view and the mean. A render of an empty spot from each camera is the background the model's pixels are told from.
REPLAY_BENCH is usdcam's replay_bench example (a release build).
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "model"))
from library import ASSETS  # noqa: E402

PAINT = (0.08, 0.25, 0.6)
ORDER = ["high", "medium", "low"]
SPACING = 250.0
# a pixel this far (8-bit, any channel) from the empty render is the model's
MASK_STEP = 6
REPEAT = 3


def levels_of(model: Path) -> list[str]:
    from pxr import Usd

    stage = Usd.Stage.Open(str(model))
    vs = stage.GetDefaultPrim().GetVariantSets()
    names = vs.GetVariantSet("lod").GetVariantNames() if vs.HasVariantSet("lod") else []
    return sorted(names, key=lambda n: ORDER.index(n) if n in ORDER else 9)


def flatten_level(model: Path, level: str, out: Path) -> np.ndarray:
    """The model with one level selected, flattened (no variant set left: usdcam draws it as it is); its box."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(model))
    stage.GetDefaultPrim().GetVariantSets().GetVariantSet("lod").SetVariantSelection(level)
    stage.Flatten().Export(str(out))
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]).ComputeWorldBound(stage.GetDefaultPrim()).ComputeAlignedRange()
    return np.array([list(box.GetMin()), list(box.GetMax())], float)


def look_at(eye, target) -> list:
    """T_world_cam (OpenCV optical axes: x right, y down, z forward) of a camera at eye looking at target, +Z up."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, z, eye
    return T.tolist()


def views_for(box: np.ndarray, origin: np.ndarray, fovy: float) -> dict:
    """The side camera (front right, 20 degrees up) and the top camera (70 degrees up), framing the box."""
    center = (box[0] + box[1]) / 2 + origin
    radius = float(np.linalg.norm(box[1] - box[0])) / 2
    dist = radius / np.sin(np.radians(fovy) / 2) * 1.05
    out = {}
    for name, az, el in (("side", 35.0, 20.0), ("top", 20.0, 70.0)):
        a, e = np.radians(az), np.radians(el)
        out[name] = look_at(center + dist * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)]), center)
    return out


def render(assets: list[Path], out: Path, bench: str, size: tuple[int, int]) -> None:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux

    (out / "levels").mkdir(parents=True, exist_ok=True)
    fovy = 35.0
    stage = Usd.Stage.CreateNew(str(out / "stage.usda"))
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    world = UsdGeom.Xform.Define(stage, "/world")
    stage.SetDefaultPrim(world.GetPrim())
    sun = UsdLux.DistantLight.Define(stage, "/world/sun")
    sun.CreateIntensityAttr(3.0)
    UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(40, 0, 35))
    sky = UsdLux.DomeLight.Define(stage, "/world/sky")
    sky.CreateIntensityAttr(1.0)
    sky.CreateColorAttr(Gf.Vec3f(0.75, 0.82, 1.0))
    views, index = [], {}
    for i, folder in enumerate(assets):
        levels = levels_of(folder / "model.usda")
        entry = index[folder.name] = {"levels": levels, "frames": {}}
        box = None
        for j, level in enumerate(levels):
            b = flatten_level(folder / "model.usda", level, out / "levels" / f"{folder.name}_{level}.usdc")
            box = b if box is None else box
            for k, paint in enumerate((None, PAINT)):
                origin = np.array([i * SPACING, (1 + j + 3 * k) * SPACING, 0.0])
                p = UsdGeom.Xform.Define(stage, f"/world/{folder.name}_{level}_{k}")
                p.AddTranslateOp().Set(Gf.Vec3d(*origin))
                p.GetPrim().GetReferences().AddReference(f"./levels/{folder.name}_{level}.usdc")
                if paint:
                    UsdGeom.PrimvarsAPI(p).CreatePrimvar("body_color", Sdf.ValueTypeNames.Color3f, UsdGeom.Tokens.constant).Set(Gf.Vec3f(*paint))
                for name, T in views_for(box, origin, fovy).items():
                    entry["frames"][f"{level}/{name}/{'painted' if paint else 'plain'}"] = len(views)
                    views.append(T)
        for name, T in views_for(box, np.array([i * SPACING, 0.0, 0.0]), fovy).items():
            entry["frames"][f"empty/{name}"] = len(views)
            views.append(T)
    stage.GetRootLayer().Save()
    # each view drawn REPEAT times in a row and the last one kept: a saved image can be a frame or two behind its view
    (out / "views.jsonl").write_text("".join((json.dumps({"T_world_cam": T}) + "\n") * REPEAT for T in views))
    header = {"usd": "stage.usda", "bodies_key": '["world"] [0] []', "moving": [], "hidden": [], "camera": {"width": size[0], "height": size[1], "fovy": fovy}}
    still = json.dumps({"e": [[0, 0, 0]], "a": [[1, 0, 0, 0, 1, 0, 0, 0, 1]], "b": []})
    (out / "dump.jsonl").write_text(json.dumps(header) + "\n" + (still + "\n") * (len(views) * REPEAT))
    (out / "index.json").write_text(json.dumps(index, indent=1))
    frames = out / "frames"
    frames.mkdir(exist_ok=True)
    subprocess.run([bench, "stage.usda", "dump.jsonl", "--look-json", '{"lod_pixels":0,"pipelined_rendering":false}', "--views", "views.jsonl", "--width", str(size[0]),
                    "--height", str(size[1]), "--frames", "2", "--warmup", "4", "--format", "rgb", "--save", "frames",
                    "--save-at", ",".join(str(k * REPEAT + REPEAT - 1) for k in range(len(views)))], cwd=out, check=True, stdout=subprocess.DEVNULL,
                   env={**os.environ, "USDCAM_CACHE": "off"})  # a one-off stage: nothing to keep in usdcam's scene cache


def srgb_lab(rgb8: np.ndarray) -> np.ndarray:
    c = np.asarray(rgb8, float) / 255
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = np.atleast_2d(lin) @ M.T / np.array([0.9505, 1.0, 1.089])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.c_[116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])]


def frame(out: Path, k: int) -> np.ndarray:
    return np.asarray(Image.open(frame_path(out, k)).convert("RGB"))


def measure(out: Path) -> dict:
    """Per asset and level vs high, per view: "mean" = dE of mean colors, "pixel" = mean dE over pixels both draw."""
    index = json.loads((out / "index.json").read_text())
    result = {}
    for asset, entry in index.items():
        fr = entry["frames"]
        drawn = {}
        for key, k in fr.items():
            if not key.startswith("empty/"):
                img, empty = frame(out, k), frame(out, fr[f"empty/{key.split('/')[1]}"])
                drawn[key] = (img, np.abs(img.astype(int) - empty.astype(int)).max(-1) > MASK_STEP)
        res = result[asset] = {}
        high = entry["levels"][0]
        for level in entry["levels"][1:]:
            per = {}
            for key, (img, mask) in drawn.items():
                lv, view, paint = key.split("/")
                hi_img, hi_mask = drawn[f"{high}/{view}/{paint}"]
                if lv != level or not mask.any() or not hi_mask.any():
                    continue
                both = mask & hi_mask
                pixel = float(np.linalg.norm(srgb_lab(img[both]) - srgb_lab(hi_img[both]), axis=1).mean()) if both.any() else None
                per[f"{view}/{paint}"] = {"mean": round(float(np.linalg.norm(srgb_lab(img[mask].mean(0)) - srgb_lab(hi_img[hi_mask].mean(0)))), 1),
                                          "pixel": round(pixel, 1) if pixel is not None else None}
            res[level] = {"views": per, **{m: round(float(np.mean([v[m] for v in per.values() if v[m] is not None])), 1) if per else None for m in ("mean", "pixel")}}
    (out / "result.json").write_text(json.dumps(result, indent=1))
    return result


ROWS = [("side", "plain"), ("top", "plain"), ("side", "painted"), ("top", "painted")]


def frame_path(out: Path, k: int) -> str:
    return str((out / "frames" / f"frame_{k * REPEAT + REPEAT - 1:05d}.png").resolve())


def sheet_rows(out: Path, asset: str, result: dict, prefix: str = "") -> list:
    """One sheet row per view (side, top, plain and painted), one tile per level, high first, captioned with its delta E."""
    entry = json.loads((out / "index.json").read_text())[asset]
    rows = []
    for view, paint in ROWS:
        tiles = []
        for lv in entry["levels"]:
            d = result.get(asset, {}).get(lv, {}).get("views", {}).get(f"{view}/{paint}")
            tiles.append({"image": frame_path(out, entry["frames"][f"{lv}/{view}/{paint}"]),
                          "caption": f"{lv}" + (f"  mean dE {d['mean']}, pixel dE {d['pixel']}" if d else "")})
        rows.append({"title": f"{prefix}{view}, {'body_color set' if paint == 'painted' else 'as shipped'}", "tiles": tiles})
    return rows


def make_sheets(jobs: list) -> None:
    """Every sheet spec in one `dtk markup_image batch` run."""
    if jobs:
        subprocess.run(["dtk", "markup_image", "batch", "-"], input="".join(json.dumps(j) + "\n" for j in jobs), text=True, check=True, stdout=subprocess.DEVNULL)


def compare(before: Path, after: Path, out: Path) -> None:
    rb, ra = json.loads((before / "result.json").read_text()), json.loads((after / "result.json").read_text())
    ib, ia = json.loads((before / "index.json").read_text()), json.loads((after / "index.json").read_text())
    lines = ["asset | level | before mean dE | after mean dE | before pixel dE | after pixel dE", "--- | --- | --- | --- | --- | ---"]
    jobs = []
    for asset in sorted(set(rb) | set(ra)):
        if asset in ib and asset in ia:
            rows = [r for pair in zip(sheet_rows(before, asset, rb, "BEFORE: "), sheet_rows(after, asset, ra, "AFTER: ")) for r in pair]
            jobs.append({"title": f"{asset}: each level drawn alone, before and after", "rows": rows, "output": str((out / f"{asset}.jpg").resolve()), "quality": 85})
        for level in sorted(set(rb.get(asset, {})) | set(ra.get(asset, {})), key=lambda n: ORDER.index(n) if n in ORDER else 9):
            b, a = rb.get(asset, {}).get(level, {}), ra.get(asset, {}).get(level, {})
            lines.append(f"{asset} | {level} | {b.get('mean')} | {a.get('mean')} | {b.get('pixel')} | {a.get('pixel')}")
    make_sheets(jobs)
    (out / "table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("assets", nargs="*")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bench")
    p.add_argument("--label", default="now")
    p.add_argument("--size", default="480x360")
    p.add_argument("--compare", nargs=2, type=Path)
    a = p.parse_args()
    if a.compare:
        a.out.mkdir(parents=True, exist_ok=True)
        compare(*a.compare, a.out)
        return
    folders = [Path(x).expanduser() if os.sep in x else ASSETS / x for x in a.assets]
    folders = [f for f in folders if len(levels_of(f / "model.usda")) > 1]
    out = a.out / a.label
    out.mkdir(parents=True, exist_ok=True)
    render(folders, out, a.bench, tuple(int(v) for v in a.size.split("x")))
    result = measure(out)
    make_sheets([{"title": f"{asset}: each level drawn alone", "rows": sheet_rows(out, asset, result), "output": str((out / f"{asset}.jpg").resolve()), "quality": 85} for asset in result])
    for asset in result:
        print(asset, {lv: (r["mean"], r["pixel"]) for lv, r in result[asset].items()})


if __name__ == "__main__":
    main()
