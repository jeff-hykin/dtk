"""Fit a live scene's night lighting to the real frames: the sky's ambient (a factor on the sky layer's DomeLight),
the street lamps' intensity, and the size of their glowing heads, so pool centres, the road between lamps, the
frame's shadows and the lamp heads match the photos (night_look.py then writes them into the look layer).

    python night_fit.py SIM_LIVE WORK --usdcam PATH [--cone 70 --softness 0.4] [--viewframes vf13 vf21 ...]

It renders every viewframe twice through usdcam with a neutral grade and a linear tone (sim_live/camera.json's lens):
the ambient alone (lamps off) and the lamps alone (dome off, each lamp at 1/LAMP_SCALE of night_look's default), so
any mix a * ambient + i * lamps is known in linear light. Ground pixels (from the depth: below the camera, within
30 m) are binned by their distance to the nearest lamp; each bin's median, and each frame's 10th percentile (its
shadows), is compared with the photo's, the mix passed through the look's own tone (tone_fit.Tone: AgX, contrast,
tints, black point), and a and i are searched for the least squared log error. Lamp heads: the photo's saturated
blob at each visible head's projection gives its radius in meters (the glow size).
"""

import argparse
import json
import re
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from night_look import street_lamps
from tone_fit import LUM, Tone

LAMP_SCALE = 10.0  # the lamps-only pass at 1/10 of night_look's default intensity, so it never clips at 1
BINS = [0.0, 3.0, 6.0, 10.0, 15.0, 25.0]


def neutral_overlay(live: Path, out: Path, lamps: list, dome: float, intensity: float, cone: float, softness: float, ground: float):
    """A root over the live scene: the grade neutral (no tints, black point, grain, vignette, glow, bloom), the dome
    at `dome` times its own, and the street lamps at `intensity` (none when 0)."""
    sky = float(re.search(r"float inputs:intensity = ([0-9.eE+-]+)", (live / "layers" / "sky.usda").read_text()).group(1))
    lights = "".join(f'''        def DiskLight "{oid}"
        {{
            float inputs:intensity = {intensity:g}
            bool inputs:normalize = 1
            float inputs:radius = 0.15
            float inputs:shaping:cone:angle = {cone:g}
            float inputs:shaping:cone:softness = {softness:g}
            double3 xformOp:translate = ({h[0]:.3f}, {h[1]:.3f}, {h[2] - 0.15:.3f})
            uniform token[] xformOpOrder = ["xformOp:translate"]
        }}
''' for oid, h in lamps) if intensity > 0 else ""
    out.write_text(f'''#usda 1.0
(
    defaultPrim = "dimpi5_loop"
    subLayers = [@{live / "scene.usda"}@]
)

over "dimpi5_loop"
{{
    over "look"
    {{
        custom bool dimos:look:sceneLamps = {1 if intensity > 0 else 0}
        custom color3f dimos:look:shadowTint = (1, 1, 1)
        custom color3f dimos:look:highlightTint = (1, 1, 1)
        custom float dimos:look:shadowSaturation = 1
        custom float dimos:look:blackPoint = 0
        custom float dimos:look:grain = 0
        custom float dimos:look:vignette = 0
        custom float dimos:look:lampGlow = 0
        custom float dimos:look:bloom = 0
        custom float dimos:look:ao = 0
        custom float dimos:look:contactShadow = 0
        custom color3f dimos:look:groundAlbedo = ({ground:g}, {ground:g}, {ground:g})
    }}

    over "sky"
    {{
        float inputs:intensity = {sky * dome:g}
    }}

    over "lamps" (
        active = false
    )
    {{
    }}

    over "night" (
        active = false
    )
    {{
    }}

    def Scope "fit_lamps"
    {{
{lights}    }}
}}
''')


def dome_luminance(live: Path) -> float:
    """The sky DomeLight's mean radiance (luminance) as usdcam lights a surface with it: intensity times its latlong
    texture's mean over the sphere, each row weighted by the solid angle it spans."""
    import cv2
    sky = (live / "layers" / "sky.usda").read_text()
    intensity = float(re.search(r"float inputs:intensity = ([0-9.eE+-]+)", sky).group(1))
    path = live / "layers" / re.search(r"inputs:texture:file = @([^@]+)@", sky).group(1)
    image = cv2.imread(str(path), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)[..., ::-1].astype(float)
    weight = np.sin(np.pi * (np.arange(image.shape[0]) + 0.5) / image.shape[0])[:, None]
    return intensity * float(((image @ LUM) * weight).sum() / (weight.sum() * image.shape[1]))


def linear(png: Path) -> np.ndarray:
    """A linear-tone render's light (luma), its sRGB code undone (it clips at 1)."""
    c = np.asarray(Image.open(png).convert("RGB"), float) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return lin @ LUM


def world_points(depth_png: Path, K: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Each pixel's world point from the millimeter depth along the optical axis (NaN where nothing was drawn)."""
    d = np.asarray(Image.open(depth_png), float) / 1000.0
    h, w = d.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    x, y = (u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d
    cam = np.stack([x, y, d, np.ones_like(d)], -1)
    pts = cam @ T.T
    pts[d <= 0] = np.nan
    return pts[..., :3]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sim_live", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--usdcam", required=True)
    parser.add_argument("--cone", type=float, default=70.0)
    parser.add_argument("--softness", type=float, default=0.4)
    parser.add_argument("--lamp", type=float, default=250.0, help="night_look's default lamp intensity (the fit scales it)")
    parser.add_argument("--viewframes", nargs="*", help="names (prefixes) to use; default every viewframe")
    parser.add_argument("--contrast", type=float, help="the look's AgX contrast (default: the live look layer's)")
    parser.add_argument("--black-point", type=float, help="default: the live look layer's")
    parser.add_argument("--rerender", action="store_true")
    args = parser.parse_args()

    live = args.sim_live / "live"
    look = (live / "layers" / "look.usda").read_text()
    attr = lambda name, d: float(m.group(1)) if (m := re.search(rf"{name} = ([0-9.eE+-]+)", look)) else d
    contrast = args.contrast or attr("dimos:look:agxContrast", 1.0)
    black_point = args.black_point if args.black_point is not None else attr("dimos:look:blackPoint", 0.0)
    tints = [tuple(float(v) for v in re.search(rf"{n} = \(([^)]*)\)", look).group(1).split(","))
             for n in ("dimos:look:shadowTint", "dimos:look:highlightTint")]
    tone = Tone(*tints)
    lamps = street_lamps(live)
    cam = json.loads((args.sim_live / "camera.json").read_text())
    K = np.array(cam["K"], float)
    vfs = json.loads((args.sim_live / "verify" / "viewframes.json").read_text())["viewframes"]
    correction = np.array(json.loads((args.sim_live / "verify" / "night2_1.4" / "render.json").read_text())["pose_correction"])
    if args.viewframes:
        vfs = [v for v in vfs if any(v["name"].startswith(p) for p in args.viewframes)]
    args.work.mkdir(parents=True, exist_ok=True)
    poses = args.work / "poses.jsonl"
    with poses.open("w") as f:
        for v in vfs:
            f.write(json.dumps({"name": v["name"], "T_world_cam": (np.array(v["T_map_cam"]) @ correction).tolist()}) + "\n")
    # The basis passes (light is linear before the tone curve): the dome with shiny surfaces reflecting a black ground,
    # the same reflecting a white one (their difference is the ground reflection per unit albedo), and the lamps alone.
    lamps_dir = f"lamps_c{args.cone:g}_s{args.softness:g}"
    for name, dome, intensity, ground in (("ambient", 1.0, 0.0, 0.0), ("ground", 1.0, 0.0, 1.0), (lamps_dir, 0.0, args.lamp / LAMP_SCALE, 0.0)):
        stage = args.work / f"{name}.usda"
        neutral_overlay(live, stage, lamps, dome, intensity, args.cone, args.softness, ground)
        out = args.work / name
        if args.rerender or not out.exists():
            out.mkdir(exist_ok=True)
            subprocess.run([args.usdcam, "poses", str(stage), "--camera-info", str(args.sim_live / "camera.json"),
                            "--out-dir", str(out), "--depth", "--look", '{"tone_map": "linear"}'],
                           stdin=poses.open(), check=True, capture_output=True)

    # Per viewframe: ground pixels binned by distance to the nearest lamp; the frame's shadows (10th percentile).
    heads = np.array([h for _, h in lamps])
    rows, heads_seen, ground_lights = [], [], []
    for v in vfs:
        real = np.asarray(Image.open(args.sim_live / v["file"]).convert("RGB"), float) @ LUM
        amb, lam = linear(args.work / "ambient" / f"{v['name']}.png"), linear(args.work / lamps_dir / f"{v['name']}.png")
        grd = linear(args.work / "ground" / f"{v['name']}.png") - amb
        if real.shape != amb.shape:
            continue
        T = np.array(v["T_map_cam"]) @ correction
        pts = world_points(args.work / "ambient" / f"{v['name']}_depth.png", K, T)
        eye = T[:3, 3]
        ground = (pts[..., 2] < eye[2] - 0.3) & (np.linalg.norm(pts - eye, axis=-1) < 30)
        near = np.min(np.linalg.norm(pts[..., None, :2] - heads[None, None, :, :2], axis=-1), axis=-1)
        if ground.sum() > 400:
            ground_lights.append(float(np.median(amb[ground & (np.linalg.norm(pts - eye, axis=-1) < 15)])))
        for lo, hi in zip(BINS[:-1], BINS[1:]):
            m = ground & (near >= lo) & (near < hi)
            if m.sum() > 400:
                rows.append(("bin", v["name"], lo, np.median(real[m]), np.median(amb[m]), np.median(lam[m]), m.sum(), np.median(grd[m])))
        pick = np.random.default_rng(0).choice(real.size, 2000, replace=False)
        rows.append(("p10", v["name"], -1, np.percentile(real, 10), amb.ravel()[pick], lam.ravel()[pick], real.size, grd.ravel()[pick]))
        # Each lamp head in view, unoccluded: the photo's saturated blob around its projection.
        local = (np.linalg.inv(T) @ np.c_[heads, np.ones(len(heads))].T).T
        for p in local:
            if p[2] <= 1 or p[2] > 60:
                continue
            u, w = K[0, 0] * p[0] / p[2] + K[0, 2], K[1, 1] * p[1] / p[2] + K[1, 2]
            if not (30 <= u < real.shape[1] - 30 and 30 <= w < real.shape[0] - 30):
                continue
            d = np.asarray(Image.open(args.work / "ambient" / f"{v['name']}_depth.png"), float)[int(w), int(u)] / 1000.0
            if d > 0 and d < p[2] - 1.0:
                continue
            win = real[int(w) - 30:int(w) + 30, int(u) - 30:int(u) + 30]
            area = (win >= 250).sum()
            if area > 0:
                heads_seen.append(np.sqrt(area / np.pi) * p[2] / K[1, 1])

    # The ground's albedo: its ambient-only light (no occlusion, no lamps) over the light the dome casts on it.
    dome_lum = dome_luminance(live)
    ground_light = [g for g in ground_lights if np.isfinite(g)]
    albedo = float(np.median(ground_light) / dome_lum) if ground_light and dome_lum > 0 else float("nan")
    bins = [r for r in rows if r[0] == "bin"]
    frames = [r for r in rows if r[0] == "p10"]
    # The tone curve as a table in log light, so each evaluation is an interpolation (milliseconds).
    grid = np.linspace(-14, 6, 4000)
    table = tone.shown(2.0 ** grid, contrast, black_point)
    show = lambda light: np.interp(np.log2(np.maximum(light, 2.0 ** -14)), grid, table)
    g = albedo if np.isfinite(albedo) else 0.0
    B_real = np.log(np.maximum([r[3] for r in bins], 1))
    B_amb = np.array([r[4] + g * r[7] for r in bins])
    B_lam = np.array([r[5] for r in bins])
    B_w = np.sqrt([r[6] for r in bins])
    F_real = np.log(np.maximum([r[3] for r in frames], 1))
    F_amb = np.stack([r[4] + g * r[7] for r in frames])
    F_lam = np.stack([r[5] for r in frames])

    def cost(a, i):
        err = np.sum(B_w * (np.log(np.maximum(show(a * B_amb + i * B_lam), 1)) - B_real) ** 2) / B_w.sum()
        p10 = np.percentile(show(a * F_amb + i * F_lam), 10, axis=1)
        shadow = np.mean((np.log(np.maximum(p10, 1)) - F_real) ** 2)
        return err + shadow, err, shadow

    # Least squares over log2 of the two weights (bins weighted by sqrt pixels, each frame's shadows as one residual).
    from scipy.optimize import least_squares

    def residuals(x):
        a, i = 2.0 ** x
        rb = np.sqrt(B_w / B_w.sum()) * (np.log(np.maximum(show(a * B_amb + i * B_lam), 1)) - B_real)
        p10 = np.percentile(show(a * F_amb + i * F_lam), 10, axis=1)
        rf = (np.log(np.maximum(p10, 1)) - F_real) / np.sqrt(len(F_real))
        return np.concatenate([rb, rf])

    starts = [(x0, y0) for x0 in (-2.0, 0.0) for y0 in (0.0, 4.0)]
    fits = [least_squares(residuals, s0, bounds=([-6, -6], [2, 10]), diff_step=0.05) for s0 in starts]
    sol = min(fits, key=lambda f: f.cost)
    a, i = 2.0 ** sol.x
    total, err, shadow = cost(a, i)
    best = (total, a, i, err, shadow)
    total, a, i, err, shadow = best
    print(f"{len(lamps)} lamps, {len(bins)} ground bins over {len(frames)} frames")
    print(f"ground albedo {albedo:.3f}: median ambient-only ground light within 15 m over {len(ground_light)} viewframes / "
          f"dome radiance {dome_lum:.4f} (night_look --ground-albedo {albedo:.3f} --ground-albedo-source "
          f"'night_fit.py: ground light / dome radiance, {len(ground_light)} viewframes')")
    print(f"fit: ambient x{a:.3f}, lamp intensity {args.lamp * i / LAMP_SCALE:.1f} (night_look --ambient {a:.3f} --lamp "
          f"{args.lamp * i / LAMP_SCALE:.1f} {args.cone:g} {args.softness:g}); rms log error {np.sqrt(err):.3f} bins, "
          f"{np.sqrt(shadow):.3f} shadows")
    print(f"{'viewframe':28s} {'bin':>8s} {'real':>5s} {'now':>5s} {'fit':>5s}")
    for r in bins:
        now = tone.shown(r[4], contrast, black_point)
        fit = show(a * (r[4] + g * r[7]) + i * r[5])
        print(f"{r[1][:28]:28s} {r[2]:5.0f}-m {r[3]:5.0f} {now:5.0f} {fit:5.0f}")
    for r in frames:
        print(f"{r[1][:28]:28s} {'p10':>8s} {r[3]:5.0f} {np.percentile(tone.shown(r[4], contrast, black_point), 10):5.0f} "
              f"{np.percentile(show(a * (r[4] + g * r[7]) + i * r[5]), 10):5.0f}")
    if heads_seen:
        print(f"lamp heads in the photos: {len(heads_seen)} seen, saturated radius median {np.median(heads_seen):.2f} m "
              f"(glow size: night_look --glow STRENGTH {np.median(heads_seen):.2f})")
