"""Fit the camera's global tone (look layer: dimos:look:agxContrast, blackPoint, and the ambient's exposure) so each
material's rendered brightness lands on the real frames' (y = x in log brightness), from material_match.py's
per-material medians (sim_ids pixel picking over every viewframe).

    python tone_fit.py MATCH.json [--contrast C] [--black-point B] [--materials look:slab look:wall ...]

It replays the sim camera's tone pass for grey in numpy (usdcam's TONE shader: AgX's log2 encoding with the
contrast about middle grey, Blender's AgX LUT, the 2.4 power, sRGB, the night grade's tints and black point), turns
each material's rendered code back into the light that made it under the current tone, and searches contrast,
black point and an exposure factor (to multiply the sky DomeLight's intensity by) for the least squared log error.
"""

import argparse
import json
from pathlib import Path

import numpy as np

LUT = Path.home() / ".cache/dimos/data/58f60b60ee51aecd98e0c2b35233dd5f/agx_base_srgb.npz"
LUM = np.array([0.2126, 0.7152, 0.0722])


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


class Tone:
    def __init__(self, shadow_tint=(0.97, 0.98, 1.03), highlight_tint=(1.05, 1.0, 0.92)):
        agx = np.load(LUT)
        self.lut, self.egamut, (self.low, self.high) = agx["lut"], agx["rec709_to_egamut"], agx["log2_range"]
        self.n = round(len(self.lut) ** (1 / 3)) if self.lut.ndim == 2 else self.lut.shape[0]
        self.lut = self.lut.reshape(self.n, self.n, self.n, 3).astype(float)
        if self.lut.max() > 2:  # stored as 16-bit codes
            self.lut /= 65535.0
        self.shadow_tint, self.highlight_tint = np.array(shadow_tint), np.array(highlight_tint)

    def lookup(self, e):
        """The LUT along its grey diagonal (r = g = b = e), linearly between its entries."""
        x = np.clip(e, 0, 1) * (self.n - 1)
        i = np.clip(np.floor(x).astype(int), 0, self.n - 2)
        f = (x - i)[..., None]
        return self.lut[i, i, i] * (1 - f) + self.lut[i + 1, i + 1, i + 1] * f

    def shown(self, light, contrast, black_point):
        """The 0-255 luma a grey surface of linear `light` is shown as."""
        light = np.asarray(light, float)
        g = self.egamut @ np.ones(3)
        stops = np.log2(np.maximum(light[..., None] * g, 2.0 ** self.low))
        e = np.clip((stops - self.low) / (self.high - self.low), 0, 1)
        pivot = (np.log2(0.18) - self.low) / (self.high - self.low)
        e = np.clip(pivot + contrast * (e - pivot), 0, 1)
        code = srgb(np.clip(self.lookup(e.mean(-1)), 0, 1) ** 2.4)
        luma = code @ LUM
        t = np.clip((luma - 0.1) / 0.8, 0, 1)
        tint = self.shadow_tint + (self.highlight_tint - self.shadow_tint) * (t * t * (3 - 2 * t))[..., None]
        out = np.maximum(code * tint - black_point, 0) / (1 - black_point)
        return 255 * (out @ LUM)

    def light_for(self, shown, contrast, black_point):
        """The light that is shown as `shown` (searched over 2^-14 .. 2^6)."""
        grid = 2.0 ** np.linspace(-14, 6, 4000)
        codes = self.shown(grid, contrast, black_point)
        return np.interp(shown, codes, grid)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("match", type=Path)
    parser.add_argument("--contrast", type=float, default=1.7, help="the tone the match was rendered with")
    parser.add_argument("--black-point", type=float, default=0.02)
    parser.add_argument("--materials", nargs="*", help="keys to fit (default: every material with 20000+ pixels)")
    parser.add_argument("--min-pixels", type=int, default=20000)
    args = parser.parse_args()

    tone = Tone()
    rows = [r for r in json.loads(args.match.read_text())
            if (r["key"] in args.materials if args.materials else r["pixels"] >= args.min_pixels)]
    real = np.array([r["luma_real"] for r in rows])
    sim = np.array([r["luma_sim"] for r in rows])
    weight = np.sqrt([r["pixels"] for r in rows])
    light = tone.light_for(sim, args.contrast, args.black_point)
    best = None
    for contrast in np.arange(0.4, 2.01, 0.025):
        for black_point in np.arange(0.0, 0.081, 0.01):
            for exposure in 2.0 ** np.arange(-2, 2.01, 0.05):
                shown = tone.shown(light * exposure, contrast, black_point)
                err = np.sum(weight * (np.log(np.maximum(shown, 1)) - np.log(real)) ** 2) / weight.sum()
                if best is None or err < best[0]:
                    best = (err, contrast, black_point, exposure)
    err0 = np.sum(weight * (np.log(sim) - np.log(real)) ** 2) / weight.sum()
    err, contrast, black_point, exposure = best
    shown = tone.shown(light * exposure, contrast, black_point)
    print(f"rms log error {np.sqrt(err0):.3f} -> {np.sqrt(err):.3f}: contrast {contrast:.3f}, black point "
          f"{black_point:.2f}, exposure x{exposure:.3f} (multiply the sky DomeLight's intensity)")
    print(f"{'material':30s} {'real':>5s} {'now':>5s} {'fit':>5s}")
    for r, s, f in zip(rows, sim, shown):
        print(f"{r['key'][:30]:30s} {r['luma_real']:5.0f} {s:5.0f} {f:5.0f}")
