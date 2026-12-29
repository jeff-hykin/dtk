"""The street's materials per detail level: the levels differ mostly here, not in geometry.

  low     flat colours (the looks' tints; paint flat white / yellow).
  medium  a tiling colour texture per look at its real size, no normal or roughness maps (the page shows it at
          512 px): asphalt Asphalt025C (3 m), sidewalk Concrete042A with its 1.5 m scored joints (3 m), curb and
          gutter Concrete034 (1.1 m); clean flat paint.
  high    the same sets as full 1K PBR (colour, normal, roughness: ~/.cache/recording2sim/materials/<set>), paint a
          lightly worn line texture (paint_worn.png, made here).
No tyre bands, stain patches or tone overlays: square decals and stripes read as fake (Jeff, 2026-12-19); wear may
come back only subtle and shapeless.

    from street_looks import LOOKS, make_textures
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

MAT = Path.home() / ".cache" / "recording2sim" / "materials"
OWN = MAT / "street"
TINT = {"asphalt": (0.085, 0.085, 0.09), "gutter": (0.36, 0.35, 0.33), "curb": (0.5, 0.49, 0.46), "slab": (0.42, 0.41, 0.39),
        "ramp": (0.46, 0.45, 0.42), "concrete": (0.45, 0.45, 0.43), "joint": (0.2, 0.2, 0.19), "paint_white": (0.8, 0.8, 0.78),
        "paint_yellow": (0.75, 0.55, 0.08), "warning": (0.50, 0.42, 0.29), "cover": (0.06, 0.06, 0.06), "well": (0.07, 0.05, 0.035),
        "decal_tyre": (0.03, 0.03, 0.03), "decal_stain": (0.04, 0.04, 0.04), "decal_macro": (0.0, 0.0, 0.0)}
GROUND = ("asphalt", "gutter", "curb", "slab", "ramp", "concrete", "joint", "cover", "well")


def _set(folder, tile):
    f = MAT / folder
    return {"color": str(f / "color.png"), "normal": str(f / "normal.png"), "roughness": str(f / "roughness.png"), "tile_m": tile}


SYNTH_PX_M = 256  # the processed sets' pixels a metre (3.9 mm a pixel)
# their repeats: past the distance their grain is resolved at street level; the sidewalk's a whole number of its
# 1.5 m slabs, so the joints run on across the repeat
SYNTH_M = {"asphalt": 16.0, "asphalt011": 16.0, "sidewalk": 15.0}
SIDEWALK_HI_M, SIDEWALK_HI_PX = 12.0, 4096  # the medium sidewalk (Concrete042A): 8 x 8 slabs, 2.9 mm a pixel
SIDEWALK_NORMAL_M = json.loads((MAT / "street" / "sidewalk_normal.json").read_text())["tile_m"] if (MAT / "street" / "sidewalk_normal.json").exists() else 7.5  # the high sidewalk: sidewalk_slabs.py's `normal` (5 x 5 slabs of 1.5 m)
CURB_JOINT_M = 3.0  # cast curb sections 10 ft long: a tooled joint every 3 m (the curb's texture runs along it)


def _colour(name):
    """The look's colour map: its photo-tuned copy (recording2sim_verify tune_texture_colour.py) when there is one."""
    tuned = OWN / f"{name}_color_tuned.jpg"
    return str(tuned if tuned.exists() else OWN / f"{name}_color.jpg")


def _own(name, tile):
    return {"color": _colour(name), "normal": str(OWN / f"{name}_normal.jpg"), "roughness": str(OWN / f"{name}_roughness.jpg"), "tile_m": tile}


def _colour_only(name, tile):
    return {"color": str(OWN / f"{name}_color.jpg"), "tile_m": tile}


LOOKS = {
    "low": {lk: {"tint": TINT[lk]} for lk in TINT},
    "medium": {
        "asphalt": _own("asphalt", SYNTH_M["asphalt"]), "slab": _own("sidewalk_hi", SIDEWALK_HI_M), "ramp": _own("sidewalk_hi", SIDEWALK_HI_M),
        "curb": _colour_only("curb", 1.1), "gutter": _colour_only("curb", 1.1), "concrete": _colour_only("curb", 1.1),
    },
    "high_extra": {},
    "high": {
        "asphalt": _own("asphalt011", SYNTH_M["asphalt011"]), "slab": _own("sidewalk_normal", SIDEWALK_NORMAL_M), "ramp": _own("sidewalk_normal", SIDEWALK_NORMAL_M), "curb": _own("curb_hi", CURB_JOINT_M),
        "gutter": {**_own("curb", 1.1), "color": str(OWN / "gutter_color.jpg")}, "concrete": _own("curb", 1.1),
        "paint_white": {"color": str(OWN / "paint_worn.png"), "alpha": True, "tile_m": 3.0}, "paint_yellow": {"color": str(OWN / "paint_worn.png"), "alpha": True, "tile_m": 3.0},
    },
}
WARNING_RGB = (245, 187, 0)  # a curb ramp's detectable-warning panel, sRGB: Federal yellow (FED-STD-595 33538), the usual cast-in panel
WORLD_UV = ("asphalt", "gutter")  # textured in the plan's own frame: one continuous asphalt across junctions and arms
LOOKS.pop("high_extra")
LOOKS["low"]["warning"] = {"tint": tuple(float(((c / 255 + 0.055) / 1.055) ** 2.4) for c in WARNING_RGB)}
LOOKS["medium"]["warning"] = {"color": str(OWN / "warning_color.png"), "tile_m": 0.3}
LOOKS["high"]["warning"] = {"color": str(OWN / "warning_worn_color.png"), "normal": str(OWN / "warning_normal.png"), "tile_m": 0.3}
for _lv in ("medium", "high"):
    for _lk, _v in LOOKS[_lv].items():
        _v.setdefault("tint", TINT[_lk])
        if _lk in WORLD_UV:
            _v["world_uv"] = True


def variation(xy):
    """A subtle, shapeless brightness variation over the plan (x 1 +- ~3%): three long sines at periods that never
    line up (37, 53, 89 m), far longer than any view, so no patch or period shows; per vertex, smooth."""
    xy = np.atleast_2d(xy)
    x, y = xy[:, 0], xy[:, 1]
    v = np.sin(x / 37.0 * 2 * np.pi + 0.7 * np.sin(y / 61.0)) + np.sin((0.6 * x + 0.8 * y) / 53.0 * 2 * np.pi) + np.sin((0.8 * x - 0.6 * y) / 89.0 * 2 * np.pi)
    return 1.0 + 0.01 * v


def _wrap_blur(img, sigma):
    """A Gaussian blur of a tiling image, wrapping round its edges; a wide blur done on the image shrunk (a blur
    that wide keeps nothing finer than the shrink loses)."""
    import cv2

    h, w = img.shape[:2]
    k = max(1, int(sigma // 4))
    small = cv2.resize(img, (max(1, w // k), max(1, h // k)), interpolation=cv2.INTER_AREA) if k > 1 else img
    sh, sw = small.shape[:2]
    big = np.tile(small, (3, 3, 1) if small.ndim == 3 else (3, 3))
    blur = cv2.GaussianBlur(big, (0, 0), sigma / k)[sh: 2 * sh, sw: 2 * sw]
    return cv2.resize(blur, (w, h), interpolation=cv2.INTER_LINEAR) if k > 1 else blur


def _highpass(img, tile_px):
    """The tile without its large shapes: the image less its blur at a quarter of the tile, plus its mean (the
    blotches that would repeat go; the grain stays)."""
    f = img.astype(np.float32)
    mean = f.reshape(-1, f.shape[-1] if f.ndim == 3 else 1).mean(0)
    return f - _wrap_blur(f, tile_px / 4 / 3) + mean


def _synth(src, out_px, cell_px, rng, snap_px=None, rows=256):
    """A larger tile made from a small one without its period (stochastic tiling, Heitz & Neyret 2018, baked): a
    triangular lattice of cells cell_px apart over the output, each lattice vertex a random offset into the source;
    each pixel the variance-preserving blend of its three vertices' samples (weights squared, normalised), so seams
    never show and the source's period is gone. snap_px: offsets in whole multiples of it and no blending (each
    pixel its own cell's: sidewalk slabs on the slab grid, their joints kept). Made `rows` rows at a time."""
    h, w = src.shape[:2]
    n = out_px
    src = src.astype(np.float32)
    chans = src.shape[2] if src.ndim == 3 else 1
    out = np.empty((n, n, chans), np.float32)
    s3 = np.sqrt(3) / 2
    m = int(round(n / cell_px))
    off = rng.integers(0, max(h, w), size=(m + 2, m + 2, 2))
    mean = src.reshape(-1, chans).mean(0)
    srcc = src.reshape(h, w, chans)
    for y0 in range(0, n, rows):
        yy, xx = np.mgrid[y0: min(n, y0 + rows), 0:n].astype(np.float32)
        if snap_px:
            k = int(round(cell_px / snap_px)) * snap_px
            mm = n // k
            ci, cj = (xx // k).astype(int) % mm, (yy // k).astype(int) % mm
            o = (off[ci, cj] // snap_px) * snap_px
            out[y0: y0 + len(yy)] = srcc[((yy + o[..., 1]) % h).astype(int), ((xx + o[..., 0]) % w).astype(int)]
            continue
        u = xx / cell_px - yy / (cell_px * s3) * 0.5
        v = yy / (cell_px * s3)
        iu, iv = np.floor(u).astype(int), np.floor(v).astype(int)
        fu, fv = u - iu, v - iv
        upper = (fu + fv) > 1
        verts = [(iu + upper, iv + upper), (iu + 1, iv), (iu, iv + 1)]
        W = [np.where(upper, fu + fv - 1, 1 - fu - fv), np.where(upper, 1 - fv, fu), np.where(upper, 1 - fu, fv)]
        acc = np.zeros(yy.shape + (chans,), np.float32)
        norm = np.zeros(yy.shape, np.float32)
        for (a, b), wt in zip(verts, W):
            o = off[a % m, b % m]
            samp = srcc[((yy + o[..., 1]) % h).astype(int), ((xx + o[..., 0]) % w).astype(int)]
            w2 = wt.astype(np.float32) ** 2
            acc += w2[..., None] * (samp - mean)
            norm += w2 ** 2
        out[y0: y0 + len(yy)] = acc / np.sqrt(norm)[..., None] + mean
    return out if src.ndim == 3 else out[..., 0]


def _noise(shape, scales, rng):
    """Smooth value noise: random grids at several scales, upsampled bicubically and summed (tiles seamlessly)."""
    import cv2

    h, w = shape
    out = np.zeros(shape, np.float32)
    for s, amp in scales:
        g = rng.random((max(2, h // s), max(2, w // s))).astype(np.float32)
        g = np.tile(g, (3, 3))
        up = cv2.resize(g, (w * 3, h * 3), interpolation=cv2.INTER_CUBIC)[h: 2 * h, w: 2 * w]
        out += amp * up
    return (out - out.min()) / max(out.max() - out.min(), 1e-6)


def _sidewalk_high(photo, out_dir):
    """The high sidewalk: SF poured slabs from the 2K Concrete042A scan (2 m a repeat in the source, colour, normal,
    roughness, ambient occlusion), its colour high-passed at 12 cm and at 45% of its contrast (smooth light concrete,
    no blotches), colour-matched like the rest, re-laid as 8 x 8 slabs of 1.5 m
    (12 m a repeat): each slab cut from a random place in the scan (no two alike), a tone a slab (x 1 +- 2%:
    shapeless, not busy); tooled joints 8 mm wide, 5 mm deep (darker, rougher, a V in the normal); a smooth trowelled
    margin 5 cm wide along each side of a joint (finer, smoother: the broom never reached it); in the slab's middle
    a broom finish (fine grooves across the walk, 1-2 mm apart, in the normal and the roughness)."""
    import cv2

    src = MAT / "src2k" / "Concrete042A"
    rd = lambda key, flag=cv2.IMREAD_COLOR: cv2.imread(str(next(src.glob(f"*_{key}.jpg"))), flag).astype(np.float32)
    col, nrm, rough, ao = rd("Color"), rd("NormalGL"), rd("Roughness", cv2.IMREAD_GRAYSCALE), rd("AmbientOcclusion", cv2.IMREAD_GRAYSCALE)
    n_src = col.shape[1]
    # smooth poured concrete: the scan's mottling (anything over ~12 cm) removed and the rest at under half its contrast
    col = _highpass(col, n_src / 4)
    m = col.reshape(-1, 3).mean(0)
    col = m + (col - m) * 0.45
    col = col * (np.asarray(photo, float)[::-1] / np.maximum(col.reshape(-1, 3).mean(0), 1e-3))[None, None]
    col = col * (0.85 + 0.15 * ao[..., None] / 255.0)  # the scan's pores darker
    nrm = _highpass(nrm, n_src)
    rough = _highpass(rough[..., None], n_src)[..., 0]
    px_m = SIDEWALK_HI_PX / SIDEWALK_HI_M
    scale = px_m / (n_src / 2.0)
    col, nrm, rough = (cv2.resize(x, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) for x in (col, nrm, rough))
    h, w = col.shape[:2]
    N = SIDEWALK_HI_PX
    slab = int(round(1.5 * px_m))
    rng = np.random.default_rng(23)
    out_c = np.empty((N, N, 3), np.float32)
    out_n = np.empty((N, N, 3), np.float32)
    out_r = np.empty((N, N), np.float32)
    for i in range(N // slab):
        for j in range(N // slab):
            oy, ox = rng.integers(0, h), rng.integers(0, w)
            yy = (np.arange(slab) + oy) % h
            xx = (np.arange(slab) + ox) % w
            tone = 1.0 + rng.uniform(-0.02, 0.02)
            out_c[i * slab:(i + 1) * slab, j * slab:(j + 1) * slab] = col[np.ix_(yy, xx)] * tone
            out_n[i * slab:(i + 1) * slab, j * slab:(j + 1) * slab] = nrm[np.ix_(yy, xx)]
            out_r[i * slab:(i + 1) * slab, j * slab:(j + 1) * slab] = rough[np.ix_(yy, xx)]
    # distance from each pixel to its slab's nearest joint (the slab grid), in metres
    g = np.arange(N) % slab
    d1 = np.minimum(g, slab - g) / px_m
    dy, dx = np.meshgrid(d1, d1, indexing="ij")
    d = np.minimum(dx, dy)
    joint_w, margin = 0.004, 0.05  # half the 8 mm joint; the trowelled margin
    in_joint = d < joint_w
    in_margin = (d >= joint_w) & (d < joint_w + margin)
    # the broom finish: fine grooves across the walk (along the texture's u), random spacing and depth
    lines = rng.normal(0, 1, N).astype(np.float32)
    lines = cv2.GaussianBlur(lines[None, :], (0, 0), 1.2)[0]
    broom = np.tile(lines[None, :], (N, 1))
    broom += cv2.GaussianBlur(rng.normal(0, 1, (N, N)).astype(np.float32), (0, 0), 3)[...] * 0.3
    broom = broom / max(np.abs(broom).max(), 1e-6)
    nb = out_n / 127.5 - 1.0
    gx = np.gradient(broom, axis=1) * 2.5
    body = ~(in_joint | in_margin)
    nb[..., 2] += np.where(body, gx, 0)  # BGR: x is channel 2
    # the joint's V: normals tilting into it on both sides
    sgn_x = np.sign((g[None, :] < slab / 2) * 1.0 - 0.5) * np.ones((N, 1))
    sgn_y = np.sign((g[:, None] < slab / 2) * 1.0 - 0.5) * np.ones((1, N))
    tilt = 0.8
    near_x = (dx < joint_w) & (dx <= dy)
    near_y = (dy < joint_w) & (dy < dx)
    nb[..., 2] += np.where(dx <= dy, -sgn_x * tilt * np.exp(-(dx / (joint_w * 1.5)) ** 2), 0)
    nb[..., 1] += np.where(dy < dx, sgn_y * tilt * np.exp(-(dy / (joint_w * 1.5)) ** 2), 0)
    nb[in_margin] = nb[in_margin] * 0.35 + np.array([1, 0, 0], np.float32) * 0.65  # smooth: the trowel (BGR: z first)
    nb = nb / np.maximum(np.linalg.norm(nb, axis=2, keepdims=True), 1e-6)
    out_n = (nb + 1.0) * 127.5
    jp = np.exp(-(d / (joint_w * 1.5)) ** 2)  # soft-edged: a hard 2-pixel line aliases into dashes drawn small
    out_c *= (1.0 - 0.45 * jp)[..., None]
    out_c[in_margin] *= 1.04
    out_r = np.where(in_joint, np.minimum(out_r * 1.3, 255), np.where(in_margin, out_r * 0.75, out_r * (1.0 + 0.08 * broom)))
    for key, img in (("color", out_c), ("normal", out_n), ("roughness", out_r)):
        cv2.imwrite(str(out_dir / f"sidewalk_hi_{key}.jpg"), np.clip(img, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 90])
    (out_dir / "sidewalk_hi.json").write_text(json.dumps({"photo": photo, "source": str(src), "tile_m": SIDEWALK_HI_M, "how": _sidewalk_high.__doc__}, indent=1))


def _warning(out_dir, px=1024):
    """A curb ramp's detectable warning surface (ADA 705.1: truncated domes 23-36 mm across at the base, half to
    two thirds of that at the top, 5 mm tall, 41-61 mm apart in a square grid): 30 mm domes, 15 mm tops, 50 mm apart,
    a 0.3 m tile of 6 x 6, in the panel's photographed colour (WARNING_RGB). warning_color: clean (medium);
    warning_worn_color: the dome tops a little lighter where feet wear them, faint grime between (high);
    warning_normal: the domes' slopes (high)."""
    import cv2

    tile, pitch, base, top = 0.3, 0.05, 0.030, 0.015
    yy, xx = np.mgrid[0:px, 0:px].astype(np.float32) * (tile / px)
    cx = (xx % pitch) - pitch / 2
    cy = (yy % pitch) - pitch / 2
    r = np.hypot(cx, cy)
    h = np.clip((base / 2 - r) / ((base - top) / 2), 0, 1)  # 0 off the dome, rising to 1 on its top
    col = np.ones((px, px, 3), np.float32) * np.array(WARNING_RGB[::-1], np.float32)
    shade = 1.0 - 0.12 * ((h > 0) & (h < 1))  # the domes' sides a little darker
    cv2.imwrite(str(out_dir / "warning_color.png"), np.clip(col * shade[..., None], 0, 255).astype(np.uint8))
    rng = np.random.default_rng(5)
    grime = cv2.GaussianBlur(rng.random((px, px)).astype(np.float32), (0, 0), px / 40)
    grime = (grime - grime.min()) / max(np.ptp(grime), 1e-6)
    worn = col * shade[..., None] * (1.0 + 0.06 * (h >= 1))[..., None] * (1.0 - 0.06 * grime * (h == 0))[..., None]
    cv2.imwrite(str(out_dir / "warning_worn_color.png"), np.clip(worn, 0, 255).astype(np.uint8))
    height = h * 0.005
    gy, gx = np.gradient(height, tile / px)
    n = np.dstack([-gx, -gy, np.ones_like(gx)])
    n = n / np.linalg.norm(n, axis=2, keepdims=True)
    # stored as OpenGL normals (x right, y up), BGR for cv2
    cv2.imwrite(str(out_dir / "warning_normal.png"), ((np.dstack([n[..., 2], -n[..., 1] * -1, n[..., 0]]) + 1) * 127.5).clip(0, 255).astype(np.uint8))


def _curb_high(out_dir):
    """The high curb: the curb set (high-passed, colour-matched) over CURB_JOINT_M along the curb with a tooled joint
    at its start (6 mm, darker, a V in the normal); and the gutter pan's colour, the same concrete a shade darker and
    browner (a separate pour, wetter: it carries the runoff)."""
    import cv2

    col = cv2.imread(str(OWN / "curb_color.jpg")).astype(np.float32)
    nrm = cv2.imread(str(OWN / "curb_normal.jpg")).astype(np.float32)
    rough = cv2.imread(str(OWN / "curb_roughness.jpg"), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    px_m = col.shape[1] / 1.1
    n = int(round(CURB_JOINT_M * px_m))
    reps = int(np.ceil(n / col.shape[1])) + 1
    col, nrm, rough = (np.tile(x, (1, reps) + ((1,) if x.ndim == 3 else ()))[:, :n] for x in (col, nrm, rough))
    u = np.arange(n) / px_m
    d = np.minimum(u, CURB_JOINT_M - u)
    joint = d < 0.003
    col[:, joint] *= 0.55
    nb = nrm / 127.5 - 1
    side = np.where(u < CURB_JOINT_M / 2, 1.0, -1.0)
    nb[:, joint, 2] += 0  # BGR: x is channel 2
    nb[:, joint, 2] += 0.8 * side[joint]
    nb = nb / np.maximum(np.linalg.norm(nb, axis=2, keepdims=True), 1e-6)
    rough[:, joint] = np.minimum(rough[:, joint] * 1.3, 255)
    for key, img in (("color", col), ("normal", (nb + 1) * 127.5), ("roughness", rough)):
        cv2.imwrite(str(out_dir / f"curb_hi_{key}.jpg"), np.clip(img, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 90])
    g = cv2.imread(str(OWN / "curb_color.jpg")).astype(np.float32) * np.array([0.82, 0.86, 0.9])[None, None]
    cv2.imwrite(str(out_dir / "gutter_color.jpg"), np.clip(g, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 90])


ASPHALT011 = {"asset": "Asphalt011", "real_m": 2.0, "license": "CC0", "source": "https://ambientcg.com/a/Asphalt011",
              "zip": "https://ambientcg.com/get?file=Asphalt011_2K-JPG.zip"}


def _fetch_asphalt011():
    """ambientCG Asphalt011 (CC0, 2 m real) as MAT/ambientcg/Asphalt011/{color,normal,roughness}.png (NormalGL), on demand."""
    import io
    import urllib.request
    import zipfile

    import cv2

    folder = MAT / "ambientcg" / "Asphalt011"
    if all((folder / f"{k}.png").exists() for k in ("color", "normal", "roughness")):
        return
    folder.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(ASPHALT011["zip"], headers={"User-Agent": "recording2sim"})
    z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(req, timeout=120).read()))
    for key, tag in (("color", "_Color.jpg"), ("normal", "_NormalGL.jpg"), ("roughness", "_Roughness.jpg")):
        name = next(n for n in z.namelist() if n.endswith(tag))
        img = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_COLOR)
        cv2.imwrite(str(folder / f"{key}.png"), img)


def make_textures(force=False, photo_rgb=None):
    """Into OWN: paint_worn (RGBA, white: tinted by the look); per set (asphalt, sidewalk, curb) its colour, normal
    and roughness, each high-passed at a quarter of its tile (no blotch left to repeat), the colour's mean moved to
    the photographed colour (photo_rgb {set: sRGB 0-255}: the layout's tints, measured on the photos; else the
    set's own), asphalt and sidewalk then re-tiled stochastically to SYNTH_M (asphalt blended on a 1 m lattice;
    sidewalk by whole 1.5 m slabs, its joints kept). Deterministic (seeded)."""
    import cv2

    OWN.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    if force or not (OWN / "paint_worn.png").exists():
        n = _noise((1024, 128), [(64, 0.5), (16, 0.3), (4, 0.2)], rng)
        grit = rng.random((1024, 128)).astype(np.float32)
        a = 0.35 + 0.65 * np.clip((n - 0.12) * 3.0, 0, 1) * np.where(grit < 0.07, 0.2, 1.0)
        rgb = np.full((1024, 128, 3), 255, np.float32) * (0.85 + 0.15 * n[..., None])
        cv2.imwrite(str(OWN / "paint_worn.png"), np.dstack([rgb[..., ::-1], a * 255]).astype(np.uint8))
    photo_rgb = photo_rgb or {}
    _fetch_asphalt011()
    # (name, source folder, its real size, re-tiling, the photographed colour it takes; None: its own, Asphalt011 is a chosen dark blue-black)
    for name, folder, tile, synth, photo_key in (("asphalt", "asphalt", 3.0, "blend", "asphalt"), ("asphalt011", "ambientcg/Asphalt011", ASPHALT011["real_m"], "blend", None),
                                                 ("sidewalk", "sidewalk", 3.0, "slabs", "sidewalk"), ("curb", "curb", 1.1, None, "curb")):
        if not force and (OWN / f"{name}_color.jpg").exists() and (OWN / f"{name}.json").exists() and \
                json.loads((OWN / f"{name}.json").read_text()).get("photo") == photo_rgb.get(photo_key):
            continue
        maps = {}
        for key in ("color", "normal", "roughness"):
            img = cv2.imread(str(MAT / folder / f"{key}.png"), cv2.IMREAD_COLOR)
            px = img.shape[1] / tile
            hp = _highpass(img, img.shape[1])
            if key == "color":
                target = np.asarray(photo_rgb.get(photo_key, img.reshape(-1, 3).mean(0)[::-1]), float)[::-1]  # BGR
                hp = hp * (target / np.maximum(hp.reshape(-1, 3).mean(0), 1e-3))[None, None]
            if key == "normal":
                nrm = hp / 127.5 - 1.0
                nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=2, keepdims=True), 1e-6)
                hp = (nrm + 1.0) * 127.5
            maps[key] = (np.clip(hp, 0, 255), px)
        r = np.random.default_rng(11)
        for key, (img, px) in maps.items():
            if synth:
                out_px = int(round(SYNTH_M[name] * SYNTH_PX_M))
                scale = SYNTH_PX_M / px  # resample the source to the output's pixels per metre
                src = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                rr = np.random.default_rng(11)  # the same cells for every map of the set
                if synth == "blend":
                    out = _synth(src, out_px, SYNTH_PX_M * 1.0, rr)
                else:
                    slab = int(round(1.5 * SYNTH_PX_M))
                    out = _synth(src, out_px, slab, rr, snap_px=slab)
                if key == "normal":
                    o = out / 127.5 - 1.0
                    o = o / np.maximum(np.linalg.norm(o, axis=2, keepdims=True), 1e-6)
                    out = (o + 1.0) * 127.5
                img = out
            cv2.imwrite(str(OWN / f"{name}_{key}.jpg"), np.clip(img, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 90])
        (OWN / f"{name}.json").write_text(json.dumps({"photo": photo_rgb.get(photo_key), "source": str(MAT / folder), "tile_m": SYNTH_M[name] if synth else tile,
                                                      **({k: ASPHALT011[k] for k in ("asset", "real_m", "license", "source")} if name == "asphalt011" else {}),
                                                      "how": make_textures.__doc__}, indent=1))
    if force or not (OWN / "warning_normal.png").exists():
        _warning(OWN)
    if force or not (OWN / "curb_hi_color.jpg").exists() or not (OWN / "gutter_color.jpg").exists():
        _curb_high(OWN)
    ph = photo_rgb.get("sidewalk", [125.0, 130.0, 134.0])
    if force or not (OWN / "sidewalk_hi.json").exists() or json.loads((OWN / "sidewalk_hi.json").read_text()).get("photo") != ph:
        _sidewalk_high(ph, OWN)
    return OWN
