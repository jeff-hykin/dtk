"""Review pages for objects.json: a top-down overview PNG of every instance (colored by label) and facade over the
colored map, a small top-down per instance (its points over the local map, its box, the cameras that saw it), and
gallery.html (one card per instance: best crops, top-down, label, confidence, frames, size, faces seen)."""

import argparse
import html
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from fuse_instances import box_polygon  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "verify"))
from labels import put_label  # noqa: E402

PALETTE = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48), (145, 30, 180), (70, 240, 240),
           (240, 50, 230), (210, 245, 60), (250, 190, 212), (0, 128, 128), (220, 190, 255), (170, 110, 40), (255, 250, 200),
           (128, 0, 0), (170, 255, 195), (128, 128, 0), (255, 215, 180), (0, 0, 128), (128, 128, 128), (255, 255, 255)]


def topdown_raster(build, res):
    """Top-down image of the colored voxels (color of the highest voxel per pixel), its origin and resolution."""
    cv = np.load(build / "colored_voxels.npz")
    xyz, rgb = cv["xyz"], cv["rgb"]
    lo = xyz[:, :2].min(0) - 5
    ij = np.floor((xyz[:, :2] - lo) / res).astype(np.int64)
    w, h = ij.max(0) + 6
    order = np.argsort(xyz[:, 2])
    img = np.zeros((h, w, 3), np.uint8)
    img[h - 1 - ij[order, 1], ij[order, 0]] = rgb[order][:, ::-1]
    return img, lo


def to_px(xy, lo, res, h):
    """World xy -> raster pixel (x right = +x, up = +y)."""
    p = (np.asarray(xy) - lo) / res
    return np.stack([p[..., 0], h - 1 - p[..., 1]], -1)


def clip_note(o):
    """What the image-text check said, if it ran."""
    if "clip_top" not in o:
        return ""
    was = f"detector said {o['label_detector']}; " if "label_detector" in o else ""
    return html.escape(f" | {was}SigLIP top: {o['clip_top']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("build", type=Path, help="sim_build folder")
    ap.add_argument("detect", type=Path, help="detect folder (objects.json, facades.json, stats.json)")
    ap.add_argument("--res", type=float, default=0.05, help="top-down resolution (m per pixel)")
    a = ap.parse_args()

    objs = json.loads((a.detect / "objects.json").read_text())["objects"]
    facades = json.loads((a.detect / "facades.json").read_text())["facades"]
    stats = json.loads((a.detect / "stats.json").read_text())
    labels = sorted({o["label"] for o in objs}, key=lambda s: -sum(o["label"] == s for o in objs))
    color = {lab: PALETTE[i % len(PALETTE)] for i, lab in enumerate(labels)}
    base, lo = topdown_raster(a.build, a.res)
    h = base.shape[0]
    dim = (base * 0.55).astype(np.uint8)
    for f in facades:
        p = to_px([f["p0"], f["p1"]], lo, a.res, h).astype(int)
        cv2.line(dim, tuple(p[0]), tuple(p[1]), (255, 255, 0), 3)

    # per-object top-downs
    (a.detect / "tops").mkdir(exist_ok=True)
    traj = np.load(a.build / "traj.npz")["T_map_cam"][:, :3, 3]
    kf = json.loads((a.build / "keyframes.json").read_text())["keyframes"]
    for o in objs:
        c, s, yaw = np.array(o["box"]["center"]), np.array(o["box"]["size"]), o["box"]["yaw"]
        half = max(6.0, s[0] * 1.2)
        win_lo = c[:2] - half
        p0 = to_px(win_lo + [0, 2 * half], lo, a.res, h).astype(int)
        n = int(2 * half / a.res)
        img = np.zeros((n, n, 3), np.uint8)
        y0, x0 = p0[1], p0[0]
        src = dim[max(0, y0):y0 + n, max(0, x0):x0 + n]
        img[max(0, -y0):max(0, -y0) + src.shape[0], max(0, -x0):max(0, -x0) + src.shape[1]] = src
        pts = np.load(a.detect / o["points_file"])["xyz"]
        q = (to_px(pts[:, :2], lo, a.res, h) - [x0, y0]).astype(int)
        ok = (q >= 0).all(1) & (q < n).all(1)
        img[q[ok, 1], q[ok, 0]] = (60, 60, 255)
        poly = (to_px(box_polygon(c, s, yaw), lo, a.res, h) - [x0, y0]).astype(np.int32)
        cv2.polylines(img, [poly], True, (0, 255, 255), 2)
        for fr in o["frames"]:
            cp = (to_px(np.array(kf[fr["index"]]["T_map_cam"])[:2, 3], lo, a.res, h) - [x0, y0]).astype(int)
            cv2.circle(img, tuple(cp), 3, (0, 255, 0), -1)
        cv2.imwrite(str(a.detect / "tops" / f"{o['id']}.jpg"), cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 85])

    # overview: every instance box over the dimmed map, a legend, camera path
    ov = dim.copy()
    tp = to_px(traj[::20, :2], lo, a.res, h).astype(np.int32)
    cv2.polylines(ov, [tp], False, (80, 80, 80), 2)
    for o in objs:
        c, s, yaw = np.array(o["box"]["center"]), np.array(o["box"]["size"]), o["box"]["yaw"]
        poly = to_px(box_polygon(c, np.maximum(s, 0.3), yaw), lo, a.res, h).astype(np.int32)
        col = color[o["label"]][::-1]
        cv2.fillPoly(ov, [poly], col)
        cv2.polylines(ov, [poly], True, (255, 255, 255), 1)
    pad = 60
    for i, lab in enumerate(labels):
        y = pad + i * 44
        cv2.rectangle(ov, (pad, y), (pad + 32, y + 32), color[lab][::-1], -1)
        ov = put_label(ov, f"{lab} ({sum(o['label'] == lab for o in objs)})", (pad + 44, y + 3), size=28)
    scale = min(1.0, 4000 / max(ov.shape[:2]))
    cv2.imwrite(str(a.detect / "overview.png"), cv2.resize(ov, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))

    # gallery.html
    rows = "".join(f"<tr><td>{html.escape(k)}</td><td>{stats['detections_per_label'].get(k, 0)}</td><td>{stats['candidates_per_label'].get(k, 0)}</td>"
                   f"<td>{stats['kept_per_label'].get(k, 0)}</td></tr>"
                   for k in sorted(stats["detections_per_label"], key=lambda k: -stats["kept_per_label"].get(k, 0)))
    cards = []
    for o in objs:
        crops = "".join(f'<img src="{c["file"]}" title="keyframe {c["frame"]}">' for c in o["crops"])
        s = o["box"]["size"]
        votes = ", ".join(f"{k} {v:.0%}" for k, v in list(o["label_votes"].items())[:3])
        cards.append(
            f'<div class="card" data-label="{html.escape(o["label"])}"><div class="head"><b>{o["id"]}</b> '
            f'<span class="lab" style="background:rgb{color[o["label"]]}">{html.escape(o["label"])}</span> '
            f'conf {o["confidence"]:.2f}</div><div class="imgs">{crops}<img src="tops/{o["id"]}.jpg" title="top-down: red = its points, '
            f'yellow = box, green = cameras that saw it, cyan = facades"></div><div class="meta">{o["n_frames"]} frames, '
            f'{o["n_points"]} pts, {s[0]:.1f} x {s[1]:.1f} x {s[2]:.1f} m, faces seen: {", ".join(o["faces_observed"]) or "none"}'
            f'<br>votes: {html.escape(votes)}{clip_note(o)}<br>center {o["box"]["center"][0]:.1f}, {o["box"]["center"][1]:.1f}</div></div>')
    options = "".join(f'<option value="{html.escape(lab)}">{html.escape(lab)} ({sum(o["label"] == lab for o in objs)})</option>' for lab in labels)
    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>Object hypotheses</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{{--bg:#111;--fg:#ddd;--card:#1c1c1c;--line:#333}}
body{{background:var(--bg);color:var(--fg);font:14px system-ui,sans-serif;margin:16px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(560px,1fr));gap:12px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:6px;padding:8px}}
.imgs{{display:flex;gap:4px;flex-wrap:wrap}} .imgs img{{height:130px;border-radius:3px}}
.lab{{color:#000;padding:1px 6px;border-radius:3px}} .meta{{color:#aaa;font-size:12px;margin-top:4px}}
table{{border-collapse:collapse;margin:8px 0}} td,th{{border:1px solid var(--line);padding:2px 8px}}
img.ov{{max-width:100%}}
</style></head><body>
<h2>Object hypotheses ({len(objs)} instances, {len(facades)} facades)</h2>
<p>Hints for modelling, not placements. Each card: up to 3 sharpest crops, then a top-down (red = its map points, yellow = fitted box,
green = cameras that saw it, cyan = facade lines).</p>
<details><summary>Counts per label (detections, fused candidates, kept after denoise)</summary>
<table><tr><th>label</th><th>detections</th><th>candidates</th><th>kept</th></tr>{rows}</table>
<p>Dropped by rule: {html.escape(json.dumps(stats["dropped_by_rule"]))}</p></details>
<details><summary>Overview</summary><img class="ov" src="overview.png"></details>
<p>Show <select id="f"><option value="">all</option>{options}</select></p>
<div class="grid">{"".join(cards)}</div>
<script>
document.getElementById('f').onchange = e => {{
    for (const c of document.querySelectorAll('.card')) {{
        c.style.display = !e.target.value || c.dataset.label === e.target.value ? '' : 'none'
    }}
}}
</script></body></html>"""
    (a.detect / "gallery.html").write_text(page)
    print(f"wrote overview.png, tops/, gallery.html ({len(objs)} cards)")


if __name__ == "__main__":
    main()
