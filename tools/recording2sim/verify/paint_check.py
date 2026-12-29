"""Each placed object's decided color against its own photo pixels, with the night camera's response undone: which
decisions are clearly wrong (a van decided white whose photos show brown), and the color that would match.

    python paint_check.py SIM_LIVE [--build car] [--ratio 1.6] [--json out.json] [--sheet out.jpg]

Per object of the build, its photo pixels are its own detections' segmentation masks (detect/detections_*.jsonl,
matched to the object's frames by frame and box) in its sharp frames (blur score >= 150), 2-15 m away, not touching
the image border, each mask eroded 3 px; its photo colour is their median. Not the sim's render of it: a render's
outline lands on the road or a wall wherever the car moved between passes or the frame is blurred.

The camera's response is fitted over all those objects, per channel in linear light: photo = a * decided ** b (a
log-log line, refitted after dropping objects more than 2.5 sigma off). That curve is how the night photos show a
paint (dimmed, contrast squeezed), and the median mixes body, glass and tyres alike for every object, so the curve
absorbs that. An object whose photo colour is over --ratio off the curve's prediction in luminance, or off in hue by
over 25 degrees with both saturated, is flagged; its photo colour pushed back through the curve is the paint to
decide instead. Look at the sheet (crop | decided | suggested) before applying.
"""

import argparse
import base64
import colorsys
import glob
import json
from pathlib import Path
import zlib

import cv2
import numpy as np


def decode_mask(s, box):
    """detect_frames.py's encoding: the mask cropped to its integer box, bit-packed, zlib'd, base64'd."""
    x0, y0, x1, y1 = box
    n = (y1 - y0) * (x1 - x0)
    return np.unpackbits(np.frombuffer(zlib.decompress(base64.b64decode(s)), np.uint8))[:n].reshape(y1 - y0, x1 - x0).astype(bool)


def lin(c):
    c = np.asarray(c, float) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def srgb(l):
    l = np.clip(np.asarray(l, float), 0, 1)
    return np.where(l <= 0.0031308, l * 12.92, 1.055 * l ** (1 / 2.4) - 0.055) * 255


def luma(c):
    return float(np.dot(c, [0.2126, 0.7152, 0.0722]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("sim_live", type=Path)
    p.add_argument("--build", default="car")
    p.add_argument("--ratio", type=float, default=1.6)
    p.add_argument("--json", type=Path)
    p.add_argument("--sheet", type=Path)
    a = p.parse_args()
    sb = a.sim_live
    ix = {m["id"]: m for m in json.loads((sb / "live" / "objects" / "index.json").read_text())}
    objs = {o["id"]: o for o in json.loads((sb / "detect" / "objects.json").read_text())["objects"]}
    want = {oid for oid, m in ix.items() if m["build"] == a.build and m["decision"].get("rgb") and oid in objs}
    # each wanted object's usable frames: file -> boxes
    need = {}
    for oid in want:
        for f in objs[oid].get("frames", []):
            if f.get("blur", 0) >= 150 and not f.get("touches_border") and 2 <= f.get("depth_m", 99) <= 15:
                need.setdefault(f["file"], []).append((oid, [int(round(v)) for v in f["bbox"]]))
    pix, crops = {}, {}
    for path in sorted(glob.glob(str(sb / "detect" / "detections_*.jsonl"))):
        for line in open(path):
            rec = json.loads(line)
            if rec["file"] not in need:
                continue
            img = None
            for oid, box in need[rec["file"]]:
                det = next((d for d in rec["dets"] if [int(round(v)) for v in d["box"]] == box and d.get("mask")), None)
                if det is None or (oid, rec["file"]) in crops.get("_done", set()):
                    continue
                crops.setdefault("_done", set()).add((oid, rec["file"]))
                if img is None:
                    img = cv2.imread(str(sb / rec["file"]))
                x0, y0, x1, y1 = box
                m = decode_mask(det["mask"], box)
                m = cv2.erode(m.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
                if m.sum() < 400:
                    continue
                pix.setdefault(oid, []).append(img[y0:y1, x0:x1][m][:, ::-1].astype(float))
                if oid not in crops or m.sum() > crops[oid][2]:
                    crops[oid] = (sb / rec["file"], (x0, y0, x1, y1), int(m.sum()), Path(rec["file"]).stem)
    crops.pop("_done", None)
    rows = []
    for oid, chunks in pix.items():
        dec = ix[oid]["decision"]
        r = np.vstack(chunks)
        rows.append({"id": oid, "asset": dec.get("asset"), "pixels": len(r), "frames": len(chunks), "decided": list(map(int, dec["rgb"])),
                     "photo": np.median(r, 0).round(1).tolist()})
    D = lin([r["decided"] for r in rows]) + 1e-4
    R = lin([r["photo"] for r in rows]) + 1e-4
    keep = np.ones(len(rows), bool)
    for _ in range(4):
        fit = [np.polyfit(np.log(D[keep, c]), np.log(R[keep, c]), 1) for c in range(3)]
        pred = np.exp(np.array([np.polyval(fit[c], np.log(D[:, c])) for c in range(3)]).T)
        err = np.log(R) - np.log(pred)
        s = err[keep].std(0)
        keep = (np.abs(err) < 2.5 * s).all(1)
    flagged = []
    for i, r in enumerate(rows):
        lp, lr = luma(pred[i]), luma(R[i])
        hue_p, sat_p, _ = colorsys.rgb_to_hsv(*np.clip(srgb(pred[i]) / 255, 0, 1))
        hue_r, sat_r, _ = colorsys.rgb_to_hsv(*np.clip(r["photo"], 0, 255) / 255)
        dhue = min(abs(hue_p - hue_r), 1 - abs(hue_p - hue_r)) * 360
        why = []
        if max(lr / lp, lp / lr) > a.ratio:
            why.append(f"photo {lr / lp:.2f}x the brightness its paint predicts")
        if dhue > 25 and sat_p > 0.15 and sat_r > 0.15:
            why.append(f"hue off {dhue:.0f} deg")
        # the paint whose prediction is the photo: the curve inverted per channel
        new = np.exp(np.array([(np.log(R[i, c]) - fit[c][1]) / fit[c][0] for c in range(3)]))
        r.update(predicted=srgb(pred[i]).round(1).tolist(), why=why,
                 suggested=[int(round(v)) for v in srgb(np.clip(new, 0, 1))])
        if why:
            flagged.append(r)
    print(f"{len(rows)} of {len(want)} {a.build}s with sharp near photo pixels; camera response per channel (real = a * paint^b): "
          + ", ".join(f"{ch} a={np.exp(f_[1]):.3f} b={f_[0]:.2f}" for ch, f_ in zip("rgb", fit)) + f"; {len(flagged)} flagged")
    for r in sorted(flagged, key=lambda r: -r["pixels"]):
        print(f"  {r['id']} {r['asset']}: decided {r['decided']} photo {[int(v) for v in r['photo']]} (predicted "
              f"{[int(v) for v in r['predicted']]}): {'; '.join(r['why'])} -> {r['suggested']}")
    if a.json:
        a.json.write_text(json.dumps({"fit": [list(f_) for f_ in fit], "objects": rows}, indent=1))
    if a.sheet and flagged:
        import subprocess
        import tempfile

        tmp = Path(tempfile.mkdtemp(prefix="paint_check_"))
        tiles, caps = [], []
        for r in sorted(flagged, key=lambda r: -r["pixels"]):
            path, (x0, y0, x1, y1), _, vf = crops[r["id"]]
            img = cv2.imread(str(path))
            crop = img[max(y0 - 20, 0):y1 + 20, max(x0 - 20, 0):x1 + 20]
            crop = cv2.resize(crop, (min(int(crop.shape[1] * 240 / crop.shape[0]), 480), 240))
            sw = lambda c: np.full((240, 120, 3), np.array(c[::-1], np.uint8), np.uint8)
            t = tmp / f"{r['id']}.png"
            cv2.imwrite(str(t), np.hstack([crop, sw(r["decided"]), sw(r["suggested"])]))
            tiles.append(str(t))
            caps.append(f"{r['id']}: photo | decided {r['decided']} | suggested {r['suggested']}")
        subprocess.run(["dtk", "markup_image", "grid", "--cols", "2", *tiles, *sum((["--caption", c] for c in caps), []),
                        "-o", str(a.sheet)], check=True, capture_output=True)
        for t in tiles:
            Path(t).unlink()
        tmp.rmdir()
        print(f"sheet: {a.sheet}")


if __name__ == "__main__":
    main()
