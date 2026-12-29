"""Label keyframe images in the base-3 space-filling order (order.py), keeping a label frequency map as it goes.

    python label_keyframes.py out/keyframes out/labels --model ~/repos/dimos/data/models_yoloe/yoloe-11l-seg-pf.pt
    python label_keyframes.py out/keyframes out/labels_seg --model .../yoloe-11l-seg.pt --classes car "brick wall" ...

With a prompt-free model (*-pf.pt, ~4.6k built-in names) it finds what is there; with a prompted model and
--classes it segments a short list you chose. Run it again with the same out folder to carry on where it stopped.

Writes, in out/:
    labels.jsonl     one line per labelled image: keyframe, camera, its place in the order, every detection
                     (label, confidence, box in pixels, mask area as a fraction of the image, mask outline)
    frequency.json   per label: images it is in, detections, summed mask area (the share of all labelled pixels),
                     the order step it was first seen at, and its best examples (image, box, score)
    crops/<label>/   up to --crops reference crops per label, best first (score = confidence x area)
    HALF_DONE        written once half the keyframe images are labelled: the cue to start modelling
"""

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from order import labelling_order  # noqa: E402


def write_json(path: Path, value) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=1))
    os.replace(temporary, path)


def crop(image_path: Path, box: list[float], out: Path, pad: float = 0.15) -> None:
    from PIL import Image

    image = Image.open(image_path)
    x0, y0, x1, y1 = box
    dx, dy = (x1 - x0) * pad, (y1 - y0) * pad
    image.crop(
        (max(0, x0 - dx), max(0, y0 - dy), min(image.width, x1 + dx), min(image.height, y1 + dy))
    ).save(out, quality=90)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("keyframes", type=Path, help="keyframes.py's out folder")
    parser.add_argument("out", type=Path)
    parser.add_argument("--model", required=True, help="YOLOE weights (.pt)")
    parser.add_argument("--classes", nargs="+", help="prompts for a prompted (not -pf) model")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--cameras", nargs="+", help="camera names to label (default: all)")
    parser.add_argument("--limit", type=int, help="stop after this many images (for a quick look)")
    parser.add_argument("--crops", type=int, default=6, help="reference crops kept per label")
    parser.add_argument("--min-area", type=float, default=0.002, help="ignore masks smaller than this share")
    args = parser.parse_args()

    from ultralytics import YOLOE

    summary = json.loads((args.keyframes / "keyframes.json").read_text())
    keyframes = summary["keyframes"]
    cameras = args.cameras or list(summary["cameras"])
    args.out.mkdir(parents=True, exist_ok=True)
    # YOLOE downloads its text encoder (mobileclip_blt.ts) into the working directory: keep it out of the repo
    os.chdir(args.out)
    model = YOLOE(args.model)
    if args.classes:
        model.set_classes(args.classes, model.get_text_pe(args.classes))

    jobs = [
        (step, index, camera)
        for step, (index, _) in enumerate(labelling_order(len(keyframes)))
        for camera in cameras
        if camera in keyframes[index]["images"]
    ]
    log = args.out / "labels.jsonl"
    done = set()
    if log.exists():
        for line in log.read_text().splitlines():
            row = json.loads(line)
            done.add((row["k"], row["camera"]))
    frequency_path = args.out / "frequency.json"
    frequency = json.loads(frequency_path.read_text())["labels"] if frequency_path.exists() else {}
    total_area = sum(f["area"] for f in frequency.values())
    print(f"{len(jobs)} keyframe images, {len(done)} already labelled")

    labelled_now = 0
    with log.open("a") as out:
        for step, index, camera in jobs:
            if (index, camera) in done:
                continue
            if args.limit and labelled_now >= args.limit:
                break
            image_path = args.keyframes / keyframes[index]["images"][camera]["file"]
            result = model.predict(str(image_path), conf=args.confidence, verbose=False)[0]
            height, width = result.orig_shape
            detections = []
            if result.masks is not None:
                areas = result.masks.data.cpu().numpy().reshape(len(result.masks), -1).mean(axis=1)
                outlines = result.masks.xyn
                for n, (cls, conf, box) in enumerate(
                    zip(result.boxes.cls.tolist(), result.boxes.conf.tolist(), result.boxes.xyxy.tolist(), strict=True)
                ):
                    if areas[n] < args.min_area:
                        continue
                    outline = outlines[n]
                    keep = max(1, len(outline) // 40)
                    detections.append(
                        {
                            "label": result.names[int(cls)],
                            "confidence": round(conf, 3),
                            "box": [round(v, 1) for v in box],
                            "area": round(float(areas[n]), 5),
                            "outline": [[round(float(x), 4), round(float(y), 4)] for x, y in outline[::keep]],
                        }
                    )
            row = {"k": index, "camera": camera, "step": step, "file": str(image_path), "detections": detections}
            out.write(json.dumps(row) + "\n")
            out.flush()
            done.add((index, camera))
            labelled_now += 1

            for detection in detections:
                label = detection["label"]
                entry = frequency.setdefault(
                    label, {"images": 0, "detections": 0, "area": 0.0, "first_step": step, "examples": []}
                )
                entry["detections"] += 1
                entry["area"] += detection["area"]
                total_area += detection["area"]
                score = detection["confidence"] * detection["area"]
                entry["examples"].append({"file": str(image_path), "k": index, "box": detection["box"], "score": score})
                entry["examples"] = sorted(entry["examples"], key=lambda e: -e["score"])[:20]
            for label in {d["label"] for d in detections}:
                frequency[label]["images"] += 1

            ranked = dict(sorted(frequency.items(), key=lambda item: -item[1]["area"]))
            write_json(
                frequency_path,
                {
                    "labelled_images": len(done),
                    "total_images": len(jobs),
                    "labels": {
                        label: {**entry, "area_share": round(entry["area"] / max(total_area, 1e-9), 4)}
                        for label, entry in ranked.items()
                    },
                },
            )
            if len(done) * 2 >= len(jobs) and not (args.out / "HALF_DONE").exists():
                (args.out / "HALF_DONE").write_text(f"{len(done)} of {len(jobs)} images labelled\n")
                print(f"HALF DONE: {len(done)} of {len(jobs)} images labelled; start modelling now", flush=True)
            if len(done) % 25 == 0:
                top = ", ".join(f"{label} {e['area'] / max(total_area, 1e-9):.0%}" for label, e in list(ranked.items())[:6])
                print(f"{len(done)}/{len(jobs)} images: {top}", flush=True)

    for label, entry in frequency.items():
        folder = args.out / "crops" / label.replace("/", "_").replace(" ", "_")
        folder.mkdir(parents=True, exist_ok=True)
        for n, example in enumerate(entry["examples"][: args.crops]):
            crop(Path(example["file"]), example["box"], folder / f"{n}_k{example['k']}.jpg")
    print(f"wrote {frequency_path} and {args.out / 'crops'}")


if __name__ == "__main__":
    main()
