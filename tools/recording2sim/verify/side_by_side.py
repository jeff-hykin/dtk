"""side_by_side.py OUT.jpg VERIFY_ROUND_DIR [VERIFY_ROUND_DIR ...] --vf NAME [--crop x0,y0,x1,y1]

One viewframe as real | sim (one panel per round folder, labeled by the folder's name), for showing an upgrade:
e.g. real | before | after. --crop keeps one region of every panel (pixels of the 1280x800 frame), scaled up.
"""

import argparse
from pathlib import Path

from PIL import Image

from labels import put_label

parser = argparse.ArgumentParser()
parser.add_argument("out", type=Path)
parser.add_argument("rounds", type=Path, nargs="+")
parser.add_argument("--vf", required=True)
parser.add_argument("--crop", help="x0,y0,x1,y1")
parser.add_argument("--width", type=int, default=720, help="each panel's width")
args = parser.parse_args()

panels = [("real", args.rounds[0] / args.vf / "real.jpg")] + [(r.name, r / args.vf / "sim.png") for r in args.rounds]
images = []
for label, path in panels:
    image = Image.open(path).convert("RGB")
    if args.crop:
        image = image.crop(tuple(int(v) for v in args.crop.split(",")))
    image = image.resize((args.width, round(image.height * args.width / image.width)))
    image = put_label(image, label, (8, 6), color=(255, 255, 0))
    images.append(image)
sheet = Image.new("RGB", (args.width * len(images), images[0].height))
for i, image in enumerate(images):
    sheet.paste(image, (i * args.width, 0))
args.out.parent.mkdir(parents=True, exist_ok=True)
sheet.save(args.out, quality=88)
print(args.out)
