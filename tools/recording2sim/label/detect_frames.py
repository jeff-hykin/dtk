"""Run an open-vocabulary detector + segmenter on every keyframe of a sim_build folder and append one JSON line per
frame (blur score, and per detection: label, confidence, box, mask cropped to its box) to detections.jsonl.
Resumable: frames already in it (or in any sibling detections*.jsonl) are skipped.

Backends:
  gdino  Grounding DINO (boxes from text prompts) + SAM 2.1 (a mask per box). Stronger on night street frames.
  yoloe  YOLOE-11L-seg, text-prompted (one model, faster, misses more small street furniture).
"""

import argparse
import base64
import json
import os
import sys
import time
import zlib
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from detect_common import VOCAB, load_keyframes  # noqa: E402


def blur_score(img):
    """Variance of the Laplacian at 640 px wide (higher = sharper)."""
    g = cv2.cvtColor(cv2.resize(img, (640, int(640 * img.shape[0] / img.shape[1])), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def encode_mask(mask, box):
    """Mask cropped to its integer box, bit-packed, zlib'd, base64'd."""
    x0, y0, x1, y1 = box
    return base64.b64encode(zlib.compress(np.packbits(mask[y0:y1, x0:x1]).tobytes(), 6)).decode()


def decode_mask(s, box):
    """Inverse of encode_mask: bool array of the box's size."""
    x0, y0, x1, y1 = box
    n = (y1 - y0) * (x1 - x0)
    return np.unpackbits(np.frombuffer(zlib.decompress(base64.b64decode(s)), np.uint8))[:n].reshape(y1 - y0, x1 - x0).astype(bool)


class GroundingDinoSam:
    """Grounding DINO boxes for the vocabulary (in chunks: the text encoder takes 256 tokens), then SAM 2.1 masks."""

    def __init__(self, gdino_id, sam_weights, box_threshold, text_threshold, device):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        from ultralytics import SAM
        self.torch, self.device = torch, device
        self.proc = AutoProcessor.from_pretrained(gdino_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(gdino_id).to(device).eval()
        self.sam = SAM(sam_weights)
        self.box_threshold, self.text_threshold = box_threshold, text_threshold
        self.chunks = [VOCAB[i:i + 15] for i in range(0, len(VOCAB), 15)]

    def __call__(self, img):
        from PIL import Image
        pil = Image.fromarray(img[:, :, ::-1])
        h, w = img.shape[:2]
        dets = []
        for chunk in self.chunks:
            inputs = self.proc(images=pil, text=". ".join(chunk) + ".", return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                out = self.model(**inputs)
            res = self.proc.post_process_grounded_object_detection(
                out, inputs.input_ids, threshold=self.box_threshold, text_threshold=self.text_threshold, target_sizes=[(h, w)])[0]
            for box, score, text in zip(res["boxes"].cpu().numpy(), res["scores"].cpu().numpy(), res["text_labels"]):
                # the phrase can come back partial ("pickup") or joined ("car suv"): map it to the best vocabulary name
                label = text if text in chunk else max((c for c in chunk if c in text or text in c), key=len, default=None)
                if label is not None:
                    dets.append({"label": label, "conf": float(score), "box": box})
        # a box covering most of the frame is the scene, not an object
        dets = [d for d in dets if (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]) < 0.6 * h * w]
        if dets:
            r = self.sam(img, bboxes=np.array([d["box"] for d in dets]), device=self.device, verbose=False)[0]
            for d, m in zip(dets, r.masks.data.cpu().numpy()):
                d["mask"] = m > 0.5
        return dets


class Yoloe:
    """YOLOE-seg prompted with the vocabulary."""

    def __init__(self, weights, conf, device):
        from ultralytics import YOLOE
        self.model = YOLOE(weights)
        self.model.set_classes(VOCAB)
        self.conf, self.device = conf, device

    def __call__(self, img):
        r = self.model.predict(img, conf=self.conf, device=self.device, verbose=False, retina_masks=True)[0]
        if r.masks is None:
            return []
        return [{"label": VOCAB[int(c)], "conf": float(s), "box": b, "mask": m > 0.5} for b, s, c, m in zip(
            r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.masks.data.cpu().numpy())]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("build", type=Path, help="sim_build folder (keyframes.json, keyframes/)")
    ap.add_argument("out", type=Path, help="detections.jsonl to append to")
    ap.add_argument("--backend", choices=["gdino", "yoloe"], default="gdino")
    ap.add_argument("--gdino", default="IDEA-Research/grounding-dino-base", help="Hugging Face id (weights go to ~/.cache)")
    ap.add_argument("--sam", default="sam2.1_b.pt", help="ultralytics SAM weights name")
    ap.add_argument("--yoloe", default="yoloe-11l-seg.pt")
    ap.add_argument("--box-threshold", type=float, default=0.3)
    ap.add_argument("--text-threshold", type=float, default=0.25)
    ap.add_argument("--conf", type=float, default=0.15, help="yoloe confidence floor")
    ap.add_argument("--weights-dir", type=Path, default=Path("~/.cache/ultralytics_weights").expanduser(),
                    help="where ultralytics downloads land (it writes into the working directory)")
    ap.add_argument("--every", type=int, default=1, help="every n-th keyframe")
    ap.add_argument("--offset", type=int, default=0, help="first keyframe (with --every 2: 0 and 1 split the work over two processes)")
    ap.add_argument("--stop", type=int, default=None, help="last keyframe (exclusive)")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads for torch (fewer is faster on a busy machine)")
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)

    build, out = a.build.resolve(), a.out.resolve()
    keyframes = load_keyframes(build)
    # frames already in this file or a sibling detections*.jsonl (another process's share) are skipped
    done = {json.loads(line)["frame"] for f in out.parent.glob("detections*.jsonl") for line in f.open() if line.strip()}
    a.weights_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(a.weights_dir)
    if a.backend == "gdino":
        model = GroundingDinoSam(a.gdino, a.sam, a.box_threshold, a.text_threshold, a.device)
    else:
        model = Yoloe(a.yoloe, a.conf, a.device)
    stop = a.stop if a.stop is not None else len(keyframes)
    todo = [i for i in range(a.offset, stop, a.every) if i not in done]
    print(f"{len(todo)} keyframes to do ({len(done)} already done)", flush=True)
    t0 = time.time()
    with out.open("a") as f:
        for n, i in enumerate(todo):
            img = cv2.imread(str(build / keyframes[i]["file"]))
            h, w = img.shape[:2]
            dets = []
            for d in model(img):
                x0, y0 = np.floor(d["box"][:2]).astype(int).clip(0, [w - 1, h - 1])
                x1, y1 = np.ceil(d["box"][2:]).astype(int).clip([x0 + 1, y0 + 1], [w, h])
                box = [int(x0), int(y0), int(x1), int(y1)]
                mask = d.get("mask")
                if mask is None or mask[y0:y1, x0:x1].sum() < 20:
                    continue
                dets.append({"label": d["label"], "conf": round(d["conf"], 3), "box": box, "mask": encode_mask(mask, box)})
            f.write(json.dumps({"frame": i, "file": keyframes[i]["file"], "blur": round(blur_score(img), 1), "dets": dets}) + "\n")
            f.flush()
            if n % 25 == 0:
                rate = (time.time() - t0) / (n + 1)
                print(f"{n + 1}/{len(todo)} frame {i}: {len(dets)} dets, {rate:.2f} s/frame, ~{rate * (len(todo) - n - 1) / 60:.0f} min left", flush=True)


if __name__ == "__main__":
    main()
