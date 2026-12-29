"""Second opinion on each instance's label from an image-text model (SigLIP 2) over its best crops, written back
into objects.json:
  - every instance gets clip_top (the best name over the whole vocabulary plus background names) and clip_scores
  - the label is re-picked within its family (car/suv/van/pickup, trash can/mailbox/..., door/garage door/gate) by
    0.6 x SigLIP's softmax over the family + 0.4 x the detector's vote share; a "column" may also become a tree
    (trunk) or a street light / utility pole (the detector calls all of those "column" at night)
  - R9: an instance whose crops SigLIP calls background (wall, sidewalk, road, ...) and that ranks its label
    below 5th is moved to objects_dropped.json (not thin upright things, detect_common.THIN: their crops are mostly
    background by nature)
Objects that already carry clip_top (checked on an earlier run) are left as they are."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from detect_common import DROP, FAMILY, THIN, VOCAB  # noqa: E402

EXTRA = {"tree trunk": "tree", "lamp post": "street light", "concrete pillar": "column"}
BACKGROUND = ["building wall", "brick wall", "sidewalk", "road", "shadow", "dark night sky", "glass window reflection"]
CONFUSABLE = {"column": ["column", "tree", "street light", "utility pole"]}


def pooled(out):
    """Embedding tensor from get_*_features (a tensor in transformers 4, an output object in 5)."""
    return out if torch.is_tensor(out) else out.pooler_output


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("detect", type=Path, help="detect folder (objects.json, crops/)")
    ap.add_argument("--model", default="google/siglip2-so400m-patch14-384", help="Hugging Face id (cached in ~/.cache)")
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()

    from transformers import AutoModel, AutoProcessor
    proc = AutoProcessor.from_pretrained(a.model)
    model = AutoModel.from_pretrained(a.model).to(a.device).eval()
    names = [v for v in VOCAB if v not in DROP] + list(EXTRA) + BACKGROUND
    with torch.no_grad():
        t = proc(text=[f"a photo of a {n}" for n in names], padding="max_length", max_length=64, return_tensors="pt").to(a.device)
        text = pooled(model.get_text_features(**t))
        text = text / text.norm(dim=-1, keepdim=True)
    scale, bias = model.logit_scale.exp(), model.logit_bias

    path = a.detect / "objects.json"
    doc = json.loads(path.read_text())
    kept, dropped = [], []
    for o in doc["objects"]:
        if "clip_top" in o:
            kept.append(o)  # checked on an earlier run (fuse_instances.py --keep-ids adds objects to a checked list)
            continue
        ims = [Image.open(a.detect / c["file"]).convert("RGB") for c in o["crops"]]
        with torch.no_grad():
            px = proc(images=ims, return_tensors="pt").to(a.device)
            img = pooled(model.get_image_features(**px))
            img = img / img.norm(dim=-1, keepdim=True)
            logits = (img @ text.T * scale + bias).mean(0).cpu().numpy()
        order = np.argsort(-logits)
        top = names[order[0]]
        o["clip_top"] = EXTRA.get(top, top)
        rank = {names[k]: r for r, k in enumerate(order)}
        o["clip_rank_of_label"] = int(rank.get(o["label"], len(names)))
        # re-pick within the family: SigLIP softmax over the members, blended with the detector's votes
        members = CONFUSABLE.get(o["label"]) or sorted({k for k, f in FAMILY.items() if f == o["family"]} | {o["label"]})
        idx = {m: names.index(m) for m in members if m in names}
        if "tree" in idx:
            idx["tree"] = max(idx["tree"], names.index("tree trunk"), key=lambda k: logits[k])
        if "street light" in idx:
            idx["street light"] = max(idx["street light"], names.index("lamp post"), key=lambda k: logits[k])
        sub = np.array([logits[k] for k in idx.values()])
        soft = np.exp(sub - sub.max())
        soft /= soft.sum()
        blend = {m: 0.6 * s + 0.4 * o["label_votes"].get(m, 0.0) for m, s in zip(idx, soft)}
        o["clip_scores"] = {m: round(float(s), 3) for m, s in zip(idx, soft)}
        best = max(blend, key=blend.get)
        if best != o["label"]:
            o["label_detector"] = o["label"]
            o["label"] = best
            if o["label"] in CONFUSABLE.get(o["label_detector"], []) and o["label"] != o["label_detector"]:
                o["family"] = FAMILY.get(o["label"], o["label"])
        if top in BACKGROUND and o["clip_rank_of_label"] > 5 and o["label"] not in THIN and o.get("label_detector") not in THIN:
            o["reason"] = f"R9 crops look like {top} (label ranked {o['clip_rank_of_label'] + 1})"
            dropped.append(o)
        else:
            kept.append(o)
    doc["objects"] = kept
    path.write_text(json.dumps(doc, indent=1))
    dpath = a.detect / "objects_dropped.json"
    old = json.loads(dpath.read_text()) if dpath.exists() else []
    old += [{"label": o["label"], "reason": o["reason"], "n_frames": o["n_frames"], "confidence": o["confidence"],
             "center": o["box"]["center"], "size": o["box"]["size"], "frames": [f["index"] for f in o["frames"]][:20]} for o in dropped]
    dpath.write_text(json.dumps(old, indent=0))
    spath = a.detect / "stats.json"
    stats = json.loads(spath.read_text())
    stats["kept_per_label"] = dict(Counter(o["label"] for o in kept).most_common())
    stats["dropped_by_rule"]["R9"] = len(dropped)
    stats["relabelled_by_clip"] = dict(Counter(f"{o['label_detector']} -> {o['label']}" for o in kept if "label_detector" in o).most_common())
    spath.write_text(json.dumps(stats, indent=1))
    print(f"relabelled {sum('label_detector' in o for o in kept)}, dropped {len(dropped)} (R9); kept {len(kept)}")
    print(json.dumps(stats["relabelled_by_clip"]))


if __name__ == "__main__":
    main()
