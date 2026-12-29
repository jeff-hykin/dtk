"""Judge each viewframe: how close is the sim render (render_view.py) to the real image, and which placed copy or
asset is to blame for each difference. Appends one verdict per problem to verify/verdicts.jsonl, addressed to the
modelling subagent that owns the asset or to the orchestrator (placement, missing things, wrong asset).

    python compare.py verify/ map_points.npy --things labels/things.json \\
        --model ~/repos/dimos/data/models_yoloe/yoloe-11l-seg.pt [--iteration 3]

Per viewframe it measures:
    structure   SSIM of the grey images, and how many real edges have a sim edge within 3 px (edge F1)
    depth       lidar map points projected into the real camera vs the sim depth at the same pixels
    meaning     the same YOLOE prompts on both images; per placed copy, how much of it the real image calls the
                same thing (precision), and per label the mask overlap (IoU)
    color       mean color difference (CIE76 delta E) inside each copy, where the real image agrees on the label
and writes verify/<name>/compare.jpg (real | sim | blend | problems drawn on the real image), metrics.json, and a
line per viewframe in verify/history.jsonl, so the scores can be followed across iterations.

things.json (from the orchestrator): {"things": [{"asset": "car", "label": "car", "prompts": ["car", "suv"],
"owner": "modeller-vehicles"}, ...]}. Without it each asset's name is its prompt.
"""

import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from labels import put_label
from render_viewframes import project_in_view


def lidar_depth(points: np.ndarray, tree: cKDTree, view: dict, max_range: float) -> np.ndarray:
    """A sparse depth image: each lidar map point the camera saw, nearest per 4 px cell, 0 elsewhere."""
    camera = np.array(view["camera_in_map"])
    width, height = view["width"], view["height"]
    near = tree.query_ball_point(camera[:2, 3], max_range)
    if not near:
        return np.zeros((height, width), np.float32)
    to_camera = np.linalg.inv(camera)
    local = points[near] @ to_camera[:3, :3].T + to_camera[:3, 3]
    k = np.array(view["K"]).reshape(3, 3)
    # only points inside the lens's view: the rational model folds far-off-axis points back into the image
    seen, pixel = project_in_view(local, k, np.array(view["D"]), width, height)
    pixel, z = np.floor(pixel + 0.5).astype(int), local[seen, 2]
    cell = 4
    cells = (pixel[:, 1] // cell) * (width // cell + 1) + pixel[:, 0] // cell
    nearest = np.full(cells.max() + 1 if len(cells) else 1, np.inf)
    np.minimum.at(nearest, cells, z)
    seen = z < nearest[cells] + 0.3
    depth = np.zeros((height, width), np.float32)
    order = np.argsort(-z[seen])  # nearer points written last win
    depth[pixel[seen][order, 1], pixel[seen][order, 0]] = z[seen][order]
    return depth


def ssim(a: np.ndarray, b: np.ndarray, sigma: float = 1.5) -> float:
    a, b = a.astype(np.float64), b.astype(np.float64)
    mu_a, mu_b = gaussian_filter(a, sigma), gaussian_filter(b, sigma)
    var_a = gaussian_filter(a * a, sigma) - mu_a**2
    var_b = gaussian_filter(b * b, sigma) - mu_b**2
    cov = gaussian_filter(a * b, sigma) - mu_a * mu_b
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    return float(np.mean(((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2))))


def edge_f1(real_grey: np.ndarray, sim_grey: np.ndarray, tolerance: int = 3) -> float:
    real_edges = cv2.Canny(cv2.GaussianBlur(real_grey, (5, 5), 0), 50, 150) > 0
    sim_edges = cv2.Canny(sim_grey, 30, 90) > 0
    if not real_edges.any() or not sim_edges.any():
        return 0.0
    kernel = np.ones((2 * tolerance + 1, 2 * tolerance + 1), np.uint8)
    near_sim = cv2.dilate(sim_edges.astype(np.uint8), kernel) > 0
    near_real = cv2.dilate(real_edges.astype(np.uint8), kernel) > 0
    recall = (real_edges & near_sim).sum() / real_edges.sum()
    precision = (sim_edges & near_real).sum() / sim_edges.sum()
    return float(2 * precision * recall / max(precision + recall, 1e-9))


def class_masks(model, image_bgr: np.ndarray, prompts: list[str], confidence: float) -> dict[str, np.ndarray]:
    height, width = image_bgr.shape[:2]
    result = model.predict(image_bgr, conf=confidence, verbose=False)[0]
    masks = {}
    if result.masks is None:
        return masks
    data = result.masks.data.cpu().numpy() > 0.5
    for mask, cls in zip(data, result.boxes.cls.cpu().numpy().astype(int), strict=True):
        mask = cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0
        name = prompts[cls]
        masks[name] = masks.get(name, np.zeros((height, width), bool)) | mask
    return masks


def lab_mean(image_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float64)
    lab[..., 0] *= 100 / 255
    lab[..., 1:] -= 128
    return lab[mask].mean(axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("verify", type=Path, help="render_view.py's out folder")
    parser.add_argument("map_points", type=Path)
    parser.add_argument("--things", type=Path)
    parser.add_argument("--model", required=True, help="a prompted YOLOE seg model (not -pf)")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--iteration", default=time.strftime("%Y-%m-%d %H:%M"))
    parser.add_argument("--max-range", type=float, default=30.0)
    parser.add_argument("--depth-tolerance", type=float, default=0.3, help="m; a copy this far off is misplaced")
    parser.add_argument("--min-points", type=int, default=30, help="lidar points a copy needs for a depth verdict")
    parser.add_argument("--min-share", type=float, default=0.01, help="ignore copies smaller than this share of the image")
    parser.add_argument("--precision", type=float, default=0.5, help="below this the copy is the wrong thing/shape")
    parser.add_argument("--delta-e", type=float, default=20.0, help="above this the copy's color is wrong")
    parser.add_argument("--missing-share", type=float, default=0.015, help="real stuff with no sim geometry, share")
    args = parser.parse_args()

    from ultralytics import YOLOE

    things = json.loads(args.things.read_text())["things"] if args.things else []
    by_asset = {t["asset"]: t for t in things}
    points = np.load(args.map_points).astype(np.float64)[:, :3]
    tree = cKDTree(points[:, :2])
    folders = sorted(p.parent for p in args.verify.glob("*/view.json"))
    assets = sorted({i["asset"] for f in folders for i in json.loads((f / "instances.json").read_text()).values()} | set(by_asset))
    label_of = {a: by_asset.get(a, {}).get("label", a.replace("_", " ")) for a in assets if a}
    prompts, prompt_label = [], {}
    for asset, label in label_of.items():
        for prompt in by_asset.get(asset, {}).get("prompts", [label]):
            if prompt not in prompt_label:
                prompts.append(prompt)
                prompt_label[prompt] = label
    model = YOLOE(args.model)
    model.set_classes(prompts, model.get_text_pe(prompts))

    verdicts_path = args.verify / "verdicts.jsonl"
    with verdicts_path.open("a") as verdicts_file, (args.verify / "history.jsonl").open("a") as history:
        for folder in folders:
            view = json.loads((folder / "view.json").read_text())
            instances = {int(n): v for n, v in json.loads((folder / "instances.json").read_text()).items()}
            real = cv2.imread(str(folder / "real.jpg"))
            sim = cv2.imread(str(folder / "sim.png"))
            sim_depth = np.load(folder / "sim_depth.npy")
            ids = cv2.imread(str(folder / "sim_ids.png"), cv2.IMREAD_UNCHANGED)
            real_depth = lidar_depth(points, tree, view, args.max_range)
            real_grey, sim_grey = cv2.cvtColor(real, cv2.COLOR_BGR2GRAY), cv2.cvtColor(sim, cv2.COLOR_BGR2GRAY)

            real_masks = {}
            for prompt, mask in class_masks(model, real, prompts, args.confidence).items():
                label = prompt_label[prompt]
                real_masks[label] = real_masks.get(label, False) | mask
            sim_masks = {}
            for prompt, mask in class_masks(model, sim, prompts, args.confidence).items():
                label = prompt_label[prompt]
                sim_masks[label] = sim_masks.get(label, False) | mask

            both = (real_depth > 0) & (sim_depth > 0)
            depth_error = np.abs(sim_depth[both] - real_depth[both])
            metrics = {
                "viewframe": folder.name,
                "iteration": args.iteration,
                "ssim": round(ssim(real_grey, sim_grey), 4),
                "edge_f1": round(edge_f1(real_grey, sim_grey), 4),
                "depth_within_tolerance": round(float((depth_error < args.depth_tolerance).mean()) if both.any() else 0.0, 4),
                "label_iou": {},
                "copies": [],
            }
            for label in sorted(set(real_masks) | set(sim_masks)):
                r, s = real_masks.get(label, np.zeros(ids.shape, bool)), sim_masks.get(label, np.zeros(ids.shape, bool))
                metrics["label_iou"][label] = round(float((r & s).sum() / max((r | s).sum(), 1)), 4)

            problems = []
            total = ids.size
            for number, instance in instances.items():
                mask = ids == number
                share = mask.sum() / total
                if share < args.min_share:
                    continue
                asset = instance["asset"]
                label = label_of.get(asset, asset)
                owner = by_asset.get(asset, {}).get("owner", f"modeller:{asset}")
                copy = {"prim": instance["prim"], "asset": asset, "share": round(float(share), 4)}
                lidar_here = mask & (real_depth > 0) & (sim_depth > 0)
                if lidar_here.sum() >= args.min_points:
                    offset = float(np.median(sim_depth[lidar_here] - real_depth[lidar_here]))
                    copy["depth_offset_m"] = round(offset, 3)
                    if abs(offset) > args.depth_tolerance:
                        problems.append(
                            {
                                "to": "orchestrator",
                                "kind": "placement",
                                "prim": instance["prim"],
                                "asset": asset,
                                "says": f"{instance['prim']} is {abs(offset):.2f} m {'behind' if offset > 0 else 'in front of'} where the lidar saw the surface",
                            }
                        )
                agreeing = mask & real_masks.get(label, np.zeros(ids.shape, bool))
                copy["precision"] = round(float(agreeing.sum() / max(mask.sum(), 1)), 4)
                if label in prompt_label.values() and copy["precision"] < args.precision:
                    others = {lbl: int((mask & m).sum()) for lbl, m in real_masks.items() if lbl != label}
                    seen_as = max(others, key=others.get) if others and max(others.values()) > 0.2 * mask.sum() else None
                    problems.append(
                        {
                            "to": "orchestrator" if seen_as else owner,
                            "kind": "wrong asset" if seen_as else "shape",
                            "prim": instance["prim"],
                            "asset": asset,
                            "says": (
                                f"{instance['prim']} ({asset}) covers pixels the real image calls {seen_as}"
                                if seen_as
                                else f"only {copy['precision']:.0%} of {instance['prim']} ({asset}) looks like a {label} in the real image: its outline or size is off"
                            ),
                        }
                    )
                color_mask = agreeing if agreeing.sum() > 200 else mask
                delta = float(np.linalg.norm(lab_mean(real, color_mask) - lab_mean(sim, color_mask)))
                copy["delta_e"] = round(delta, 1)
                if delta > args.delta_e:
                    real_rgb = real[color_mask].mean(axis=0)[::-1].round().astype(int).tolist()
                    sim_rgb = sim[color_mask].mean(axis=0)[::-1].round().astype(int).tolist()
                    problems.append(
                        {
                            "to": owner,
                            "kind": "color",
                            "prim": instance["prim"],
                            "asset": asset,
                            "says": f"{asset} renders rgb {sim_rgb} where the camera saw rgb {real_rgb} (delta E {delta:.0f})",
                        }
                    )
                metrics["copies"].append(copy)

            # the lidar saw a surface where the sim has nothing: something is missing
            missing = cv2.dilate(((real_depth > 0) & (sim_depth == 0)).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            missing &= sim_depth == 0
            if missing.mean() > args.missing_share:
                inside = {lbl: int((missing & m).sum()) for lbl, m in real_masks.items()}
                seen_as = max(inside, key=inside.get) if inside and max(inside.values()) > 0 else "unlabelled"
                problems.append(
                    {
                        "to": "orchestrator",
                        "kind": "missing",
                        "says": f"{missing.mean():.0%} of the view is real surface with no sim geometry, mostly {seen_as}",
                    }
                )

            for problem in problems:
                problem.update({"viewframe": folder.name, "iteration": args.iteration, "image": str(folder / "compare.jpg")})
                verdicts_file.write(json.dumps(problem) + "\n")
            metrics["problems"] = len(problems)
            (folder / "metrics.json").write_text(json.dumps(metrics, indent=1))
            history.write(
                json.dumps({k: metrics[k] for k in ("viewframe", "iteration", "ssim", "edge_f1", "depth_within_tolerance", "problems")})
                + "\n"
            )

            marked = real.copy()
            missing_area = cv2.morphologyEx(missing.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8)) > 0
            for problem in problems:
                if "prim" not in problem:
                    marked[missing_area] = (0.5 * marked[missing_area] + [0, 0, 127]).astype(np.uint8)
                    continue
                number = next(n for n, i in instances.items() if i["prim"] == problem["prim"])
                contours, _ = cv2.findContours((ids == number).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(marked, contours, -1, (0, 0, 255), 2)
                if contours:
                    x, y, _, _ = cv2.boundingRect(max(contours, key=cv2.contourArea))
                    marked = put_label(marked, f"{problem['kind']}: {problem['asset']}", (x, max(y - 22, 4)), size=18, color=(255, 80, 80))
            blend = cv2.addWeighted(real, 0.5, sim, 0.5, 0)
            cv2.imwrite(str(folder / "compare.jpg"), np.concatenate([np.concatenate([real, sim], 1), np.concatenate([blend, marked], 1)], 0))
            print(
                f"{folder.name}: ssim {metrics['ssim']:.3f}, edge F1 {metrics['edge_f1']:.3f}, "
                f"depth ok {metrics['depth_within_tolerance']:.0%}, {len(problems)} problems"
            )
            for problem in problems:
                print(f"    -> {problem['to']}: {problem['says']}")
    print(f"verdicts appended to {verdicts_path}")


if __name__ == "__main__":
    main()
