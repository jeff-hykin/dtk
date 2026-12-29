"""Models for what coverage.py --base-only found the detected models miss (model/residual_base.json), by the shape of each cluster of
unexplained map points: a long thin upright one is a wall the facade finder missed (added as an extra facade, so it is
photo-painted like the others), a thin tall one standing on the ground is a pole, a flat one high up inside a building's footprint
is the ceiling of an open ground floor (outside one, an awning or canopy) when it is wide (>= 0.8 m) and flatter than
wide, a high long upright one is an upper wall (an overhanging floor's face, a sign band) from its bottom up, a narrow
trunk under a wide crown is a tree (parking or an arcade under a building). Anything else big is listed for review on cards.

Writes model/facades_extra.json (facade_model.py and facade_photo.py read it beside detect/facades.json),
model/objects_extra.json + model/decisions_extra.jsonl (build_objects.py reads them beside objects.json and
decisions.jsonl) and model/residual_review.json.

usage: python residual_models.py <sim_build> [--min-wall 2.0] [--review-points 1500]
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

parser = argparse.ArgumentParser()
parser.add_argument("sim_build", type=Path)
parser.add_argument("--min-wall", type=float, default=2.0, help="shortest wall to add (m)")
parser.add_argument("--max-wall-thickness", type=float, default=0.9, help="thickest a wall cluster may be (m)")
parser.add_argument("--review-points", type=int, default=1500, help="other clusters at least this big go to review")
args = parser.parse_args()

sb, model = args.sim_build, args.sim_build / "model"
# what the detected models miss (coverage.py --base-only), so this rebuilds its whole set of additions every round
residual = json.loads((model / "residual_base.json").read_text())
cams = np.load(sb / "traj.npz")["T_map_cam"][:, :3, 3]
cam_tree = cKDTree(cams[:, :2])

facade_index = json.loads((model / "facades" / "index.json").read_text())


def under_building(xy) -> bool:
    """Whether xy lies behind a facade's street face, within its span: inside a building's footprint."""
    for f in facade_index:
        front0, front1, normal = (np.array(f["box"][k]) for k in ("front0", "front1", "normal"))
        length = np.linalg.norm(front1 - front0)
        along = (front1 - front0) / length
        s_, d_ = (xy - front0) @ along, (xy - front0) @ normal
        if -0.5 < s_ < length + 0.5 and -25 < d_ < -0.2:
            return True
    return False


# the detected objects' boxes, a little bigger: a cluster on one is the part of that object its model missed (a van's
# far side), never a wall
boxes = []
for o in json.loads((sb / "detect" / "objects.json").read_text())["objects"]:
    b = o["box"]
    boxes.append((np.array(b["center"][:2]), b["yaw"], np.array(b["size"][:2]) / 2 + 0.6))


def on_an_object(xy) -> float:
    """The share of points xy that fall in some detected object's box (grown by 0.6 m)."""
    hit = np.zeros(len(xy), bool)
    for c, yaw, half in boxes:
        if np.linalg.norm(xy.mean(0) - c) > 15:
            continue
        R = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
        local = (xy - c) @ R.T
        hit |= (np.abs(local[:, 0]) < half[0]) & (np.abs(local[:, 1]) < half[1])
    return float(hit.mean())


# the placed trees' models (build_objects.py's model/objects: crowns sized to their canopy points), else the detected trees'
# boxes: a high flat cluster inside one is the crown's underside the base models missed, never an awning
crowns = []
placed = model / "objects" / "index.json"
if placed.exists():
    import trimesh

    for e in json.loads(placed.read_text()):
        glb = model / "objects" / f"{e['id']}.glb"
        if e["build"] == "tree" and glb.exists():
            crowns.append(trimesh.load(glb).bounds)
else:
    for o in json.loads((sb / "detect" / "objects.json").read_text())["objects"]:
        if o.get("label") == "tree":
            c, h = np.array(o["box"]["center"]), np.array(o["box"]["size"]) / 2
            crowns.append(np.array([c - h.max(), c + h.max()]))


def in_a_crown(xyz) -> float:
    """The share of points xyz inside some tree's crown box."""
    hit = np.zeros(len(xyz), bool)
    for lo, hi in crowns:
        hit |= np.all((xyz >= lo) & (xyz <= hi), axis=1)
    return float(hit.mean())


walls, objects, decisions, review = [], [], [], []
for c in residual["clusters"]:
    xyz = np.load(model / c["points_file"])["xyz"].astype(np.float64)
    xy = xyz[:, :2]
    mean = xy.mean(0)
    _, sv, vt = np.linalg.svd(xy - mean, full_matrices=False)
    along, across = vt[0], vt[1]
    s = (xy - mean) @ along
    t = (xy - mean) @ across
    s0, s1 = np.percentile(s, [1, 99])
    t0, t1 = np.percentile(t, [3, 97])
    length, thick = s1 - s0, t1 - t0
    ground = c["ground_z"]
    bottom, top = c["bottom_above_ground"], c["top_above_ground"]
    yaw = float(np.arctan2(along[1], along[0]))
    center_xy = mean + along * (s0 + s1) / 2 + across * (t0 + t1) / 2
    rgb = [int(v) for v in c["rgb"]] if c["rgb"] else [128, 128, 128]
    oid = f"obj9{int(c['id'][1:]):03d}"
    obj = {
        "id": oid, "label": "map residual", "n_points": c["points"], "n_frames": 1, "faces_observed": [],
        "points_file": f"../model/{c['points_file']}", "crops": [], "ground_z": ground,
        "box": {"center": [*center_xy.tolist(), ground + (bottom + top) / 2], "size": [float(length), float(thick), float(top - bottom)], "yaw": yaw},
    }
    rel_z = xyz[:, 2] - ground
    low, high = xy[rel_z < 1.5], xy[rel_z > 2.5]
    low_ext = float(np.ptp(np.percentile(low, [5, 95], axis=0), axis=0).max()) if len(low) > 20 else 99.0
    high_ext = float(np.ptp(np.percentile(high, [5, 95], axis=0), axis=0).max()) if len(high) > 50 else 0.0
    if top > 3.0 and bottom < 0.6 and low_ext < 1.2 and high_ext > 1.5:
        # a narrow trunk under a wide crown: a tree the detector missed (or saw only the trunk of)
        trunk = low.mean(0) if len(low) else center_xy
        obj["box"] = {"center": [*trunk.tolist(), ground + top / 2], "size": [min(low_ext, 0.6), min(low_ext, 0.6), float(top)], "yaw": 0.0}
        high_rgb = rgb
        objects.append(obj)
        decisions.append({"id": oid, "build": "tree", "leaf_rgb": high_rgb, "bark_rgb": [95, 80, 62], "note": f"tree found in the map's unexplained points ({c['id']}): trunk under a {high_ext:.1f} m crown"})
    elif (c["pole_shaped"] or (top < 1.3 and bottom < 0.3 and length < 0.45 and thick < 0.45)) and on_an_object(xy) >= 0.3:
        # a post or pole on a detected object's box is that object's unmodelled side, as for walls: vf20's obj9225, a
        # 1.8 m "pole" at the foot of the flight obj0140, was the flight's dark side and railing in one blurred frame
        continue
    elif top < 1.3 and bottom < 0.3 and length < 0.45 and thick < 0.45:
        # a short narrow post on the ground: a bollard (a row of them lines a plaza)
        objects.append(obj)
        decisions.append({"id": oid, "build": "bollard", "rgb": rgb, "radius": float(np.clip(length / 2, 0.06, 0.15)), "height": float(top), "note": f"bollard found in the map's unexplained points ({c['id']})"})
    elif 0.3 < top < 0.65 and bottom < 0.3 and 1.0 < length < 3.2 and 0.3 < thick < 1.0:
        # low, flat and bench-sized on the ground: a slab bench (the plaza's benches showed up this way)
        objects.append(obj)
        decisions.append({"id": oid, "build": "bench", "variant": "slab", "rgb": rgb, "height": float(top), "note": f"bench found in the map's unexplained points ({c['id']})"})
    elif c["pole_shaped"]:
        objects.append(obj)
        decisions.append({"id": oid, "build": "pole", "rgb": rgb, "radius": float(np.clip(thick / 2, 0.05, 0.2)), "height": float(top), "note": f"pole found in the map's unexplained points ({c['id']})"})
    elif thick < args.max_wall_thickness and length > args.min_wall and top - bottom > 1.0 and bottom < 0.8 and on_an_object(xy) < 0.3:
        _, k = cam_tree.query(center_xy)
        normal = across if (cams[k, :2] - center_xy) @ across > 0 else -across
        p0, p1 = mean + along * s0 + across * np.median(t), mean + along * s1 + across * np.median(t)
        walls.append({
            "id": 100 + len(walls), "p0": p0.tolist(), "p1": p1.tolist(), "length": float(length), "normal": normal.tolist(),
            "yaw": yaw, "bottom_z": ground, "top_z": ground + top, "height": float(top), "n_points": c["points"],
            "flatness_std_m": float(np.std(t)), "rgb_median": rgb, "cameras_behind_frac": 0.0, "ground_floor_open": False,
            "best_keyframes": [], "from_residual": c["id"],
        })
    elif bottom > 2.4 and length > 1.5 and thick >= 0.8 and in_a_crown(xyz) >= 0.3:
        # high and flat inside a tree's crown: its canopy's underside (Jeff: gray boxes hanging round a street tree)
        continue
    elif bottom > 2.4 and length > 1.5 and thick >= 0.8 and top - bottom <= thick and top - bottom < 3.5 and under_building(center_xy):
        objects.append(obj)
        decisions.append({"id": oid, "build": "ceiling", "rgb": rgb, "note": f"underside of an open ground floor, from the map ({c['id']})"})
    elif bottom > 2.4 and length > 1.5 and thick >= 0.8 and top - bottom <= thick and top - bottom < 1.5:
        # high, flat and wide, not under a building: an awning or a canopy roof over a plaza or a door
        objects.append(obj)
        decisions.append({"id": oid, "build": "ceiling", "rgb": rgb, "note": f"awning or canopy roof, from the map ({c['id']})"})
    elif bottom > 2.4 and length > args.min_wall and thick < args.max_wall_thickness and top - bottom > 1.0 and top - bottom > thick:
        # high, upright and long: the face of an upper floor overhanging the sidewalk or a sign band, a wall from its
        # bottom up (built as a ceiling slab it was a 2 m block hanging over vf16's sidewalk)
        _, k = cam_tree.query(center_xy)
        normal = across if (cams[k, :2] - center_xy) @ across > 0 else -across
        p0, p1 = mean + along * s0 + across * np.median(t), mean + along * s1 + across * np.median(t)
        walls.append({
            "id": 100 + len(walls), "p0": p0.tolist(), "p1": p1.tolist(), "length": float(length), "normal": normal.tolist(),
            "yaw": yaw, "bottom_z": ground + bottom, "top_z": ground + top, "height": float(top - bottom), "n_points": c["points"],
            "flatness_std_m": float(np.std(t)), "rgb_median": rgb, "cameras_behind_frac": 0.0, "ground_floor_open": False,
            "best_keyframes": [], "from_residual": c["id"],
        })
    # anything else high and thin (overhead wires, a sign arm, a cornice line seen edge-on: under 0.8 m wide) is not a
    # ceiling: 31 of 66 "ceilings" were such lines or bands, slabs hanging over the sidewalk; big ones go to review
    elif c["points"] >= args.review_points:
        review.append({**c, "length": float(length), "thickness": float(thick)})

# decisions made by hand in these files (a door, a skip, a column; not from a cluster here) are kept, and win over this run's
own = lambda d: "from the map" in d.get("note", "") or "the map's unexplained points" in d.get("note", "")
read_lines = lambda f: [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.exists() else []
hand = {d["id"]: d for d in read_lines(model / "decisions_extra.jsonl") if not own(d)}
old_objects = {o["id"]: o for o in json.loads((model / "objects_extra.json").read_text())["objects"]} if (model / "objects_extra.json").exists() else {}
decisions = [d for d in decisions if d["id"] not in hand] + list(hand.values())
objects += [old_objects[i] for i in hand if i in old_objects and i not in {o["id"] for o in objects}]
(model / "facades_extra.json").write_text(json.dumps({"frame": "odom (m, +z up)", "how": "walls coverage.py found unexplained (residual_models.py)", "facades": walls}, indent=1))
(model / "objects_extra.json").write_text(json.dumps({"objects": objects}, indent=1))
(model / "decisions_extra.jsonl").write_text("".join(json.dumps(d) + "\n" for d in decisions))
(model / "residual_review.json").write_text(json.dumps(review, indent=1))
print(f"{len(walls)} walls, {sum(d['build'] == 'pole' for d in decisions)} poles, {sum(d['build'] == 'ceiling' for d in decisions)} ceilings added; {len(review)} big clusters left to review")
