"""Shared pieces of the object-hypothesis scripts: the street vocabulary, class families and size priors, camera
projection (OpenCV rational distortion), and loading of a sim_build folder (keyframes, map, ground)."""

import json
from pathlib import Path

import numpy as np

# prompts given to the detector (one name per class; the detector sees exactly these strings)
VOCAB = [
    "car", "suv", "van", "pickup truck", "box truck", "bus", "motorcycle", "bicycle", "scooter",
    "dumpster", "trash can", "recycling bin", "bench", "bollard", "fire hydrant", "mailbox", "newspaper box",
    "parking meter", "street light", "utility pole", "traffic light", "stop sign", "street sign", "traffic cone",
    "tree", "planter", "bush", "fence", "gate", "garage door", "door", "window", "storefront", "awning", "stairs",
    "ramp", "railing", "crosswalk", "manhole", "electrical box", "barrier", "column", "bike rack", "person",
]

# classes that fuse with each other (a car one frame and an suv the next is the same object)
FAMILY = {
    "car": "vehicle", "suv": "vehicle", "van": "vehicle", "pickup truck": "vehicle",
    "box truck": "big_vehicle", "bus": "big_vehicle",
    "motorcycle": "two_wheeler", "bicycle": "two_wheeler", "scooter": "two_wheeler",
    # the detector mixes these up at night (a mailbox is often "trash can", a wheelie bin "dumpster"), so they compete
    # in one vote: as two families, one bin's detections split in two and each half fell short of R1
    "dumpster": "street_box", "trash can": "street_box", "recycling bin": "street_box", "mailbox": "street_box", "newspaper box": "street_box",
    "street light": "pole", "utility pole": "pole",
    "street sign": "sign", "stop sign": "sign",
    "tree": "tree", "planter": "planter", "bush": "planter",
    "door": "door", "garage door": "door", "gate": "door",
    "storefront": "storefront", "window": "window",
    "electrical box": "box",
}

# never kept as objects: people move, and these are flat ground marks (the ground stage owns them)
DROP = {"person"}
GROUND_CLASSES = {"crosswalk", "manhole"}
# thin upright things: a crop of one is mostly what stands behind it (sidewalk, road, wall), so "the crop looks like
# background" (verify_labels.py's R9) says nothing about them: R9 dropped real poles, trees and street lights
THIN = {"street light", "utility pole", "traffic light", "street sign", "stop sign", "parking meter", "column", "tree", "bollard"}
# things that live on a facade (their points sitting on a wall plane is expected, not a reason to drop them)
ON_FACADE = {"door", "garage door", "gate", "window", "storefront", "awning", "stairs", "ramp", "railing", "fence", "column"}

# size priors in meters: height range (min, max) and longest horizontal side (min, max) of the points' oriented box;
# the min side is loose because often only one face is seen (a car seen end-on is ~1.7 m), and tall things get a low min height because the
# camera (pitched down) often sees only their lower part
SIZE = {
    "car": ((1.0, 2.1), (1.4, 5.8)), "suv": ((1.3, 2.2), (1.4, 5.8)), "van": ((1.6, 3.0), (1.4, 7.5)),
    "pickup truck": ((1.3, 2.3), (1.4, 6.8)), "box truck": ((2.2, 4.3), (3.5, 12.0)), "bus": ((2.4, 4.5), (5.0, 15.0)),
    "motorcycle": ((0.6, 1.7), (0.8, 2.8)), "bicycle": ((0.5, 1.6), (0.6, 2.2)), "scooter": ((0.4, 1.6), (0.4, 2.2)),
    "dumpster": ((0.8, 2.2), (0.9, 4.5)), "trash can": ((0.4, 1.5), (0.25, 1.4)), "recycling bin": ((0.4, 1.5), (0.25, 1.4)),
    "bench": ((0.3, 1.3), (0.8, 3.2)), "bollard": ((0.3, 1.5), (0.05, 0.6)), "fire hydrant": ((0.3, 1.2), (0.1, 0.8)),
    "mailbox": ((0.6, 1.8), (0.25, 1.2)), "newspaper box": ((0.6, 1.6), (0.25, 1.2)), "parking meter": ((0.8, 2.0), (0.05, 0.7)),
    "street light": ((1.0, 15.0), (0.05, 3.0)), "utility pole": ((1.0, 18.0), (0.05, 2.5)), "traffic light": ((0.5, 8.0), (0.1, 3.0)),
    "stop sign": ((0.3, 3.5), (0.05, 1.2)), "street sign": ((0.3, 4.5), (0.05, 2.0)), "traffic cone": ((0.2, 1.3), (0.15, 0.8)),
    "tree": ((1.0, 25.0), (0.15, 12.0)), "planter": ((0.2, 2.5), (0.3, 6.0)), "bush": ((0.2, 3.0), (0.3, 8.0)),
    "fence": ((0.4, 3.5), (0.8, 40.0)), "gate": ((0.8, 4.0), (0.6, 8.0)), "garage door": ((1.0, 5.0), (1.8, 8.0)),
    "door": ((1.0, 3.5), (0.6, 3.0)), "window": ((0.4, 4.0), (0.3, 6.0)), "storefront": ((1.0, 6.0), (1.5, 25.0)),
    "awning": ((0.2, 3.0), (0.8, 25.0)), "stairs": ((0.15, 4.0), (0.6, 10.0)), "ramp": ((0.05, 1.5), (0.8, 10.0)),
    "railing": ((0.5, 1.6), (0.5, 25.0)), "electrical box": ((0.4, 2.2), (0.3, 2.0)), "barrier": ((0.3, 1.6), (0.4, 12.0)),
    "column": ((0.8, 12.0), (0.15, 2.0)), "bike rack": ((0.4, 1.4), (0.3, 6.0)),
}


def load_camera(build: Path):
    """K (3x3), D (8 rational coefficients), width, height from camera.json."""
    cam = json.loads((build / "camera.json").read_text())
    return np.array(cam["K"], float), np.array(cam["D"], float), int(cam["width"]), int(cam["height"])


def project(p_cam, K, D, w=None, h=None):
    """Pixel (u, v) of camera-frame points (N,3, z forward) through the OpenCV rational distortion model. Points
    well outside the field of view come back far off-image: the distortion polynomial would fold them back in."""
    x, y = p_cam[:, 0] / p_cam[:, 2], p_cam[:, 1] / p_cam[:, 2]
    w = w or 2 * K[0, 2]
    h = h or 2 * K[1, 2]
    outside = (np.abs(x) > 1.25 * w / 2 / K[0, 0]) | (np.abs(y) > 1.25 * h / 2 / K[1, 1])
    k1, k2, p1, p2, k3, k4, k5, k6 = D
    r2 = x * x + y * y
    radial = (1 + r2 * (k1 + r2 * (k2 + r2 * k3))) / (1 + r2 * (k4 + r2 * (k5 + r2 * k6)))
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    uv = np.stack([K[0, 0] * xd + K[0, 2], K[1, 1] * yd + K[1, 2]], 1)
    uv[outside] = -1e6
    return uv


def load_keyframes(build: Path):
    """List of {ts, file, T_map_cam (4x4)} from keyframes.json."""
    kf = json.loads((build / "keyframes.json").read_text())["keyframes"]
    for k in kf:
        k["T_map_cam"] = np.array(k["T_map_cam"], float)
    return kf


def load_ground(build: Path):
    """(is_ground per map point, height grid, origin_xy, cell size) from ground.npz."""
    g = np.load(build / "ground.npz")
    is_ground = np.unpackbits(g["is_ground"])[: int(g["n_points"])].astype(bool)
    return is_ground, g["height"], g["origin_xy"], 0.25


def ground_height(xy, height, origin, cell=0.25):
    """Ground height under each xy (NaN outside the grid)."""
    ij = np.floor((xy - origin) / cell).astype(int)
    ok = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < height.shape[0]) & (ij[:, 1] < height.shape[1])
    out = np.full(len(xy), np.nan, np.float32)
    out[ok] = height[ij[ok, 0], ij[ok, 1]]
    return out


def voxel_downsample(xyz, size):
    """Indices of one point per voxel of the given size (the first one met)."""
    key = np.floor(xyz / size).astype(np.int64)
    key -= key.min(0)
    flat = (key[:, 0] * (key[:, 1].max() + 1) + key[:, 1]) * (key[:, 2].max() + 1) + key[:, 2]
    _, first = np.unique(flat, return_index=True)
    return np.sort(first)
