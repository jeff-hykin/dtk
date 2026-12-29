"""How well a 3D box agrees with an object's photos: the box's 8 corners projected (through the real lens) into each
keyframe the object was detected in, and the overlap of that outline's bounding rectangle with the detection's bbox
there. Used to pick between two detections of one thing (the one the photos support), and to find a detection whose
lidar box is not where its photos put it (obj0281: a barred window high on a wall in every crop, its box at street
level).

    from photo_support import PhotoSupport
    ps = PhotoSupport(sim_build)
    ps.support(frames, center_xyz, size_lwh, yaw)  # mean IoU over the frames (0 = never overlaps)
"""

import json
from pathlib import Path

import cv2
import numpy as np


class PhotoSupport:
    def __init__(self, sim_build: Path):
        cam = json.loads((Path(sim_build) / "camera.json").read_text())
        self.K = np.array(cam["K"], float).reshape(3, 3)
        self.D = np.array(cam.get("D", [0] * 5), float)
        self.size = (int(cam["width"]), int(cam["height"]))
        kfs = json.loads((Path(sim_build) / "keyframes.json").read_text())["keyframes"]
        self.T = [np.array(k["T_map_cam"], float) for k in kfs]

    @staticmethod
    def corners(center, size, yaw):
        l, w, h = (float(v) / 2 for v in size)
        c, s = np.cos(yaw), np.sin(yaw)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        local = np.array([[x, y, z] for x in (-l, l) for y in (-w, w) for z in (-h, h)])
        return local @ R.T + np.asarray(center, float)

    def rect(self, index: int, pts: np.ndarray):
        """The image rectangle (x0, y0, x1, y1) the points project to in keyframe `index`, clipped to the image, or None
        when any point is behind the camera or the rectangle is off the image."""
        Tc = np.linalg.inv(self.T[index])
        pc = pts @ Tc[:3, :3].T + Tc[:3, 3]
        if (pc[:, 2] < 0.2).any():
            return None
        px, _ = cv2.projectPoints(pc, np.zeros(3), np.zeros(3), self.K, self.D)
        px = px.reshape(-1, 2)
        x0, y0 = np.clip(px.min(0), 0, self.size)
        x1, y1 = np.clip(px.max(0), 0, self.size)
        return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None

    @staticmethod
    def iou(a, b):
        ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        inter = ix * iy
        union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / union if union > 0 else 0.0

    def overlaps(self, frames: list, center, size, yaw) -> list:
        """Per detection frame ({"index", "bbox"}), the IoU of the projected box with the detection's bbox (0 where the
        box projects off the image or behind the camera)."""
        pts = self.corners(center, size, yaw)
        out = []
        for f in frames:
            r = self.rect(int(f["index"]), pts)
            out.append(self.iou(r, f["bbox"]) if r is not None else 0.0)
        return out

    def support(self, frames: list, center, size, yaw) -> float:
        o = self.overlaps(frames, center, size, yaw)
        return float(np.mean(o)) if o else 0.0


def frames_of(obj: dict) -> list:
    f = obj.get("frames", [])
    if isinstance(f, str):
        import ast

        f = ast.literal_eval(f)
    return [x for x in f if "bbox" in x and "index" in x]
