"""render_viewframes.py --backend blender: the sim panel drawn by Blender (Eevee) instead of the sim's camera, for a
look at the scene with Blender's USD importer and materials. One Blender process imports the scene once and renders a
centered pinhole canvas (square pixels, the real focal length, wide enough for every real pixel) from every pose;
each canvas is then remapped through the real lens like the native camera's. No depth or copy ids (sim.png only).
blender_render.py (run inside Blender) says how primvar colors are applied.
"""

import json
import os
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np

BLENDER = os.environ.get("BLENDER", "/Applications/Blender.app/Contents/MacOS/Blender")


def lod_overlay(scene: Path, cache: Path, folder: Path) -> Path:
    """A stage folder of symlinks to SCENE's folder, its library/ also holding every asset of CACHE (the
    recording2sim asset cache) the scene's library lacks (a lod variant's shared model built after the scene)."""
    source = scene.absolute().parent
    stage = folder / "_stage"
    (stage / "library").mkdir(parents=True, exist_ok=True)
    for entry in source.iterdir():
        if entry.name != "library":
            link = stage / entry.name
            if link.is_symlink():
                link.unlink()
            link.symlink_to(entry)
    for library in [cache, source / "library"]:  # the scene's own models win
        for asset in library.iterdir() if library.exists() else []:
            link = stage / "library" / asset.name
            if link.is_symlink():
                link.unlink()
            link.symlink_to(asset.resolve())
    return stage / scene.name


class BlenderScene:
    """Renders every pose in one Blender run up front; render(camera_in_map) then returns that pose's panel."""

    def __init__(self, scene: Path, k, d, width, height, offset, poses: list, look: str = "day",
                 engine: str = "BLENDER_EEVEE", samples: int = 16, lights: list | None = None, margin: int = 2):
        u, v = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
        normalized = cv2.undistortPointsIter(
            np.stack([u.ravel(), v.ravel()], axis=1)[:, None, :], k, d, None, None,
            (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, 1e-9)).reshape(-1, 2)
        focal = max(k[0, 0], k[1, 1])
        half = np.abs(normalized).max(axis=0) * focal + margin
        self.canvas_w, self.canvas_h = 2 * int(np.ceil(half[0])), 2 * int(np.ceil(half[1]))
        self.fovy = float(np.degrees(2 * np.arctan(self.canvas_h / 2 / focal)))
        # Blender's principal point is the canvas center: pixel index W/2 - 0.5
        self.map_x = (normalized[:, 0] * focal + self.canvas_w / 2 - 0.5).reshape(height, width).astype(np.float32)
        self.map_y = (normalized[:, 1] * focal + self.canvas_h / 2 - 0.5).reshape(height, width).astype(np.float32)
        self.copies = []
        self.folder = Path(tempfile.mkdtemp(prefix="blender_viewframes_"))
        offset = np.asarray(offset, dtype=np.float64)
        self.names = {}
        job_poses = []
        for n, camera_in_map in enumerate(poses):
            name = f"pose{n:03d}"
            self.names[np.asarray(camera_in_map, np.float64).round(9).tobytes()] = name
            job_poses.append({"name": name, "eye": (camera_in_map[:3, 3] + offset).tolist(),
                              "optical": camera_in_map[:3, :3].T.tolist()})
        job = {"usd": str(Path(scene).absolute()),  # not resolve(): a lod overlay is symlinks
               "out": str(self.folder), "width": self.canvas_w, "height": self.canvas_h, "focal": float(focal),
               "look": look, "engine": engine, "samples": samples, "lights": lights or [], "poses": job_poses}
        (self.folder / "job.json").write_text(json.dumps(job))
        script = Path(__file__).with_name("blender_render.py")
        subprocess.run([BLENDER, "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(script), "--", str(self.folder / "job.json")],
                       check=True)

    def render(self, camera_in_map: np.ndarray):
        name = self.names[np.asarray(camera_in_map, np.float64).round(9).tobytes()]
        color = cv2.cvtColor(cv2.imread(str(self.folder / f"{name}.png")), cv2.COLOR_BGR2RGB)
        color = cv2.remap(color, self.map_x, self.map_y, cv2.INTER_LINEAR, borderValue=(0, 0, 0))
        return color, None, None, {}

    def close(self) -> None:
        pass
