"""Keyframes from a walk's poses, each with the nearest image from every camera, written as JPG/PNG files.

A new keyframe starts when the sensor has moved --step-m meters or turned --turn-deg degrees since the last one.
Each keyframe gets, per camera, the image closest in time (dropped when more than --max-gap-s away, e.g. a camera
gap), that image's own pose (interpolated to its stamp) and the camera's intrinsics from its CameraInfo.

    python keyframes.py walk.mcap poses.npy out/keyframes \\
        --camera /orbbec/color_image/compressed=/orbbec/color_image/camera_info \\
        [--step-m 0.5] [--turn-deg 15] [--start-s 0 --duration-s 60] [--sheet]

poses.npy: one row per pose, (stamp seconds, x, y, z, qx, qy, qz, qw), sorted by stamp, in the closed map's frame.
Writes out/keyframes.json, out/images/<keyframe>_<camera>.<jpg|png> and, with --sheet, out/sheet_<n>.jpg contact
sheets (keyframe numbers drawn on each image) for picking viewframes by eye. Reads only CompressedImage streams;
convert a memory2 .db with `dtk data to_mcap` first.
"""

import argparse
import io
import json
from pathlib import Path
import sys

from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def pick_keyframes(poses: np.ndarray, step_m: float, turn_deg: float) -> list[int]:
    """Indices of the poses that start a keyframe: moved step_m or turned turn_deg since the last keyframe."""
    rotations = Rotation.from_quat(poses[:, 4:8])
    keep = [0]
    for i in range(1, len(poses)):
        last = keep[-1]
        moved = np.linalg.norm(poses[i, 1:4] - poses[last, 1:4])
        turned = np.degrees((rotations[last].inv() * rotations[i]).magnitude())
        if moved >= step_m or turned >= turn_deg:
            keep.append(i)
    return keep


def pose_at(poses: np.ndarray, slerp: Slerp, stamp: float) -> list[float]:
    stamp = float(np.clip(stamp, poses[0, 0], poses[-1, 0]))
    position = [float(np.interp(stamp, poses[:, 0], poses[:, k])) for k in (1, 2, 3)]
    return position + [float(v) for v in slerp([stamp]).as_quat()[0]]


def image_file(blob: bytes) -> tuple[str, bytes]:
    """(extension, bytes) of an image PIL can open: JPEG and PNG as they are, anything else imagecodecs reads
    (lite_record's cameras are JPEG XL) re-encoded as a quality-95 JPEG."""
    if blob[:3] == b"\xff\xd8\xff":
        return "jpg", blob
    if blob[:8] == b"\x89PNG\r\n\x1a\n":
        return "png", blob
    import imagecodecs
    from PIL import Image

    out = io.BytesIO()
    Image.fromarray(imagecodecs.imread(blob)[..., :3]).save(out, format="JPEG", quality=95)
    return "jpg", out.getvalue()


def camera_name(topic: str) -> str:
    parts = [p for p in topic.strip("/").split("/") if p not in ("compressed", "image_raw", "image")]
    return "_".join(parts) or "camera"


def contact_sheets(out: Path, keyframes: list[dict], camera: str, per_sheet: int = 48) -> None:
    from PIL import Image

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "verify"))
    from labels import put_label

    tiles = [k for k in keyframes if camera in k["images"]]
    for sheet in range(0, len(tiles), per_sheet):
        chunk = tiles[sheet : sheet + per_sheet]
        width, height, columns = 320, 200, 8
        grid = Image.new("RGB", (columns * width, ((len(chunk) - 1) // columns + 1) * height))
        for n, keyframe in enumerate(chunk):
            image = Image.open(out / keyframe["images"][camera]["file"]).convert("RGB")
            image.thumbnail((width, height))
            image = put_label(image, str(keyframe["k"]), (4, 3), size=14, color=(255, 255, 0))
            grid.paste(image, ((n % columns) * width, (n // columns) * height))
        path = out / f"sheet_{sheet // per_sheet:03d}.jpg"
        grid.save(path, quality=85)
        print(f"contact sheet: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mcap", type=Path)
    parser.add_argument("poses", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--camera",
        action="append",
        required=True,
        help="IMAGE_TOPIC=CAMERA_INFO_TOPIC (repeat once per camera)",
    )
    parser.add_argument("--step-m", type=float, default=0.5, help="new keyframe after this much movement")
    parser.add_argument("--turn-deg", type=float, default=15.0, help="new keyframe after this much turning")
    parser.add_argument("--max-gap-s", type=float, default=0.2, help="drop an image further than this in time")
    parser.add_argument("--start-s", type=float, default=0.0, help="skip this much of the walk's start")
    parser.add_argument("--duration-s", type=float, default=None, help="only this much of the walk")
    parser.add_argument("--sheet", action="store_true", help="also write contact sheets")
    args = parser.parse_args()

    poses = np.load(args.poses).astype(np.float64)
    begin = poses[0, 0] + args.start_s
    end = begin + args.duration_s if args.duration_s else poses[-1, 0]
    poses = poses[(poses[:, 0] >= begin) & (poses[:, 0] <= end)]
    slerp = Slerp(poses[:, 0], Rotation.from_quat(poses[:, 4:8]))
    picks = pick_keyframes(poses, args.step_m, args.turn_deg)
    walked = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(poses[:, 1:4], axis=0), axis=1))])
    keyframes = [
        {
            "k": n,
            "t": float(poses[i, 0]),
            "walked_m": round(float(walked[i]), 2),
            "pose": [float(v) for v in poses[i, 1:8]],
            "images": {},
        }
        for n, i in enumerate(picks)
    ]
    times = np.array([k["t"] for k in keyframes])
    print(f"{len(poses)} poses, {walked[-1]:.0f} m walked -> {len(keyframes)} keyframes")

    cameras = {}
    for spec in args.camera:
        image_topic, _, info_topic = spec.partition("=")
        cameras[image_topic] = {"name": camera_name(image_topic), "info_topic": info_topic}
    by_info = {c["info_topic"]: topic for topic, c in cameras.items() if c["info_topic"]}
    (args.out / "images").mkdir(parents=True, exist_ok=True)

    # one pass in time order; each keyframe takes the closer of the last image before it and the first after it
    pending = {topic: 0 for topic in cameras}
    previous = {topic: None for topic in cameras}

    def settle(topic: str, stamp: float | None, blob: bytes | None) -> None:
        camera = cameras[topic]
        while pending[topic] < len(times) and (stamp is None or stamp >= times[pending[topic]]):
            target = times[pending[topic]]
            choices = [c for c in (previous[topic], (stamp, blob) if stamp is not None else None) if c]
            if choices:
                best_stamp, best_blob = min(choices, key=lambda c: abs(c[0] - target))
                if abs(best_stamp - target) <= args.max_gap_s:
                    keyframe = keyframes[pending[topic]]
                    kind, data = image_file(best_blob)
                    file = f"images/{keyframe['k']:05d}_{camera['name']}.{kind}"
                    (args.out / file).write_bytes(data)
                    keyframe["images"][camera["name"]] = {
                        "file": file,
                        "t": best_stamp,
                        "dt": round(best_stamp - target, 4),
                        "pose": pose_at(poses, slerp, best_stamp),
                    }
            pending[topic] += 1
        if stamp is not None:
            previous[topic] = (stamp, blob)

    with open(args.mcap, "rb") as f:
        # CameraInfo is often published once, at the start: read the first of each, whatever the time window
        for info_topic, image_topic in by_info.items():
            f.seek(0)
            for _, _, _, decoded in make_reader(f, decoder_factories=[DecoderFactory()]).iter_decoded_messages(
                topics=[info_topic]
            ):
                cameras[image_topic]["info"] = {
                    "width": int(decoded.width),
                    "height": int(decoded.height),
                    "K": [float(v) for v in decoded.k],
                    "D": [float(v) for v in decoded.d],
                    "distortion_model": decoded.distortion_model,
                }
                break
        f.seek(0)
        reader = make_reader(f, decoder_factories=[DecoderFactory()])
        for _, channel, message, decoded in reader.iter_decoded_messages(
            topics=list(cameras),
            start_time=int((begin - 1.0) * 1e9),
            end_time=int((end + 1.0) * 1e9),
        ):
            settle(channel.topic, message.log_time / 1e9, bytes(decoded.data))
    for topic in cameras:
        settle(topic, None, None)

    summary = {
        "mcap": str(args.mcap.resolve()),
        "poses": str(args.poses.resolve()),
        "step_m": args.step_m,
        "turn_deg": args.turn_deg,
        "cameras": {c["name"]: {"topic": t, **{k: v for k, v in c.items() if k != "name"}} for t, c in cameras.items()},
        "keyframes": keyframes,
    }
    (args.out / "keyframes.json").write_text(json.dumps(summary, indent=1))
    for topic, camera in cameras.items():
        found = sum(camera["name"] in k["images"] for k in keyframes)
        print(f"{camera['name']}: {found} of {len(keyframes)} keyframes have an image; info: {'info' in camera}")
        if args.sheet and found:
            contact_sheets(args.out, keyframes, camera["name"])
    print(f"wrote {args.out / 'keyframes.json'}")


if __name__ == "__main__":
    main()
