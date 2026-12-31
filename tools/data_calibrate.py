"""Fit camera intrinsics/distortion to synchronized LiDAR with Depth Anything V2.

Writes a candidate calibration and held-out diagnostics; never changes the MCAP.
Fisheye uses overlapping perspective tiles, not a single flattened image.
Requires approximate intrinsics and a LiDAR->camera optical transform (from MCAP
CameraInfo/constant TF, or --initial JSON). This is a local refinement, not a
guaranteed target-free recovery from unknown mounting and unknown lens geometry.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import subprocess

import cv2
import numpy as np

from calibration.fit import Geometry, fit, observations, project, transformed, monotonic
from calibration.recording import read_recording, resolve_tf


class DepthAnything:
    def __init__(self, model, revision, device, cache):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        self.torch = torch
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = device
        self.processor = AutoImageProcessor.from_pretrained(model, revision=revision)
        self.model = AutoModelForDepthEstimation.from_pretrained(model, revision=revision).to(device).eval()
        self.identity = dict(model=model, revision=getattr(self.model.config, "_commit_hash", None) or revision,
                             device=device)
        self.cache = cache
        cache.mkdir(parents=True, exist_ok=True)
        print(f"Depth Anything: {self.identity}", flush=True)

    def __call__(self, bgr):
        key = hashlib.sha256(json.dumps(self.identity, sort_keys=True).encode() +
                             str(bgr.shape).encode() + bgr.tobytes()).hexdigest()
        path = self.cache / f"{key}.npy"
        if path.exists():
            return np.load(path, allow_pickle=False)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        inputs = self.processor(images=rgb, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            prediction = self.model(**inputs).predicted_depth
            depth = self.torch.nn.functional.interpolate(prediction.unsqueeze(1), size=bgr.shape[:2],
                                                        mode="bicubic", align_corners=False)[0, 0].cpu().numpy()
        np.save(path, depth)
        return depth


def initial_calibration(initial, info, shape, edges, pair, resize, fov=None, transform=None, pinhole=False):
    h, w = shape
    if fov is not None:
        if pinhole and not 0 < fov < 180:
            raise ValueError("Pinhole horizontal FOV must be between 0 and 180 degrees")
        focal = w / (2*np.tan(np.deg2rad(fov)/2)) if pinhole else w / np.deg2rad(fov)
        seed = dict(width=w, height=h, K=[[focal,0,(w-1)/2],[0,focal,(h-1)/2],[0,0,1]],
                    D=[0]*5 if pinhole else [0]*4, distortion_model="plumb_bob" if pinhole else "equidistant")
    elif initial:
        seed = json.loads(Path(initial).read_text())
    elif info is not None:
        seed = dict(K=list(getattr(info, "k", getattr(info, "K", []))),
                    D=list(getattr(info, "d", getattr(info, "D", []))),
                    width=info.width, height=info.height, distortion_model=info.distortion_model)
    else:
        raise ValueError("No CameraInfo for this camera. Supply --initial JSON with width, height, K, D, "
                         "distortion_model and optionally T_camera_lidar (4x4, optical axes).")
    K, D = np.array(seed["K"], float).reshape(3, 3), np.array(seed["D"], float).ravel()
    model = seed["distortion_model"]
    # Legacy R1 CameraInfo labels the eight OpenCV rational coefficients plumb_bob.
    if info is not None and not initial and fov is None and model == "plumb_bob" and len(D) == 8:
        model = "rational_polynomial"
    if model not in ("equidistant", "plumb_bob", "rational_polynomial"):
        raise ValueError("Supported distortion_model values: equidistant (fisheye), plumb_bob")
    if len(D) != {"equidistant":4, "plumb_bob":5, "rational_polynomial":8}[model]:
        raise ValueError("Expected 4 equidistant, 5 plumb_bob or 8 rational_polynomial coefficients")
    if (seed["height"], seed["width"]) != (h, w):
        if not resize:
            raise ValueError(f"Seed is {seed['width']}x{seed['height']}, stream is {w}x{h}. "
                             "Use --resize-initial only for a known full-image resize; cropped streams need new intrinsics.")
        K[0] *= w / seed["width"]
        K[1] *= h / seed["height"]
    if transform:
        seed["T_camera_lidar"] = json.loads(Path(transform).read_text())["T_camera_lidar"]
    if "scan_to_camera" in pair:
        if "T_camera_lidar" in seed:
            raise ValueError("Articulated TF supplies the mounting transform")
        T = np.eye(4)
    elif "T_camera_lidar" in seed:
        T = np.array(seed["T_camera_lidar"], float).reshape(4, 4)
    else:
        if not pair["camera_frame"] or not pair["lidar_frame"]:
            raise ValueError("Missing sensor frame IDs; supply T_camera_lidar explicitly")
        if "optical" not in pair["camera_frame"]:
            raise ValueError(f"Camera frame {pair['camera_frame']!r} is not explicitly optical. "
                             "Supply T_camera_lidar in --initial to establish right/down/forward axes.")
        T = resolve_tf(edges, pair["lidar_frame"], pair["camera_frame"])
    if not all(np.isfinite(x).all() for x in (K, D, T)) or min(K[0, 0], K[1, 1]) <= 0:
        raise ValueError("Invalid/nonfinite calibration parameters")
    if not np.allclose(K[2], [0, 0, 1]) or abs(K[0, 1]) > 1e-8 or abs(K[1, 0]) > 1e-8:
        raise ValueError("K must have zero skew and bottom row [0,0,1]")
    if not np.allclose(T[3], [0, 0, 0, 1]) or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-5) or np.linalg.det(T[:3, :3]) < 0.999:
        raise ValueError("T_camera_lidar must be a proper rigid transform")
    if model == "equidistant" and monotonic(D, np.deg2rad(100)).min() <= 0.05:
        raise ValueError("Initial fisheye model folds within 100 degrees off-axis")
    return K, D, T, model


def overlays(pairs, K, D, T, model, output, prefix):
    for i, pair in enumerate(pairs):
        if i % 4 != 3:
            continue
        bgr = pair["image"].copy()
        xyz = transformed(pair["points"], T)
        uv = project(xyz, K, D, model)
        distance = np.linalg.norm(xyz, axis=1)
        h, w = bgr.shape[:2]
        valid = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h) & (distance > 0.5)
        if model != "equidistant":
            valid &= xyz[:, 2] > 0
        colors = cv2.applyColorMap(np.clip(distance/20*255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO).reshape(-1, 3)
        for j in np.flatnonzero(valid)[np.argsort(distance[valid])[::-1]][::3]:
            cv2.circle(bgr, tuple(uv[j].astype(int)), 2, tuple(int(c) for c in colors[j]), -1)
        cv2.imwrite(str(output / f"{prefix}_{i:03d}.jpg"), bgr)


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("recording")
    p.add_argument("camera")
    p.add_argument("--lidar", help="PointCloud2 stream; automatic if exactly one")
    p.add_argument("--map-body-frame", help="Explicit static-map mode: transform the single map cloud into this body frame at each image timestamp; localization remains unverified")
    p.add_argument("--common-domain", action="store_true", help="Use a shared physical lens search domain across FOV starts (automatic with --fovs)")
    p.add_argument("--rectify-fov", type=float, help="Use a fixed FOV rectification/depth bank for every initialization (diagnostic control)")
    p.add_argument("--auto", action="store_true", help="Fit multiple starts (pinhole with --native-depth, otherwise fisheye) on the first half of the window and evaluate LiDAR boundary alignment on the second half")
    p.add_argument("--final-plan", type=Path, help="With --auto, freeze successful development fits before evaluating reserved MCAP scenes and independent measurements")
    p.add_argument("--fovs", help="Comma-separated FOV initializations; run all and check projection stability")
    p.add_argument("--fov", type=float, help="Initialize a zero-distortion lens (pinhole with --native-depth, otherwise fisheye) from horizontal FOV in degrees, ignoring CameraInfo")
    p.add_argument("--transform", help="JSON containing T_camera_lidar, independent of intrinsics")
    p.add_argument("--initial", help="Calibration JSON with K, D, image dimensions and distortion model")
    p.add_argument("--resize-initial", action="store_true", help="Explicitly assert seed->stream is a full-image resize")
    p.add_argument("--fit-extrinsics", action="store_true", help="Also refine mounting (+/-0.15 m, +/-0.12 rad per axis)")
    p.add_argument("--out", type=Path, default=Path("camera_calibration"))
    p.add_argument("--tag-survey", type=Path, help="Match AprilTag 36h11 image corners to surveyed XYZ coordinates from stationary captures")
    p.add_argument("--reference-camera", help="Calibrated auxiliary image stream for automatic LiDAR surface landmarks")
    p.add_argument("--reference-info", help="CameraInfo topic for the auxiliary camera")
    p.add_argument("--landmarks", type=Path, help="Measured training correspondences JSON for fisheye refinement")
    p.add_argument("--comparison-window", type=float, nargs=2, metavar=("START","SECONDS"), help="Require improvement over the seed on a disjoint time window")
    p.add_argument("--optical-frame", help="Recorded TF optical frame for articulated alignment when the image header uses a stream alias")
    p.add_argument("--info-topic", help="Explicit CameraInfo stream when legacy frame IDs are empty")
    p.add_argument("--scan-arrival-latency", type=float, help="Legacy Livox uptime clock: estimated scan end is MCAP log time minus this many seconds")
    p.add_argument("--livox-deskew", action="store_true", help="Aggregate timed Livox returns around exposure, using nanoseconds after sensor scan-start stamp and 2 ms pose bins")
    p.add_argument("--articulated-reference", help="Continuous reference TF frame; asserts image frame uses optical axes and aligns each scan at its timestamp to the moving camera at exposure")
    p.add_argument("--track-span", type=int, default=1, help="Number of future sampled frames searched for LiDAR-supported feature matches (1 through 6)")
    p.add_argument("--surface-tracks", action="store_true", help="Constrain pinhole fits with tracked features on local LiDAR planes; requires rigid motion compensation")
    p.add_argument("--native-sampling-fov", type=float, help=argparse.SUPPRESS)
    p.add_argument("--native-depth", action="store_true", help="Experimental pinhole fit using native-image depth predictions")
    p.add_argument("--line-boundaries", action="store_true",
                   help="Experimental joint straight-line and LiDAR refinement assuming square pixels")
    p.add_argument("--fixed-line-sampling", action="store_true",
                   help="Select training boundaries and spatial weights with the shared depth sampling lens")
    p.add_argument("--boundary-contrast", action="store_true",
                   help="Experimental multiscale focal and center refinement with local shifted controls")
    p.add_argument("--boundary-refinement", action="store_true", help="Experimentally refine focal lengths and principal point using training-frame LiDAR boundaries")
    p.add_argument("--spatial-sampling", action="store_true", help="Balance LiDAR samples across perspective tile regions")
    p.add_argument("--radial-only", action="store_true", help="Fit a shared focal scale and k1 only, preserving aspect, center, higher coefficients and mount")
    p.add_argument("--radial-search", action="store_true", help="Initialize the full fit by profiling depth scale and offset over focal scale and radial distortion")
    p.add_argument("--reduce-rational", action="store_true", help="Remove one near-cancelling positive rational root pair before calibration")
    p.add_argument("--depth-convergence", action="store_true", help="Refit cumulative thirds of the same Depth Anything and LiDAR observations and report projection drift")
    p.add_argument("--frames", type=int, help="Sample count (40 with --auto, otherwise 20)")
    p.add_argument("--start", type=float, default=0)
    p.add_argument("--seconds", type=float, default=60)
    p.add_argument("--motion-compensate", action="store_true", help="Transform complete clouds from LiDAR timestamp to camera timestamp using interpolated rigid-body TF; not per-point scan deskew")
    p.add_argument("--max-dt", type=float, default=0.04, help="Maximum sensor timestamp mismatch, seconds")
    p.add_argument("--clock", choices=("sensor", "log"), default="sensor")
    p.add_argument("--tile-size", type=int, default=384)
    p.add_argument("--points-per-tile", type=int, default=800)
    p.add_argument("--iterations", type=int, default=1, help="Outer re-rectification/inference iterations")
    p.add_argument("--max-nfev", type=int, default=100)
    p.add_argument("--model", default="depth-anything/Depth-Anything-V2-Small-hf")
    p.add_argument("--revision", default="main")
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    p.add_argument("--cache", type=Path, default=Path.home()/".cache/dtk/camera_calibrate/depth")
    p.add_argument("--export-training-pairs", type=Path, help="With --inspect, save training images, aligned XYZ arrays and exposure timestamps in a new directory")
    p.add_argument("--check-coverage", type=Path, help="Check baseline LiDAR support on this window before inference and write JSON")
    p.add_argument("--inspect", action="store_true", help="Validate sampling and seeds without loading a neural model")
    return p


def geometry_training_indices(limit):
    """Independent of tile density. Never include future pairs or the depth holdout."""
    return [i for i in range(limit) if i % 4 != 3]


def evidence_digest(pairs, observations):
    """Fingerprint synchronized inputs and actual samples independent of solver start."""
    digest = hashlib.sha256()
    def add(value):
        array = np.ascontiguousarray(value)
        digest.update(str((array.shape, array.dtype.str)).encode("ascii"))
        digest.update(memoryview(array).cast("B") if array.size else b"")
    for pair in pairs:
        for key in ("ts", "dt", "image", "points", "scan_origin", "scan_points", "scan_to_camera"):
            if key in pair:
                digest.update(key.encode("ascii"))
                add(pair[key])
    for obs in observations:
        digest.update(obs.model.encode("ascii"))
        for key in ("frame", "points", "depth", "valid", "rotation", "focal", "seed_K", "seed_D"):
            if hasattr(obs, key):
                digest.update(key.encode("ascii"))
                add(getattr(obs, key))
    return digest.hexdigest()


def runtime_versions():
    import scipy
    import torch
    import transformers
    return dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                opencv=cv2.__version__, torch=torch.__version__, transformers=transformers.__version__)


def fit_failures(result):
    """Summarize the recorded failure causes without changing eligibility."""
    reasons = [msg for iteration in result["iterations"] for msg in iteration["warnings"]]
    if result["motion_warning"]:
        reasons.append(result["motion_warning"])
    held = result["held_out"]
    metric = "median_relative_inverse_range_error"
    if not held["after"][metric] < held["before"][metric]:
        reasons.append("Final held-out depth error did not improve over the initial lens")
    comparison = result.get("comparison_window")
    if comparison and comparison["status"] != "improved":
        reasons.append(comparison.get("reason") or "Paired LiDAR boundary check failed")
    return list(dict.fromkeys(reasons))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["lidar-landmarks"]:
        from calibration.reference_eye import main as extract
        return extract(argv[1:])
    if argv[:1] == ["r1-stereo"]:
        from calibration.r1_stereo import main as stereo
        return stereo(argv[1:])
    if argv[:1] == ["verify-landmarks"]:
        from calibration.verify_landmarks import main as verify
        return verify(argv[1:])
    p = parser()
    args = p.parse_args(argv)
    if args.final_plan and not args.auto:
        p.error("--final-plan requires --auto")
    if args.fixed_line_sampling and (not args.line_boundaries or not (
            args.auto or args.rectify_fov is not None or args.native_sampling_fov is not None
            or (args.fovs and args.native_depth))):
        p.error("--fixed-line-sampling requires --line-boundaries and a shared sampling lens, e.g. --auto")
    if args.line_boundaries and (args.boundary_contrast or args.boundary_refinement or args.radial_only
                                 or args.iterations != 1 or not (args.auto or args.comparison_window)):
        p.error("--line-boundaries needs one iteration, no other boundary or radial-only mode and --auto or --comparison-window")
    if args.boundary_contrast and (args.boundary_refinement or args.radial_only or args.iterations != 1):
        p.error("Choose one boundary method. Contrast requires one iteration and a free lens center")
    if args.boundary_contrast and not (args.auto or args.comparison_window):
        p.error("Boundary contrast requires --auto or a separate --comparison-window")
    if args.depth_convergence and args.iterations != 1:
        p.error("Cumulative fits require --iterations 1 to avoid initializing earlier windows from future data")
    if args.export_training_pairs and (not args.inspect or args.fovs):
        p.error("--export-training-pairs requires --inspect and a single initialization")
    if args.comparison_window:
        start, seconds = args.comparison_window
        if not np.isfinite([start, seconds]).all() or start < 0 or seconds <= 0:
            p.error("Invalid comparison window")
        if start < args.start + args.seconds and start + seconds > args.start:
            p.error("Comparison window overlaps requested recording window")
    if args.articulated_reference and (args.fit_extrinsics or args.transform):
        p.error("Articulated alignment currently supports fixed recorded mounting")
    if bool(args.reference_camera) != bool(args.reference_info):
        p.error("Supply both --reference-camera and --reference-info")
    if args.reference_camera and (args.landmarks or args.tag_survey or args.articulated_reference or args.map_body_frame or args.clock != "sensor" or not (args.motion_compensate or args.auto)):
        p.error("Automatic LiDAR landmarks require sensor time, rigid motion compensation and live scans")
    if args.tag_survey and args.landmarks:
        p.error("Choose one landmark input")
    if not 1 <= args.track_span <= 6:
        p.error("--track-span must be between 1 and 6")
    if args.check_coverage and (args.auto or args.inspect or args.comparison_window):
        p.error("--check-coverage uses --start and --seconds directly. Supply --fovs for multiple seeds")
    if args.frames is None:
        args.frames = 40 if args.auto else 20
    if args.auto:
        if args.inspect or args.initial or args.fov is not None:
            p.error("--auto requires multi-start fitting; use --fovs to specify starts")
        args.fovs = args.fovs or ("80,100" if args.native_depth else "140,172")
        if args.seconds <= 0 or args.start < 0:
            p.error("Choose a positive duration and nonnegative start")
    if args.native_sampling_fov is not None and not (
            args.native_depth and args.fov is not None and 30 < args.native_sampling_fov <= args.fov < 150):
        p.error("Shared native sampling requires a pinhole FOV start covering the sampling field")
    if args.native_depth and (args.rectify_fov is not None or args.spatial_sampling):
        p.error("--native-depth uses native pinhole images and cannot use perspective tile options")
    if args.reduce_rational and (args.fovs or args.fov is not None):
        p.error("--reduce-rational requires recorded or supplied coefficients. FOV starts use zero distortion")
    if args.rectify_fov is not None and not 30 < args.rectify_fov < 210:
        p.error("--rectify-fov must be between 30 and 210 degrees")
    if args.rectify_fov is not None and args.iterations != 1:
        p.error("Fixed rectification control requires --iterations 1")
    if (args.fovs or args.common_domain) and args.iterations != 1:
        p.error("Shared physical search bounds currently require --iterations 1")
    if args.fovs:
        if args.fov is not None or args.initial:
            p.error("--fovs cannot be combined with --fov or --initial")
        try:
            seeds = [float(x) for x in args.fovs.split(",")]
        except ValueError:
            p.error("--fovs must contain comma-separated numbers")
        low, high = (30, 150) if args.native_depth else (90, 210)
        if len(set(seeds)) < 2 or any(not low < x < high for x in seeds):
            p.error(f"--fovs needs at least two different FOVs between {low} and {high}")
    if args.fovs and not args.check_coverage:
        args.out.mkdir(parents=True, exist_ok=False)
        original = list(sys.argv[1:] if argv is None else argv)
        child_args = ["--common-domain"]
        if args.native_depth:
            child_args.extend(["--native-sampling-fov", str(min(seeds))])
        skip = False
        for item in original:
            if skip:
                skip = False
                continue
            if args.auto and item == "--auto":
                continue
            if item in ("--fovs", "--out", "--final-plan"):
                skip = True
                continue
            if item.startswith(("--fovs=", "--out=", "--final-plan=")):
                continue
            child_args.append(item)
        if args.auto:
            fit_seconds = args.seconds if args.comparison_window else args.seconds / 2
            check_start, check_seconds = args.comparison_window or (args.start + fit_seconds, fit_seconds)
            child_args.extend(["--seconds", str(fit_seconds), "--frames", str(args.frames), "--depth-convergence"])
            if not args.comparison_window:
                child_args.extend(["--comparison-window", str(check_start), str(check_seconds)])
            if args.rectify_fov is None and not args.native_depth:
                child_args.extend(["--rectify-fov", "156"])
            if not args.map_body_frame and not args.articulated_reference:
                child_args.append("--motion-compensate")
        runs, candidates = [], []
        for index, seed in enumerate(seeds):
            folder = args.out / f"seed_{index}_{seed:g}"
            command = [sys.executable, str(Path(__file__).resolve()), *child_args,
                       "--fov", str(seed), "--out", str(folder)]
            with (args.out/f"seed_{index}.log").open("w") as log:
                code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode
            result_path = folder/"calibration.json"
            runs.append(dict(fov=seed, exit_code=code, result=str(result_path), log=str(args.out/f"seed_{index}.log")))
            if not result_path.exists():
                with Path(runs[-1]["log"]).open("rb") as stream:
                    stream.seek(max(0, stream.seek(0, 2) - 4096))
                    lines = stream.read().decode(errors="replace").strip().splitlines()
                runs[-1]["error"] = lines[-1][:500] if lines else f"Fit exited with code {code}"
            else:
                result = json.loads(result_path.read_text())
                runs[-1]["fit_failures"] = fit_failures(result)
                runs[-1]["evidence_sha256"] = result["iterations"][0].get("evidence_sha256")
                if args.fixed_line_sampling:
                    runs[-1]["line_selections"] = result["iterations"][0].get("line_selections")
                if result["status"] == "candidate" and code == 0:
                    candidates.append(str(result_path))
        from calibration.stability import compare
        stability = compare(candidates) if len(candidates) >= 2 else dict(status="insufficient_candidates")
        report = dict(status="unvalidated" if stability["status"] == "consistent" and len(candidates)==len(seeds) else "rejected",
                      runs=runs, stability=stability, accepted=False,
                      reason="Independent geometric validation is required even when seed projections agree.")
        if any("error" in run for run in runs):
            report["reason"] = "One or more initializations failed before producing parameters. See runs[].error"
        elif len(candidates) < len(seeds):
            report["reason"] = "One or more starts failed development checks. See runs[].fit_failures"
        elif stability["status"] != "consistent":
            report["reason"] = "Starts failed projection stability or common support checks"
        available = [run["result"] for run in runs if Path(run["result"]).is_file()]
        report["all_seed_stability"] = compare(available) if len(available) >= 2 else None
        if args.fixed_line_sampling:
            selections = [run.get("line_selections") for run in runs]
            expected = 3 if args.auto or args.depth_convergence else 1
            identical = all(s and len(s) == expected and all(s) and s == selections[0]
                            for s in selections)
            report["identical_line_selections"] = identical
            if not identical and report["status"] == "unvalidated":
                report.update(status="rejected", reason="Shared line and boundary selections differ across starts")
        if args.auto:
            evidence = [run.get("evidence_sha256") for run in runs]
            report["identical_depth_evidence"] = all(evidence) and len(set(evidence)) == 1
            if not report["identical_depth_evidence"] and report["status"] == "unvalidated":
                report.update(status="rejected", reason="FOV starts used different synchronized observations or depth samples")
            from calibration.edges import main as evaluate_edges, passes_boundary_check
            if available:
                edge_dir = args.out / "validation"
                options = ["--map-body-frame", args.map_body_frame] if args.map_body_frame else ["--motion-compensate"]
                if args.articulated_reference:
                    options = ["--articulated-reference", args.articulated_reference]
                    if args.livox_deskew:
                        options.append("--livox-deskew")
                    if args.scan_arrival_latency is not None:
                        options.extend(["--scan-arrival-latency", str(args.scan_arrival_latency)])
                if args.optical_frame:
                    options.extend(["--optical-frame", args.optical_frame])
                if args.info_topic:
                    options.extend(["--info-topic", args.info_topic])
                if args.lidar:
                    options.extend(["--lidar", args.lidar])
                try:
                    evaluate_edges([args.recording, args.camera, *available, "--out", str(edge_dir),
                                    "--start", str(check_start), "--seconds", str(check_seconds),
                                    "--frames", str(args.frames), "--clock", args.clock,
                                    "--max-dt", str(args.max_dt), *options])
                    evidence = json.loads((edge_dir / "report.json").read_text())
                    summaries = {}
                    for path in available:
                        rows = [r for r in evidence["results"] if r["calibration"] == path]
                        good = sum(passes_boundary_check(row) for row in rows)
                        summaries[path] = dict(frames=len(rows), passing_frames=good)
                    report["edge_validation"] = summaries
                    if any(v["passing_frames"] <= v["frames"] / 2 for v in summaries.values()):
                        report.update(status="rejected", reason="Too few frames pass independent LiDAR boundary checks")
                except ValueError as error:
                    report.update(status="rejected", reason=f"Insufficient validation evidence: {error}")
        if args.final_plan:
            from calibration.final_check import finalize
            try:
                passed, checksum = finalize(args, report, overlays)
                report.update(status="accepted" if passed else "rejected", accepted=passed,
                              protocol_sha256=checksum, final_evaluation=str(args.out/"final/evaluation.json"),
                              reason="All frozen checks passed" if passed else "Failed frozen geometric checks")
                if passed:
                    report["calibration"] = str(args.out/"final/calibration.json")
            except (ValueError, OSError, KeyError, TypeError) as error:
                report.update(status="rejected", accepted=False, final_error=str(error))
        (args.out/"multistart.json").write_text(json.dumps(report, indent=2)+"\n")
        print(json.dumps(report, indent=2))
        return 0 if report["accepted"] else 2
    upper_fov = 180 if args.native_depth else 210
    if args.fov is not None and not 30 < args.fov < upper_fov:
        p.error(f"--fov must be between 30 and {upper_fov} degrees")
    if args.fov is not None and args.initial:
        p.error("Choose --fov or --initial, not both")
    if args.frames < 6 or args.seconds <= 0 or args.start < 0 or args.max_dt <= 0 or args.iterations < 1 or args.max_nfev < 1 or args.points_per_tile < 80 or args.tile_size < 128:
        p.error("Need frames>=6, seconds/max-dt/iterations/max-nfev>0, start>=0, points-per-tile>=80, tile-size>=128")
    pairs, edges, info, camera, lidar = read_recording(args.recording, args.camera, args.lidar,
        frames=args.frames, seconds=args.seconds, start=args.start, tolerance=args.max_dt, clock=args.clock, motion_compensate=args.motion_compensate, map_body_frame=args.map_body_frame, articulated_reference=args.articulated_reference, deskew=args.livox_deskew, scan_latency=args.scan_arrival_latency, optical_frame=args.optical_frame, info_topic=args.info_topic)
    h, w = pairs[0]["image"].shape[:2]
    if args.map_body_frame:
        print(f"{camera}: {w}x{h}, {len(pairs)} images aligned to {lidar} through TF (localization unverified)", flush=True)
    else:
        print(f"{camera}: {w}x{h}, {len(pairs)} pairs with {lidar}; max timestamp difference {max(abs(p['dt']) for p in pairs):.4f}s", flush=True)
    if args.check_coverage:
        from calibration.edges import inspect_coverage
        models = []
        for fov in (seeds if args.fovs else [args.fov]):
            k, d, transform, lens = initial_calibration(args.initial, info, (h, w), edges,
                pairs[0], args.resize_initial, fov, args.transform, pinhole=args.native_depth)
            if args.reduce_rational:
                from calibration.lens import reduce_rational
                if lens != "rational_polynomial":
                    p.error("--reduce-rational requires eight OpenCV rational coefficients")
                d, _ = reduce_rational(d)
            models.append(dict(fov=fov, K=k.tolist(), D=d.tolist(), T_camera_lidar=transform.tolist(),
                               distortion_model=lens))
        reports = inspect_coverage(pairs, models)
        blocked = any(r["status"] == "insufficient_baseline_returns" for r in reports)
        result = dict(camera=camera, lidar=lidar, recording=str(Path(args.recording).resolve()),
                      start=args.start, seconds=args.seconds, requested_frames=args.frames,
                      width=w, height=h, accepted=False, status="insufficient_baseline_returns" if blocked else "not_ruled_out",
                      baselines=[dict(model=m, **r) for m, r in zip(models, reports)])
        with args.check_coverage.open("x") as output:
            json.dump(result, output, indent=2)
        for m, r in zip(models, reports):
            print(f"FOV {m['fov']}: at most {r['max_passing_frames']}/{len(pairs)} frames can pass, "
                  f"{r['required_passing_frames']} required. Baseline spread in {r['baseline_spread_frames']} frames.")
            for name, counts in r["outer_quadrants"].items():
                print(f"  {name}: median {counts['median_returns']:g} returns, "
                      f"{counts['median_boundaries']:g} depth boundaries")
            if r["baseline_spread_frames"] < r["required_passing_frames"]:
                print("  Sparse baseline spread. Check the outer quadrants before recording more data.")
        return 2 if blocked else 0
    K, D, T, model = initial_calibration(args.initial, info, (h, w), edges, pairs[0], args.resize_initial, args.fov, args.transform, pinhole=args.native_depth)
    reduction = None
    if args.reduce_rational:
        from calibration.lens import reduce_rational
        if model != "rational_polynomial":
            p.error("--reduce-rational requires eight OpenCV rational coefficients")
        D, reduction = reduce_rational(D)
    if args.radial_only and (args.fit_extrinsics or args.boundary_refinement or args.landmarks or args.reference_camera or args.tag_survey):
        p.error("--radial-only requires a fixed mount and no subsequent geometry refinement")
    if args.radial_search and (args.iterations != 1 or not (
            args.native_depth or (model == "equidistant" and args.rectify_fov is not None))):
        p.error("Radial search needs one iteration and either --native-depth or fixed --rectify-fov")
    if args.common_domain and model != "equidistant" and not (args.native_depth and args.fov is not None):
        raise ValueError("Common pinhole domain requires --native-depth and a zero-distortion FOV start")
    if not args.inspect or args.tag_survey:
        args.out.mkdir(parents=True, exist_ok=False)
    if args.tag_survey:
        from calibration.landmarks import extract_recorded_survey, extract_survey
        args.landmarks = args.out / "detected_landmarks.json"
        if "placements" in json.loads(args.tag_survey.read_text()):
            extract_recorded_survey(args.tag_survey, args.landmarks, pairs, camera, training=True)
        else:
            extract_survey(args.tag_survey, args.landmarks)
        print(f"Measured tag matches: {args.landmarks}", flush=True)
    if args.inspect:
        if args.export_training_pairs:
            from calibration.landmarks import export_training_pairs
            export_training_pairs(pairs, camera, args.export_training_pairs)
        print(json.dumps(dict(width=w, height=h, K=K.ravel().tolist(), D=D.tolist(),
                              T_camera_lidar=T.tolist(), distortion_model=model), indent=2))
        return 0
    if args.reference_camera:
        from calibration.reference_eye import main as extract
        args.landmarks = args.out / "reference_landmarks.json"
        extract([args.recording, camera, "--lidar", lidar, "--reference-camera", args.reference_camera,
                 "--reference-info", args.reference_info, "--start", str(args.start),
                 "--seconds", str(args.seconds), "--frames", str(args.frames), "--out", str(args.landmarks)])
    if args.depth_convergence and args.landmarks and "timestamps" not in json.loads(args.landmarks.read_text()):
        raise ValueError("Cumulative landmark fits require individual target exposure timestamps")
    baseline = (K.copy(), D.copy(), T.copy())
    motion_diagnostics = []
    for pair in pairs:
        distance = np.linalg.norm(pair["points"], axis=1)
        distance = distance[distance > .5]
        near = float(np.percentile(distance, 5)) if len(distance) else .5
        motion = pair.get("motion_estimates", [])
        bound = max((abs(pair["dt"])*max(K[0,0],K[1,1])*
                     (m["rotation_radps"]+m["translation_mps"]/near) for m in motion), default=None)
        motion_diagnostics.append(dict(ts=pair["ts"],dt=pair["dt"],pixel_displacement_estimate=bound,
                                       near_range_m=near,motion=motion))
    (args.out/"motion.json").write_text(json.dumps(motion_diagnostics,indent=2)+"\n")
    overlays(pairs, K, D, T, model, args.out, "before")
    infer = DepthAnything(args.model, args.revision, args.device, args.cache)
    reports = []
    baseline_held = None
    for iteration in range(args.iterations):
        folder = args.out / f"iteration_{iteration+1}"
        folder.mkdir()
        rect_K, rect_D = K, D
        if args.rectify_fov is not None:
            if model != "equidistant":
                raise ValueError("--rectify-fov control requires equidistant model")
            focal = w / np.deg2rad(args.rectify_fov)
            rect_K = np.array([[focal,0,(w-1)/2],[0,focal,(h-1)/2],[0,0,1]])
            rect_D = np.zeros(4)
        if args.native_depth:
            if model == "equidistant" or args.rectify_fov or args.spatial_sampling:
                raise ValueError("Native-image depth requires pinhole geometry without tile options")
            from calibration.fit import native_observations
            sample_K = K.copy()
            if args.native_sampling_fov is not None:
                sample_K[0,0] = sample_K[1,1] = w / (2*np.tan(np.deg2rad(args.native_sampling_fov)/2))
            obs = native_observations(pairs, sample_K, D, T, infer, args.points_per_tile)
        else:
            obs = observations(pairs, rect_K, rect_D, T, model, infer, folder, args.tile_size, args.points_per_tile, spatial_sampling=args.spatial_sampling)
        line_sampling = None
        if args.fixed_line_sampling:
            line_sampling = dict(K=sample_K if args.native_depth else rect_K,
                                 D=D if args.native_depth else rect_D,
                                 T_camera_lidar=T, distortion_model=model)
        evidence_sha256 = evidence_digest(pairs, obs)
        if baseline_held is None:
            baseline_held = [o for o in obs if o.frame % 4 == 3]
        geometry = Geometry(K, D, T, (h, w), args.fit_extrinsics, common_domain=args.common_domain)
        if args.radial_only:
            from calibration.lens import RadialGeometry
            geometry = RadialGeometry(K, D, T, (h, w))
        surface_tracks = None
        if args.surface_tracks:
            if model == "equidistant" or not args.motion_compensate or args.fit_extrinsics:
                raise ValueError("Surface tracks require a fixed pinhole mount and --motion-compensate")
            from calibration.surface_tracks import collect
            surface_tracks = collect(pairs, K, D, T, model, span=args.track_span)
        def fit_candidate(items, limit):
            frames = geometry_training_indices(limit)
            start = None
            if args.radial_search:
                from calibration.lens import RadialGeometry, radial_search
                radial = RadialGeometry(K, D, T, (h,w))
                x, search = radial_search(items, radial)
                if args.radial_only:
                    start = x
                else:
                    start = geometry.start.copy()
                    start[:2] += x[0]
                    start[4] = x[1]
                    if model == "equidistant":
                        # Match the physical k2 under Geometry's positive-slack transform.
                        from calibration.fit import radial_floor, radial_step
                        slack = D[1]-radial_floor(D[0])
                        start[5] = radial_step(slack, max(D[1]-radial_floor(D[0]+x[1]), 1e-12))
                    start = np.clip(start, geometry.lower, geometry.upper)
                search["initial_parameters"] = start.tolist()
            k, d, transform, diagnostics = fit(items, geometry, args.max_nfev, surface_tracks, start)
            diagnostics["geometry_training_pairs"] = len(frames)
            diagnostics["pairs_without_depth_tiles"] = sorted(set(frames) - {o.frame for o in items})
            if args.radial_search:
                diagnostics["radial_search"] = search
            if args.line_boundaries:
                from calibration.line_boundaries import refine as refine_lines
                k, d, evidence = refine_lines([pairs[i] for i in frames], k, d, transform, model,
                                               args.max_nfev, common_domain=args.common_domain,
                                               sampling=line_sampling)
                diagnostics["line_boundaries"] = evidence
                if evidence["warnings"]:
                    diagnostics["warnings"].extend(evidence["warnings"])
                    diagnostics["status"] = "rejected"
            if args.boundary_contrast:
                from calibration.edges import boundary_points
                from calibration.contrast import distance_field, refine as refine_contrast
                samples = ((boundary_points(pairs[i]), distance_field(pairs[i]["image"])) for i in frames)
                k, evidence = refine_contrast(samples, k, d, transform, model)
                diagnostics["boundary_contrast"] = evidence
                if evidence["at_bound"]:
                    diagnostics["status"] = "rejected"
                    diagnostics["warnings"].append("Boundary contrast reached a search bound")
            if args.boundary_refinement:
                from calibration.boundary_fit import refine as refine_boundaries
                k, diagnostics["boundary_refinement"] = refine_boundaries(
                    [pairs[i] for i in frames], k, d, transform, model)
            if args.landmarks:
                from calibration.landmarks import refine
                k, d, transform, diagnostics["landmark_refinement"] = refine(
                    args.landmarks, camera, pairs[0]["lidar_frame"], (h, w),
                    k, d, transform, args.fit_extrinsics, model, [pairs[i]["ts"] for i in frames],
                    common_domain=args.common_domain)
                if diagnostics["landmark_refinement"].get("active_bounds"):
                    diagnostics["warnings"].append("Landmark refinement reached a search bound")
                    diagnostics["status"] = "rejected"
                if diagnostics["landmark_refinement"].get("status") == "insufficient_evidence":
                    diagnostics["warnings"].append("Too few landmark measurements in the fitted interval")
                    diagnostics["status"] = "rejected"
            return k, d, transform, diagnostics

        prefix_paths = []
        prefix_counts = []
        line_selections = []
        if args.depth_convergence:
            from calibration.stability import compare
            for limit in (len(pairs)//3, 2*len(pairs)//3):
                subset = [o for o in obs if o.frame < limit]
                pk, pd, pt, diagnostics = fit_candidate(subset, limit)
                path = folder / f"prefix_{limit}.json"
                path.write_text(json.dumps(dict(camera=camera, width=w, height=h, distortion_model=model,
                    K=pk.tolist(), D=pd.tolist(), T_camera_lidar=pt.tolist(), end_timestamp=pairs[limit-1]["ts"],
                    frames=limit, start_timestamp=pairs[0]["ts"], diagnostics=diagnostics), indent=2))
                prefix_paths.append(path)
                prefix_counts.append(diagnostics["training_frames"])
                if args.fixed_line_sampling:
                    line_selections.append(diagnostics["line_boundaries"]["selection_sha256"])
        K, D, T, report = fit_candidate(obs, len(pairs))
        if args.fixed_line_sampling:
            report["line_selections"] = line_selections + [report["line_boundaries"]["selection_sha256"]]
        if args.depth_convergence:
            path = folder / "prefix_full.json"
            path.write_text(json.dumps(dict(camera=camera, width=w, height=h, distortion_model=model,
                K=K.tolist(), D=D.tolist(), T_camera_lidar=T.tolist(), end_timestamp=pairs[-1]["ts"],
                frames=len(pairs), start_timestamp=pairs[0]["ts"], diagnostics=report), indent=2))
            prefix_paths.append(path)
            trajectory = [compare(prefix_paths[i:i+2]) for i in range(2)]
            prefix_counts.append(report["training_frames"])
            report["cumulative_training_frames"] = prefix_counts
            if any(b <= a for a, b in zip(prefix_counts, prefix_counts[1:])):
                report["warnings"].append("A cumulative window added no usable training frames")
                report["status"] = "rejected"
            report["depth_convergence"] = trajectory
            if any(step["status"] != "consistent" for step in trajectory):
                report["warnings"].append("Cumulative depth fits exceed the temporal projection stability limit")
                report["status"] = "rejected"
        report["evidence_sha256"] = evidence_sha256
        reports.append(report)
        print(json.dumps(report, indent=2), flush=True)
        if report["status"] == "rejected":
            break
    from calibration.fit import evaluate
    final_comparison = dict(before=evaluate(baseline_held, *baseline), after=evaluate(baseline_held, K, D, T))
    improved = final_comparison["after"]["median_relative_inverse_range_error"] < final_comparison["before"]["median_relative_inverse_range_error"]
    status = "candidate" if improved and all(r["status"] == "candidate" for r in reports) else "rejected"
    motion_values = [m["pixel_displacement_estimate"] for m in motion_diagnostics if m["pixel_displacement_estimate"] is not None]
    motion_warning = None
    if args.map_body_frame:
        motion_warning = "Static-map localization accuracy has not been independently validated"
    elif not args.articulated_reference and len(motion_values) < len(pairs)*.8:
        motion_warning = "Insufficient odometry coverage to assess synchronization motion error"
    elif not args.articulated_reference and not args.motion_compensate and np.percentile(motion_values,95) > 5:
        motion_warning = "Estimated synchronization motion displacement exceeds 5 pixels; compensate motion or use a slower/static window"
    if motion_warning:
        status = "rejected"
    if model != "equidistant":
        from calibration.fit import rays
        y, x = np.mgrid[.05*h:.95*h:31j, .05*w:.95*w:51j]
        _, valid = rays(np.column_stack((x.ravel(),y.ravel())), K, D, model, return_valid=True)
        report["inverse_support_fraction"] = float(valid.mean())
        if valid.mean() < .95:
            report["warnings"].append("Pinhole inverse covers less than 95% of the evaluation grid")
            report["status"] = status = "rejected"
    result = dict(status=status, radial_only=args.radial_only, rational_reduction=reduction, motion_warning=motion_warning, accepted=False, geometric_validation="not_established", camera=camera, lidar=lidar, width=w, height=h,
                  distortion_model=model, K=K.ravel().tolist(), D=D.tolist(), T_camera_lidar=T.tolist(),
                  transform_convention="camera optical (right/down/forward) <- lidar, metres",
                  recording=str(Path(args.recording).resolve()), depth_model=infer.identity,
                  runtime_versions=runtime_versions(),
                  native_depth=args.native_depth, native_sampling_fov=args.native_sampling_fov, fixed_rectification_fov=args.rectify_fov, common_search_domain=args.common_domain,
                  camera_frame=pairs[0]["camera_frame"], point_frame=pairs[0]["lidar_frame"], map_body_frame=args.map_body_frame,
                  map_alignment=[dict(ts=pair["ts"], source_frame=pair["map_source_frame"],
                                      T_body_map=pair["T_body_map"]) for pair in pairs] if args.map_body_frame else None,
                  scan_arrival_latency=args.scan_arrival_latency, livox_deskew=args.livox_deskew, articulated_reference=args.articulated_reference, scan_alignment=[dict(timestamp=p["ts"], cloud_timestamp=None if args.livox_deskew else p["ts"]+p["dt"], source=p["source_frame"], transform=p["scan_to_camera"]) for p in pairs] if args.articulated_reference else None,
                  clock=args.clock, motion_compensated=bool(args.motion_compensate or args.articulated_reference), max_dt_seconds=max(abs(p["dt"]) for p in pairs),
                  initial_geometry=dict(K=baseline[0].tolist(), D=baseline[1].tolist(),
                                        T_camera_lidar=baseline[2].tolist(), distortion_model=model),
                  sampled_timestamps=[p["ts"] for p in pairs], iterations=reports, held_out=final_comparison,
                  limitations=["Local refinement around seed; learned depth bias can mimic distortion.",
                               "Held-out depth agreement is not independent geometric ground truth.",
                               "Timed Livox returns use 2 ms pose bins; moving objects remain uncompensated." if args.livox_deskew else "Rigid-cloud compensation does not deskew individual returns.",
                               "k3/k4 (fisheye) and tangential/k3 (pinhole) remain fixed to seed.",
                               "Review overlays and check independent geometric measurements before deployment."])
    if args.comparison_window:
        from calibration.edges import compare_baseline
        start, seconds = args.comparison_window
        try:
            check, *_ = read_recording(args.recording, camera, lidar, start=start, seconds=seconds,
                frames=args.frames, clock=args.clock, tolerance=args.max_dt,
                motion_compensate=args.motion_compensate, map_body_frame=args.map_body_frame, articulated_reference=args.articulated_reference, deskew=args.livox_deskew, scan_latency=args.scan_arrival_latency, optical_frame=args.optical_frame, info_topic=args.info_topic)
            if any(p["image"].shape[:2] != (h,w) or p["lidar_frame"] != result["point_frame"]
                   or p["camera_frame"] != pairs[0]["camera_frame"] for p in check):
                raise ValueError("Comparison stream geometry differs from fitting window")
            k0, d0, t0 = baseline
            reference = dict(distortion_model=model, K=k0, D=d0, T_camera_lidar=t0)
            comparison = compare_baseline(check, reference, result)
        except ValueError as error:
            comparison = dict(status="insufficient_evidence", reason=str(error))
        result["comparison_window"] = dict(start=start, seconds=seconds, **comparison)
        if comparison["status"] != "improved":
            result["status"] = status = "rejected"
    (args.out / "calibration.json").write_text(json.dumps(result, indent=2) + "\n")
    overlays(pairs, K, D, T, model, args.out, "after")
    print(f"{status}: {args.out/'calibration.json'}", flush=True)
    return 0 if status == "candidate" else 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, FileExistsError) as error:
        print(f"calibrate: {error}", file=sys.stderr)
        sys.exit(2)
