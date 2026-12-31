# Camera calibration from MCAP and LiDAR

Run from the dtk checkout:

```sh
deno run -A main.js data calibrate recording.mcap front_camera \
  --fov 156 --lidar slam_body_points --out calibration_front
```

`--fov` initializes an equidistant lens from image dimensions, with centered principal
point and zero distortion, ignoring recorded CameraInfo. No ChArUco calibration is
required. Without it, supply `--initial` JSON or use CameraInfo from the recording.
A constant TF path to an explicitly optical camera frame supplies mounting geometry;
otherwise provide `--transform mounting.json` with `T_camera_lidar` (4x4 matrix,
metres, camera optical right/down/forward <- point-cloud frame).

`--inspect` validates decoding, synchronization, resolution and seed without inference.
`--fit-extrinsics` additionally refines mounting within local bounds. FOV is a rough
initial estimate, not a measurement: run multiple FOV seeds and check agreement.
`--iterations 2` re-renders perspective tiles and repeats inference after a fit.
Each run needs a new output directory. The source MCAP is never modified.

Supports raw/compressed images, continuous H.264/H.265 video, PointCloud2, CameraInfo
and TF encoded as DimOS LCM or ROS2 CDR. Video is decoded sequentially from the
beginning to preserve references; initial packets before the first decodable keyframe
are skipped. Sensor timestamps drive pairing; `--clock log` is an explicit alternative.
Default timestamp tolerance is 40 ms. Rigid-cloud motion compensation is opt-in; no per-point scan deskew is done.
Use slow/static scenes and correctly framed clouds; do not use world-frame points
with a fixed mounting transform.

Depth Anything V2 Small runs on five overlapping perspective views, with cached
inference and a recorded model revision. A robust inverse-range objective fits focal
length, principal point and the first two radial coefficients. Each view has its own
positive inverse-depth scale and offset. Higher-order coefficients remain fixed.
The fixed rectification within each optimization is an approximation; outer iterations
reduce it. Predictions on severely misrectified views can remain systematically biased.

Every fourth frame is held out. Its affine depth parameters are fitted on half its
points, and scored on the other half. Output `calibration.json` includes before/after
error, valid support, bounds/convergence warnings and a candidate/rejected status.
Before/after LiDAR overlays and inference-view images are saved alongside it.
Exit code 2 indicates rejected calibration or invalid input. A candidate is not an
independently verified geometric calibration: learned depth bias can imitate lens
distortion, and unobserved parts of the lens remain unconstrained. Inspect overlays,
compare multiple seeds and validate against independent geometry before deployment.

Development checks:

```sh
PYTHONPATH=tools python -m pytest tools/calibration/test_calibration.py -q
deno check main.js
```

## Automated seed checks and independent validation

Use `--fovs 140,156,172` instead of `--fov` to run independent initializations.
Each run is saved separately, with a parent `multistart.json` recording failures
and pairwise projection disagreement. The necessary repeatability criterion is
95th-percentile disagreement <=5 native-image pixels, with >=95% shared support.
It is deliberately stricter than accepting similar learned-depth scores. Passing
this check still produces `unvalidated`, never `accepted`.

Fisheye models with k3=k4=0 now enforce a radial derivative >=0.06 through 100
 degrees off-axis inside the parameterization. Models with fixed nonzero higher
terms are checked and rejected if folding occurs. A nuisance-projected Jacobian
check rejects weakly observable geometry (smallest/largest singular ratio <0.001).
Per-frame `motion.json` estimates pixel displacement from synchronization mismatch
and recorded TF motion. Missing motion coverage or a 95th-percentile estimate >5
pixels rejects the fit. This is a diagnostic estimate, not scan deskew or a proof
that motion effects are absent.

The independent diagnostic can be run from the checkout:

```sh
PYTHONPATH=tools python -m calibration.edges recording.mcap front_camera \
  run/seed_0_140/calibration.json run/seed_2_172/calibration.json \
  --start 30 --seconds 30 --out independent_edges
```

It extracts LiDAR range discontinuities without neural depth, projects them onto
image edges, and compares distance against four shifted controls. It writes raw
frame scores, peripheral coverage, and overlays. Provisional necessary diagnostic
thresholds are median distance <=5px, >=10 of40 spatial cells and >=30 peripheral
points. Texture can create false correspondences: these metrics cannot by
themselves certify calibration. Use a separate time window that has not been used
to choose initialization, optimizer settings, or fit parameters. If it informs
further tuning, it becomes development data and a fresh final test set is needed.

Every saved calibration explicitly has `accepted: false` until independent
geometric accuracy is established. Current M20 results are development results,
not deployable calibration. No old ChArUco parameters were used for these fits.

For moving rigs, `--motion-compensate` interpolates the unique moving TF ancestor
and transforms each complete cloud to the image timestamp. It refuses extrapolation,
pose gaps >0.25s, and ambiguous moving ancestors. This does not deskew individual
returns or correct independently moving objects. Verify TF clock and cloud frame
semantics before use. Range jumps are computed relative to the cloud-frame
origin at the scan timestamp. For scans already merged into a robot body frame,
this is a proxy for the physical emitter position. A fused cloud can contain
returns from several distinct origins, which can make occlusion edges ambiguous.

`--rectify-fov 156` fixes the perspective/depth bank for all initializations. This
is an experimental control for seed-dependent neural predictions, not a claim
that 156 degrees is the true calibration. It requires one outer iteration.

The two-coefficient fisheye constraint now uses positive exponential slack above
the exact lower bound on k2. This retains a nonzero gradient where hard clipping
previously flattened an optimizer direction. The k2 search coordinate is latent;
it is not an additive physical-coefficient increment. Approaching the constraint
still requires independent validation and is reported explicitly.


## Static map recordings

For recordings with one world-frame map and time-varying localization TF, use
`--lidar loaded_map --map-body-frame base_link`. This explicitly transforms the
map into the chosen body frame at each image sensor timestamp, then uses the
constant optical-camera mounting transform. It requires exactly one map message,
a connected TF tree, unique parents and bounded interpolation of every moving edge.
Missing poses, extrapolation, conflicting duplicate timestamps and gaps >0.25 s
fail rather than silently reusing the map at an unrelated timestamp.

Map points are voxel sampled at 5 cm and cropped to 0.5–40 m around the body.
Saved results include the point frame and per-image map transforms. The map timestamp
is not treated as a synchronized scan timestamp. Do not combine this option with
`--motion-compensate`. The edge diagnostic accepts the same map option.

This mode is experimental: accumulated maps can contain stale surfaces, occluded
points and localization errors. Map-mode fits are rejected for deployment until
localization and geometric accuracy have independent evidence; fitting a map does
not itself validate either. A map built using inaccurate poses can bias intrinsics.


## Motion-based geometric cross-check (experimental)

`PYTHONPATH=tools python -m calibration.motion_fit recording.mcap front_camera
--start 5 --seconds 40 --frames 48 --out motion_check` tracks mutual SIFT matches
and fits spherical epipolar constraints using recorded camera motion. This diagnostic decodes images independently of point clouds and uses
M20's `map <- base_link` odometry path. It needs camera and TF streams; global
map-localization coverage is not required. Global map-localization corrections are excluded from relative motion.
Training and held-out pairs share no images. All FOV initializations search the
same physical parameter domain; a seed-dependent domain can give misleading
repeatability results. Pixel-space Sampson normalization prevents the objective
from rewarding focal-length changes that merely shrink angular residuals.

This is an additional diagnostic, not a replacement for independent geometric
measurements. Incorrect mounting, synchronization, odometry, rolling shutter and
moving objects can bias the result. Outputs always retain `accepted: false`.

Fisheye inversion now stays on the invertible radial branch connected to the
optical axis. Pixels outside that branch are marked unsupported, and optimization
penalizes their domain excess. Projection comparisons include inverse support;
a finite numerical direction from an invalid inverse is not valid coverage.

The motion diagnostic's `--fit-clock-offset` jointly estimates a constant camera
stamp offset within ±0.5 s against continuous odometry. Its sign is explicit:
evaluate the pose at `camera_timestamp + clock_offset_seconds`. This is a diagnostic
parameter, not a correction silently applied to other commands. A constant offset
does not model rolling shutter, changing decode latency or per-point scan time.


Multi-start depth runs now automatically enable `--common-domain`: every FOV
initialization shares the same physical focal/principal-point/radial search bounds.
FOV starts must be between 90 and 210 degrees, with one outer iteration. Standalone
local refinement retains the original seed-relative domain unless explicitly opted
in. An out-of-domain seed is rejected rather than silently clipped. This removes
one artificial source of disagreement; it does not remove learned-depth bias.

When both candidates contain mounting transforms, seed comparison also projects
the same rig-frame points at 1, 3 and 10 metres. The full-rig comparison must pass
in addition to intrinsic-ray agreement. This prevents identical intrinsics from
hiding inconsistent translations or rotations in `--fit-extrinsics` runs.

Use `dtk data calibrate recording.mcap front_camera --auto --start 2 --seconds 54 --frames 40 --out front_auto` for automated fisheye fitting and independent edge diagnostics. Repeat with the rear stream and a separate output directory. The first half supplies depth fits initialized at 140 and 172 degrees with fixed 156-degree rectification. The second half supplies LiDAR range boundaries and image edges. Live scans use rigid motion compensation. The report counts frames with median distance at most 5 pixels, at least 10 occupied cells and 30 peripheral points, beating all four shifted controls. A majority must pass for every seed. These checks can reject candidates. Metric calibration acceptance still requires independent geometric verification.

Add `--depth-convergence` to compare fits on the first third, first two thirds and full fitting window. Each prefix reuses exactly the earlier depth observations and starts from the same initial geometry. Allow enough frames for each prefix to include at least four usable training frames and one held-out frame. The per-iteration report records the projection change between successive prefixes. Failure of the final stability check rejects the fit. Stability within one window alone cannot establish calibration accuracy.

Auto mode now checks both successive cumulative fits for each seed and defaults to 40 sampled frames. Use `--spatial-sampling` to test balancing LiDAR samples across an 8 by 8 grid within each perspective tile.

When independent training landmarks are available, pass `--landmarks training.json`. The JSON object contains camera (resolved stream name), point_frame (LiDAR coordinates), width, height, xyz_m (N by 3 metres) and uv_px (N by 2 native image pixels), in matching row order. Capture stationary synchronized observations of individually identifiable corners visible in both sensors, spread across the center, all quadrants, outer field and multiple distances. Measure at least 12 training matches per camera. Reserve separate captures and landmarks for final evaluation. Training landmarks refine each depth prefix and seed; their training errors cannot validate the result.

For automatic image measurements, use `--tag-survey survey.json` in place of `--landmarks`. Supply the camera name, point_frame, native width and height, and a captures array. Each capture has an image path relative to the JSON and a corners_m object mapping each printed AprilTag 36h11 ID to its four measured XYZ points in metres in that capture's point frame. Order the corners top-left, top-right, bottom-right, bottom-left in the marker's canonical printed orientation. Keep the rig and target stationary during each measurement, use original unrectified images, and collect positions across the field and at different ranges. Reserve separate positions for validation. The command saves detected_landmarks.json and refuses ambiguous marker IDs or fewer than 12 matched corners.

Freeze the candidate before inspecting independent target captures. Run `dtk data calibrate verify-landmarks calibration.json heldout-survey.json --survey --out geometry-check.json`. Omit `--survey` for manually measured XYZ/UV JSON. Each region (center and periphery) requires at least 12 measured corners, invertible projections, and 90th-percentile error at most 5 native pixels. Exit code 2 indicates a failed check. The verifier removes duplicate XYZ/UV pairs and requires 12 distinct native pixel locations in each region. Include one sensor timestamp per match in `timestamps` to reject reuse of recorded fitting or comparison exposures. A null overlap count means timestamps were unavailable. Older outputs may lack timestamps for unscored frames. Reserve independent scenes because timestamp checks alone cannot establish independence. New fit files include the starting geometry so the verifier can report baseline and fitted errors on identical valid observations, plus failure and shared point counts. This check complements temporal and seed stability.

Auto mode also compares each fitted projection with its own starting projection on the second half of the requested window. For a CameraInfo-initialized run use `--comparison-window START SECONDS` to specify a disjoint interval. The comparison scores identical LiDAR returns visible to both models. It requires at least six scoreable frames, a lower median frame distance, and improvement on a majority of scored frames. A relative gain alone can still leave large alignment errors. A strict majority of all sampled comparison frames must also have median error at most 5 native pixels, occupy at least 10 of 40 cells, include at least 30 peripheral returns and beat all four shifted controls. Frames lacking 20 shared returns count against this majority. Inspect `relative_improvement`, `absolute_check_passed`, `failed_frames`, `unscored_frames` and the per-frame center and peripheral results. A pass is supporting evidence only. A separate geometric test on frozen parameters remains necessary.

The experimental `--boundary-contrast` option adjusts focal scale and principal point after the depth fit. Use it with `--auto` or an explicit `--comparison-window`. Only fitting frames enter refinement. Each frame receives equal weight, dense cells share a capped weight, and image edges are compared with four locally shifted projections from coarse to fine scales. The independent comparison retains its fixed 30-pixel offsets. The correction is limited to 9% focal scale and 72 pixels of center displacement per axis at a 1080-pixel short dimension. A solution at a bound is rejected. The method can drift toward clutter in dark or sparsely observed scenes. It remains opt-in because it worsened both M20 rear trials.

For pinhole recordings, --native-depth infers depth once per native camera image and refines the calibration against synchronized LiDAR. Tested experimentally with injected focal, principal point, and radial distortion errors. Fisheye recordings still require perspective tiles.

### Articulated R1 head and timed Livox returns

Use the recorded optical camera frame and a continuous reference shared by the camera and scanner. For the October R1 controller recording:

```sh
dtk data calibrate controller_1792018874.mcap /head_left_color --lidar /lidar_raw \
  --articulated-reference odom --livox-deskew --native-depth \
  --start 20 --seconds 10 --frames 24 --comparison-window 32 10 --out left_calibration
```

For an experimental fit that starts without recorded intrinsics, use the installed command below. Repeat with `/head_right_color` and a separate output directory.

```sh
dtk data calibrate controller_1792018874.mcap /head_left_color --lidar /lidar_raw \
  --articulated-reference odom --livox-deskew --native-depth --auto \
  --start 20 --seconds 10 --frames 24 --comparison-window 32 10 \
  --line-boundaries --out left_auto
```

With `--native-depth`, an explicit FOV specifies a zero-distortion OpenCV pinhole model. Automatic starts default to 80 and 100 degrees. Set `--fovs` to change them within the shared 30–150 degree search range. Each run selects training returns using the narrowest start, then fits focal lengths, center and two radial coefficients. The shared projection used for sampling can exclude outer returns, so check the reported peripheral coverage and independent errors. A two-coefficient pinhole fit may be inadequate for wide lenses. For a recorded rational lens, use the single-camera command above and consider `--reduce-rational` only for a near-cancelling root pair.

An explicit `--comparison-window` with `--auto` uses the full requested training interval and the supplied disjoint interval for both paired and standalone edge checks. Otherwise the requested interval is split in half. Both checks use the same articulated alignment and timing options. Paired counts use only returns visible in both projections. Standalone counts use every visible candidate boundary. Neither count establishes measured accuracy on its own.

Deskew reads the named uint32 offset_time field in nanoseconds. It selects individual returns within --max-dt of exposure across overlapping scans and evaluates the recorded LiDAR pose in 2 ms bins. The head pose is evaluated at exposure time. Each bin represents at most 1 ms of timing approximation. The output records per-exposure transforms and treats the point frame as the camera optical frame after alignment. The identity mounting matrix in this representation is not a static physical head-to-LiDAR mounting.

For a legacy uptime-clock recording, use --scan-arrival-latency only when its arrival-to-scan-end delay is known or explicitly estimated. The earlier stereo workflow used 0.05 s. Override header aliases with --optical-frame camera_head_left_link and select --info-topic /head_left_info if CameraInfo has no frame ID. Check the corresponding right-eye names separately. Bias in the latency estimate and moving scene objects can still bias the result.

For older R1 Pro recordings containing left head images, recorded stereo depth, raw Livox offsets and robot TF, use `dtk data calibrate r1-stereo recording.mcap --frames 45 --output result.yaml`. This is the DimOS R1 stereo/LiDAR estimator, adapted from the R1 head-calibration implementation. It jointly fits a camera mounting correction and four pinhole intrinsics with recorded distortion fixed. It reports held-out edge distance and stereo depth error. The reader expects unprefixed CDR topics and the legacy Livox uptime clock. The default scan-end latency assumption is 50 ms. A candidate must pass a 5 px held-out edge check without worsening median stereo depth error. Independent recordings still need to verify transfer before deployment.

For a shared left-head calibration, repeat `--also-fit another.mcap` for additional training patrols and `--verify-on heldout.mcap` for whole patrols reserved for verification. The tool checks the nominal camera and mounting match, freezes the parameters after training, and rejects the candidate if any verification patrol misses the edge or stereo-depth check. Use separate recording sessions from the same physical rig; filenames alone cannot detect copied excerpts.

For a rigid multi-camera rig with overlapping fields of view, try `--motion-compensate --reference-camera /realsense/infrared_left/compressed --reference-info /realsense/infrared_left/camera_info` on a fit to the color camera. This experimental mode uses the auxiliary camera's existing calibration, recorded TF, time-matched natural image features, and local planes from measured LiDAR returns to generate training correspondences. It assumes a static scene, up to 10 ms between camera timestamps, and supports Image and CompressedImage target streams. Accuracy depends on the auxiliary calibration, mounting geometry, feature coverage and surface associations. The lidar-landmarks subcommand can export the same observations for inspection. Use separate time windows for evaluation.

### Checking whether the lens fit is underconstrained

Use `--radial-only` when the principal point, pixel aspect ratio, higher lens coefficients and mounting transform are independently known or deliberately held fixed for a diagnostic. This fits a single focal multiplier and the first radial coefficient. For example, append `--radial-only --depth-convergence` to the R1 command above or `--radial-only` to the M20 automatic workflow. A centered FOV seed assumes square pixels and zero higher distortion. An incorrect assumption can bias all three cumulative fits. Keep the independent validation window separate.

The optional `--reduce-rational` removes a single near-cancelling numerator and denominator root pair from an eight-coefficient camera model. Use only when that pair is a known artifact of the stored fit. The output records both coefficient sets and root positions.

In convergence reports, `supported_drift` measures only rays that invert and project inside both images. Read the peripheral and overall support fractions alongside those values. The original full-grid numbers include clamped rays and remain conservative rejection checks. A model covering less than 95% of the test grid fails even if the valid portion is perfectly repeatable.

### Reviewing synchronized training data

To inspect the fitting observations for a 50-second M20 automatic run, export its 25-second training half. Use the same sampling, time and motion settings as the fit.

```sh
dtk data calibrate patrol.mcap front_camera --lidar slam_body_points \
  --start 2 --seconds 25 --frames 40 --motion-compensate --fov 156 \
  --inspect --export-training-pairs front_pairs
```

The new directory contains native PNG images, corresponding XYZ arrays in metres, and a JSON manifest with exposure timestamps and the point frame. Every fourth pair is omitted because it is reserved for depth validation. These are raw observations. Pixel-to-point associations must be established independently. For natural landmarks supply matched `xyz_m`, `uv_px` and `timestamps` arrays with one exact manifest timestamp per point to `--landmarks`. For existing surveyed markers, fill in `corners_m` in the exported manifest and pass it to `--tag-survey`. Keep the timestamps so cumulative fits can exclude future measurements. Reserve separate scenes and observations for final verification.

### Straight lines and LiDAR foreground edges

For native images of buildings or other rigid scenes with long straight edges and approximately square pixels, add `--line-boundaries` to an automatic fit or specify a disjoint `--comparison-window`. The option runs after the depth fit and uses only its training frames. It fits focal lengths, center and two radial coefficients while keeping the current mount fixed. It favors similar focal lengths in pixels. Avoid it for anamorphic images, nonuniform resizing or scenes dominated by natural curves.

The method splits long contours at sharp turns. Rays through an ideal straight line lie in a plane through the optical center. The optimizer measures how far each contour moves in native pixels when projected onto this plane. LiDAR foreground edges supply an additional distance to nearby image boundaries at three scales. Inspect `iterations[].line_boundaries` for contour counts, usable fraction, optimizer status and warnings. A low training line error can coexist with incorrect focal length or mount. The cumulative, seed and independent alignment checks still apply.

For the M20 development recording, run once per camera with a fresh output directory.

```sh
dtk data calibrate m20_1122_patrol_49min_depth_60s.mcap front_camera \
  --lidar slam_body_points --auto --line-boundaries --spatial-sampling \
  --start 2 --seconds 50 --frames 40 --points-per-tile 250 --max-nfev 200 \
  --revision 5426e4f0f36572d16453bbda7a8389317b1bef99 --out lines_front
```

For the R1 controller recording, append `--reduce-rational --depth-convergence --line-boundaries` to the timed Livox example above. The rational reduction is specific to the near-cancelling root pair in that recording. Neither example constitutes a verified calibration.

The geometric refinement can use a synchronized training image even when the paired scan is too sparse for a depth tile. Each cumulative fit still excludes every fourth frame and every frame beyond its cutoff. Compare `training_frames` (depth), `geometry_training_pairs` (available pairs), `pairs_without_depth_tiles` (zero-based indices) and `line_boundaries.boundary_frames` (usable foreground boundaries). If an initialization cannot produce parameters, check `runs[].error` and the corresponding seed log in the output directory.

### Check a comparison window before fitting

The paired boundary test can fail even with perfect intrinsics when too few LiDAR returns are visible in the starting model. Use the same stream, transform, clock, motion correction, seed, sampling and window as the planned comparison. For the second half of the 2–52 s M20 example, run

```sh
dtk data calibrate m20_1122_patrol_49min_depth_60s.mcap front_camera \
  --lidar slam_body_points --motion-compensate --fovs 140,172 \
  --start 27 --seconds 25 --frames 40 --check-coverage support.json
```

This reads synchronized observations without neural inference. The paired test uses only returns visible in both models. A frame with fewer than 30 visible boundary returns in the baseline cannot supply 30 peripheral matches under any fitted model. Exit 2 indicates an impossible comparison for at least one starting model or an input error. Exit 0 means the count alone does not rule out success. The JSON lists the upper bound for passing frames and the baseline spread separately. Peripheral membership and grid occupancy can change with the fitted model.

Use a short development capture to check the foreground layout before surveying or recording reserved scenes. Each baseline's `outer_quadrants` lists median projected returns and depth boundaries per frame, with counts of frames lacking each. The outer region starts beyond 65% of either image half-extent and excludes the 40-pixel projection margin. The command counts each point once in its image quadrant. Counts are geometric projections, so the camera may not see a return hidden by a nearer surface.

- When returns are missing, check the shared sensor field of view, transform and sensor timing.
- When returns are plentiful but depth boundaries are missing, introduce foreground silhouettes against more distant surfaces. Check that the floor does not fill the gap behind a low target. Include edges in several orientations so shifts along either image axis can be detected.
- When the displayed spread is adequate, proceed to fitting and independent checks. Neither quadrant counts nor baseline spread certify a calibration.

In this M20 front development window the 140° baseline allows at most 14 passing frames out of 32. At least 17 are required. For acquisition, include stationary foreground objects with distinct depth jumps against a farther background, at the center and toward every side. Vary the ranges and viewing directions. Reserve separate scenes for verification and record synchronized native images, point clouds, transforms and timestamps. Check the new recording before fitting. Keep the original baseline and thresholds for comparisons.

For automatic fisheye fits, `--line-boundaries` uses a shared search range across starts. The optimizer begins at the depth estimate. The second radial coordinate measures distance above the minimum coefficient that keeps the lens monotonic through 100 degrees off axis. A depth estimate outside this search domain is reported as an error. The `line_boundaries.common_domain` field identifies these runs. Agreement across starts alone cannot establish geometric accuracy.

### Interpreting projection stability

Each comparison samples a 51 by 31 native pixel grid from 5% to 95% of the image dimensions, then repeats the projection with the two calibrations exchanged. A wider lens can see rays that a narrower lens cannot. The summary reports the larger directional error and lower directional support. See `forward` and `reverse` for the individual results. Each direction requires at least 95% valid shared rays and at most 5 pixels of 95th-percentile drift on both the original grid and the supported subset. When both mounts are present the same checks also apply at 1, 3 and 10 metres. The supported center and peripheral statistics exclude invalid inversions. Historical one-way reports can overstate coverage. Recompute them from saved calibration JSON files before comparison.

### Reserve a final evaluation for an automatic run

Use `--auto --final-plan plan.json` only with new recordings and independent measurements. Keep every recording previously inspected for tuning in development. The operator must verify that the scenes are new, the rig is unchanged, and the correspondences were identified independently of any candidate projection. File and timestamp checks cannot prove those facts. If the results inform a change, reserve new scenes before evaluating the next version.

Prepare a plan with file paths relative to the plan file. Choose the first FOV as the deployment candidate before running. Every starting model must pass every scene.

```json
{
  "independent_scenes": true,
  "independent_measurements": true,
  "scenes": [
    {
      "id": "stationary-foreground",
      "recording": "reserved.mcap",
      "measurements": "reserved-survey.json",
      "survey": true,
      "start": 2,
      "seconds": 25,
      "frames": 40
    }
  ]
}
```

For example, with new development and final recordings on the same rig, run

```sh
dtk data calibrate development.mcap front_camera --lidar slam_body_points \
  --auto --fovs 140,172 --line-boundaries --spatial-sampling \
  --start 2 --seconds 50 --frames 40 --final-plan plan.json --out evaluated_front
```

Repeat for each camera with its own measurements and output directory. Reserve different scenes with stationary depth discontinuities near each side and in the center. Include several ranges, unrectified native images, synchronized scans, sensor timestamps and complete TF. Use the same topic names, frame IDs and acquisition settings as in development. Keep the sampling windows disjoint even after timestamp matching. For each scene provide at least 12 distinct measured native pixels in each of the center and outer regions, with at least 12 valid paired projections per region.

With `survey: true`, use the tag survey format above. Each capture must specify the exact sampled exposure `timestamp` and measured `corners_m`. The verifier detects corners directly in the reserved MCAP images. Any external image field is ignored. Alternatively omit `survey` and provide independently matched `xyz_m`, `uv_px`, and `timestamps` arrays in the landmark format. All timestamps must match sampled frames in the reserved scene. Record the timestamps during acquisition or prepare the measurements separately from fitting. For articulated alignment, the point frame is the aligned optical frame at exposure time.

The tool skips reserved data if development checks fail. Otherwise it writes `final/protocol.json` before opening the reserved scenes. This records the thresholds, models, selected index, sampling plan, software hashes and development recording digest. It rejects identical recordings and overlapping sampled time intervals. Each model needs valid measured projections with p90 error at most 5 px in both regions, paired improvement over its FOV baseline, and both paired and standalone boundary checks passing a strict majority of frames. The boundary criteria remain 5 px median, 30 peripheral returns, 10 occupied cells and a better median than all four 30 px shifts.

Inspect `final/evaluation.json`, the per-scene measurements, and the selected model's before/after overlays and five perspective views. Only a passing run writes `final/calibration.json` and exits 0. The individual seed files retain their development status. A protocol hash supports later comparison. Store it with the artifacts to audit changes. The current M20 and R1 development results do not qualify for deployment.

### Diagnose failed alignment checks

In `comparison_window.paired_regions`, both projections use the same returns and the same regional assignment. The baseline determines whether a return is peripheral. A fitted projection crossing the regional boundary stays in its original group. Regional distances are medians of the per-frame medians over frames containing that region. Failed point counts are totals above 5 px. The frame-level `candidate` fields still measure coverage in the candidate image and determine acceptance.

`failure_counts.by_reason` counts all failed checks, so a frame may appear under multiple reasons. `only_reason` counts frames failing a single check. `median` means the median distance exceeded 5 px, `grid` means fewer than 10 occupied cells, `periphery` means fewer than 30 outer returns, and `controls` means a shifted projection did at least as well. `unscored` counts sampled frames without enough usable returns. They count as failed frames in the majority check.

### Identify survey exposures by stationary interval

With `--tag-survey` or a reserved scene's `"survey": true`, a survey may provide `placements` in place of `captures`. This lets the operator log stationary intervals without opening reserved images or finding exact exposure timestamps. Specify ordered, disjoint intervals as `start` and `seconds` in seconds from the MCAP start on the log clock. Hold the rig and all surveyed targets still for the entire interval, including a margin for message arrival latency. The tool selects the first eligible exposure in each half-open interval and saves its actual sensor timestamp. Training excludes every fourth sample. The detection step reads the decoded MCAP pixels. If a placement has no eligible exposure, check the interval, sampling rate and sensor synchronization.

For individual measurements, supply `corners_m` per placement as in the capture format. Alternatively use a rigid board. Add a top-level `layout` with `anchors_m` mapping at least four distinct labels to board-local XYZ positions and `corners_m` mapping each tag ID to its four board-local XYZ corners in canonical order. Use metres. Each placement then supplies `anchors_m` with the same labels measured independently in the point frame. The tool estimates a rigid transform without changing scale. It rejects collinear layouts or any anchor residual above 3 mm. This checks internal consistency only. An incorrect survey reference or tag position can still bias all projected points.

For training only, add `--inspect --tag-survey training.json --out survey_check` to the single-seed command with the same training interval, sampling and alignment settings as the intended fit. Inspect `survey_exposures/survey.json`, the decoded PNGs and `detected_landmarks.json`. Keep verification scenes reserved for the automatic frozen evaluation.

For two-coefficient fisheye refinement, the optimizer measures the second radial coefficient relative to its minimum value for an invertible lens. This allows optimization to move away from the limit even when the depth or line estimate lands directly on it. Multi-start landmark fits use the same focal length, principal point and radial search limits for every start. Each prefix records the number of distinct landmark matches, training error, and indices of any active bounds in `diagnostics.landmark_refinement`. Indices 0–5 denote log focal lengths, normalized principal point coordinates, first radial coefficient and second coefficient relative to the limit. Optional mount rotation and translation occupy indices 6–11. A fit that ends on an active landmark bound is rejected. Low training error cannot override a failed depth, timing or independent geometry check.

### Reproducing a multistart comparison

Use the same decoder and computer vision environment across runs. Even a change in OpenCV can change the pixels in a perspective view. The output records `runtime_versions` for Python, NumPy, SciPy, OpenCV, PyTorch and Transformers, plus the selected depth model, revision and device in `depth_model`. These are the versions running the command. A prediction retrieved from the cache may have been computed earlier.

Each iteration stores `evidence_sha256` over synchronized timestamps and offsets, decoded images, aligned cloud data, available scan geometry, sampled points and normalized depth arrays. Perspective observations also include their mask, rotation, focal length and rectification parameters. This checks the inputs to the depth fit. It does not certify external survey accuracy or scene independence. Automatic runs report `identical_depth_evidence` and require the same observations across all starts before frozen evaluation. If hashes differ, check that the source file, selected sensor topics, sampling and rectification settings are unchanged, then run all starts together with the same software environment and model revision.

### Keep line refinement observations fixed across starts

With `--auto --line-boundaries`, add `--fixed-line-sampling` to select LiDAR boundaries and compute the spatial weights with the shared depth sampling lens. Fisheye fits use the common perspective bank's `--rectify-fov`. Native pinhole fits use the shared native sampling FOV. Each optimizer starts from its own depth estimate, including any fitted mount correction. Selection uses the original mount, while the residual projects each selected return with the fitted mount. These settings affect training only. Every fourth pair remains excluded from refinement.

The iteration report includes `line_boundaries.boundary_returns`, `fixed_sampling` and `selection_sha256`. The hash covers selected 3D returns, training frame indices, weights and sampled image contours. `multistart.json` compares the hashes for every cumulative interval in `identical_line_selections`. A mismatch rejects the run before reserved evaluation. This option remains experimental. Sharing the observations can reduce disagreement between starts while leaving large errors or instability as frames accumulate. A sampling lens that misses relevant parts of the field can also make the result worse.
