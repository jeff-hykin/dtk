// Every sub-tool dtk knows about. Nothing here is downloaded until it is run.
//
// kind: "deno"   — a self-contained deno script, fetched into the cache and run
// kind: "python" — run through `uv run`, with the project resolved by python.js
// kind: "binary" — a precompiled executable pulled from a github release
// kind: "flake"  — a nix flake built by nix; `dtk <name> <command> args` runs <command> from it
//
// A python tool says what it imports rather than where it lives:
// `needsDimosModule` is the module path that decides which dimos checkout can
// host it, and `withPackages` are the pypi packages uv should add on top.
//
// `formats` says which recording formats the tool accepts, and is what `dtk data`
// checks before handing a file over.

import recording2simFiles from "./tools/recording2sim/files.json" with { type: "json" }

const denoRecordingPermissions = [
    "--allow-read",
    "--allow-write",
    "--allow-net",
    "--allow-env",
    "--allow-ffi",
    "--unstable-ffi",
]

export const tools = [
    {
        name: "net_log",
        kind: "deno",
        description: "Record link, socket and system state to JSONL (used by `dtk net`)",
        entry: "tools/net_log.js",
        permissions: ["--allow-all"],
    },
    {
        name: "db_summary",
        kind: "deno",
        description: "Summarize what is inside a memory2 .db or an .mcap",
        entry: "tools/db_summary.js",
        formats: ["db", "mcap"],
        permissions: denoRecordingPermissions,
    },
    {
        name: "db_tree",
        kind: "deno",
        description: "Print the tf frame tree of a memory2 .db",
        entry: "tools/db_tree.js",
        formats: ["db"],
        permissions: ["--allow-read", "--allow-env", "--allow-ffi", "--unstable-ffi"],
    },
    {
        name: "tf_check",
        kind: "deno",
        description: "Report every defect in a recording's tf tree",
        entry: "tools/tf_check.js",
        formats: ["db", "mcap"],
        permissions: denoRecordingPermissions,
    },
    {
        name: "db_tf_rename",
        kind: "deno",
        description: "Rename tf frames inside a memory2 .db, in place",
        entry: "tools/db_tf_rename.js",
        formats: ["db"],
        permissions: denoRecordingPermissions,
    },
    {
        name: "db_tf_add",
        kind: "deno",
        description: "Add tf edges to a memory2 .db, in place",
        entry: "tools/db_tf_add.js",
        formats: ["db"],
        permissions: denoRecordingPermissions,
    },
    {
        name: "db_tf_reroot",
        kind: "deno",
        description: "Make the lidar the odometry child (odom -> lidar -> base_link) in a memory2 .db, in place",
        entry: "tools/db_tf_reroot.js",
        formats: ["db"],
        permissions: denoRecordingPermissions,
    },
    {
        name: "db_cp",
        kind: "deno",
        description: "Copy one stream from one memory2 .db into another",
        entry: "tools/db_cp.js",
        formats: ["db"],
        permissions: denoRecordingPermissions,
    },
    {
        name: "db_rename",
        kind: "deno",
        description: "Rename a stream in a memory2 .db, in place",
        entry: "tools/db_rename.js",
        formats: ["db"],
        permissions: denoRecordingPermissions,
    },
    {
        name: "db_frame_rename",
        kind: "deno",
        description: "Rename header.frame_id / child_frame_id in one stream of a memory2 .db, in place",
        entry: "tools/db_frame_rename.js",
        formats: ["db"],
        permissions: denoRecordingPermissions,
    },
    {
        name: "db_delete",
        kind: "deno",
        description: "Drop a stream from a memory2 .db",
        entry: "tools/db_delete.js",
        formats: ["db"],
        // df: free space for the VACUUM copy
        permissions: [...denoRecordingPermissions, "--allow-run=df"],
    },
    {
        name: "urdf_edit",
        kind: "deno",
        description: "View and edit URDF frames in the browser",
        entry: "tools/urdf_edit.js",
        extraFiles: [
            "tools/urdf_edit_files/index.html",
            "tools/urdf_edit_files/app.js",
            "tools/urdf_edit_files/controls.js",
            "tools/urdf_edit_files/editor.js",
            "tools/urdf_edit_files/frames.js",
            "tools/urdf_edit_files/icon.svg",
            "tools/urdf_edit_files/theme.css",
            "tools/urdf_edit_files/urdf-model.js",
            "tools/urdf_edit_files/viewer.js",
        ],
        // --allow-write because Save puts the edited URDF on disk
        permissions: ["--allow-read", "--allow-write", "--allow-net", "--allow-run", "--allow-env"],
    },
    {
        name: "heatmap",
        kind: "deno",
        description: "Top-down density heatmap of a recording, with the odometry path over it",
        entry: "tools/heatmap.js",
        formats: ["db", "mcap"],
        permissions: denoRecordingPermissions,
    },
    {
        name: "to_video",
        kind: "deno",
        description: "Turn an image or video stream in a memory2 .db or an .mcap into an mp4 (h264/h265/av1 copied, not re-encoded)",
        entry: "tools/to_video.js",
        formats: ["db", "mcap"],
        permissions: [...denoRecordingPermissions, "--allow-run"],
    },
    {
        name: "detect_flicker",
        kind: "deno",
        description: "Find flicker in a video: a patch that changes for a few frames and changes back",
        entry: "tools/detect_flicker.js",
        permissions: ["--allow-read", "--allow-write", "--allow-run", "--allow-env", "--allow-net"],
    },
    {
        name: "markup_image",
        kind: "deno",
        description: "Draw boxes, labels, points, circles, arrows or an SVG over an image (SVG units = image pixels); concat or grid images; batch many in one process",
        entry: "tools/markup_image.js",
        permissions: ["--allow-read", "--allow-write", "--allow-net", "--allow-env", "--allow-ffi", "--unstable-ffi"],
    },
    {
        name: "db_to_mcap",
        kind: "python",
        description: "Convert a memory2 .db recording into a ROS 2 .mcap (needs a dimos checkout and uv)",
        entry: "tools/db_to_mcap.py",
        formats: ["db"],
        needsDimosModule: ["dimos/memory/store/sqlite.py", "dimos/memory2/store/sqlite.py"],
        withPackages: ["mcap", "rosbags"],
    },
    {
        name: "mcap_to_db",
        kind: "deno",
        description: "Copy ROS 2 topics out of an .mcap into a memory2 .db, re-encoded as LCM",
        entry: "tools/mcap_to_db.js",
        extraFiles: ["tools/image_recode/recode.js", "tools/image_recode/worker.js", "tools/image_recode/lz4_frame.js"],
        formats: ["mcap"],
        permissions: denoRecordingPermissions,
    },
    {
        name: "db_recode",
        kind: "deno",
        description: "Copy a memory2 .db with its image streams re-encoded (--encode STREAM=keep|raw|jpeg[:Q])",
        entry: "tools/db_recode.js",
        extraFiles: ["tools/image_recode/recode.js", "tools/image_recode/worker.js", "tools/image_recode/lz4_frame.js"],
        formats: ["db"],
        permissions: denoRecordingPermissions,
    },
    {
        name: "mcap_recode",
        kind: "deno",
        description: "Copy an .mcap with its image topics re-encoded (--encode TOPIC=keep|raw|jpeg[:Q])",
        entry: "tools/mcap_recode.js",
        extraFiles: ["tools/image_recode/recode.js", "tools/image_recode/worker.js", "tools/image_recode/lz4_frame.js"],
        formats: ["mcap"],
        permissions: denoRecordingPermissions,
    },
    {
        name: "db_to_rrd",
        kind: "deno",
        description: "Convert a memory2 .db recording into a rerun .rrd",
        entry: "tools/db_to_rrd.js",
        extraFiles: ["tools/image_recode/lz4_frame.js"],
        formats: ["db"],
        permissions: [...denoRecordingPermissions, "--allow-run"],
    },
    {
        name: "r2s",
        kind: "python",
        description:
            "Run a recording2sim script (recording -> USD sim scene): `dtk r2s <group>/<script> [args]`, `dtk r2s --list` (needs a dimos checkout whose .venv has pxr, trimesh and mujoco)",
        entry: "tools/recording2sim/r2s.py",
        // every script and the files they read; `python3 tools/recording2sim/r2s.py --manifest > tools/recording2sim/files.json` after adding one
        extraFiles: recording2simFiles,
        // the scripts import dimos.packages.sim2 (traffic, camera, view_sensor)
        needsDimosModule: "dimos/packages/sim2/traffic/map.py",
        needsVenvPackages: ["pxr", "trimesh", "mujoco"],
    },
    {
        name: "urdf_to_usd",
        kind: "python",
        description:
            "Turn URDFs/xacros (or a dimos RobotModel call) into dimos skeleton USDs: links, UsdPhysics joints with limits and speed limits, PhysX mimic joints, and every mesh once in a shared meshes.usdc (needs a dimos checkout)",
        entry: "tools/urdf_to_usd.py",
        needsDimosModule: "dimos/utils/usd_utils/skeleton.py",
        withPackages: ["trimesh"],
    },
    {
        name: "mcap_edit",
        kind: "python",
        description: "Rename or delete topics and tf edges in an .mcap without copying it (needs uv)",
        entry: "tools/mcap_edit.py",
        formats: ["mcap"],
        withPackages: ["zstandard", "lz4"],
    },
    {
        name: "mcap_check",
        kind: "deno",
        description: "Report whether Foxglove will actually be able to draw a ROS 2 .mcap",
        entry: "tools/mcap_check.js",
        formats: ["mcap"],
        permissions: ["--allow-read", "--allow-net", "--allow-env"],
    },
    {
        name: "mcap_lcm_to_cdr",
        kind: "python",
        description: "Re-encode the raw-LCM channels of an .mcap as CDR, so Foxglove can read them (needs a dimos checkout and uv)",
        entry: "tools/mcap_lcm_to_cdr.py",
        extraFiles: ["tools/db_to_mcap.py"],
        formats: ["mcap"],
        needsDimosModule: "dimos/msgs/geometry_msgs/PointStamped.py",
        withPackages: ["mcap", "rosbags"],
    },
    {
        name: "data_dedup_points",
        kind: "python",
        description: "Drop the points a lidar re-sends from the scan before, in a memory2 .db, in place (GSC's drop_reseen_points test)",
        entry: "tools/data_dedup_points.py",
        formats: ["db"],
        needsDimosModule: ["dimos/memory2/store/sqlite.py", "dimos/msgs/sensor_msgs/PointCloud2.py"],
        withPackages: ["scipy"],
    },
    {
        name: "data_clouds_to_body",
        kind: "python",
        description: "Rewrite a lidar stream whose clouds are in the odometry's fixed frame (Go2 'world') into the body frame, in place",
        entry: "tools/data_clouds_to_body.py",
        formats: ["db"],
        needsDimosModule: ["dimos/memory2/store/sqlite.py", "dimos/msgs/sensor_msgs/PointCloud2.py"],
        withPackages: ["scipy"],
    },
    {
        name: "data_tag_landmarks",
        kind: "python",
        description: "Turn a memory2 .db's grouped AprilTag visits into GSC landmark sightings (a pgo-eval --landmark-sightings CSV)",
        entry: "tools/data_tag_landmarks.py",
        formats: ["db"],
        needsDimosModule: ["dimos/memory2/store/sqlite.py", "dimos/msgs/geometry_msgs/PoseStamped.py"],
        withPackages: ["scipy"],
    },
    {
        name: "data_clocks",
        kind: "python",
        description: "Find streams of a memory2 .db that are on another clock and (--fix) move them onto the recording's",
        entry: "tools/data_clocks.py",
        formats: ["db"],
        needsDimosModule: ["dimos/memory2/store/sqlite.py"],
        withPackages: ["scipy"],
    },
    {
        name: "data_calibrate",
        kind: "python",
        description: "Refine camera intrinsics/distortion against synchronized LiDAR using Depth Anything V2, with fisheye perspective tiles and held-out diagnostics",
        entry: "tools/data_calibrate.py",
        extraFiles: ["tools/calibration/__init__.py", "tools/calibration/recording.py", "tools/calibration/fit.py", "tools/calibration/stability.py", "tools/calibration/edges.py", "tools/calibration/motion_fit.py"],
        formats: ["mcap"],
        needsDimosModule: ["dimos/msgs/raw/sensor_msgs/PointCloud2.py"],
        withPackages: ["numpy", "scipy", "opencv-python-headless", "mcap", "mcap-ros2-support", "av", "torch", "transformers>=4.42,<5", "pillow"],
    },
    {
        name: "data_latency",
        kind: "python",
        description: "How stale each stream of a dimos mcap recording was when published (publish time minus the message's ts)",
        entry: "tools/data_latency.py",
        formats: ["mcap"],
        needsDimosModule: ["dimos/msgs/sensor_msgs/PointCloud2.py"],
    },
    {
        name: "data_add",
        kind: "python",
        description: "Replay a recording through dimos modules and write their outputs back into it",
        entry: "tools/data_add.py",
        extraFiles: ["tools/data_add_mcap.py", "tools/mcap_edit.py", "tools/db_to_mcap.py"],
        formats: ["db", "mcap"],
        needsDimosModule: ["dimos/memory/store/sqlite.py", "dimos/memory2/store/sqlite.py"],
        withPackages: ["mcap", "rosbags", "zstandard", "lz4"],
    },
    {
        name: "replay_export",
        kind: "python",
        description: "Export one map of a GSC replay page from pgo-eval run dirs and the recording (used by `dtk loop_replay`)",
        entry: "tools/replay/export.py",
        extraFiles: ["tools/replay/gt_poses.py", "tools/replay/store.py", "tools/replay/viewer.html"],
        needsDimosModule: ["dimos/memory/store/sqlite.py", "dimos/memory2/store/sqlite.py"],
    },
    {
        name: "replay_check",
        kind: "python",
        description: "Render PNG frames of an exported GSC replay at its biggest GNC events (used by `dtk loop_replay`)",
        entry: "tools/replay/check.py",
        needsDimosModule: ["dimos/memory/store/sqlite.py", "dimos/memory2/store/sqlite.py"],
        withPackages: ["matplotlib"],
    },
    {
        name: "run_supervisor",
        kind: "python",
        description: "Run a blueprint through `dimos run`, filtered and watched",
        entry: "tools/run_supervisor.py",
        needsDimosModule: "dimos/robot/get_all_blueprints.py",
    },
    {
        name: "chat_bridge",
        kind: "python",
        description: "Carry /agent and /human_input between zenoh and `dtk chat`",
        entry: "tools/chat_bridge.py",
        needsDimosModule: "dimos/core/transport_factory.py",
    },
    {
        name: "mod_info",
        kind: "python",
        description: "A dimos module's streams, rpcs, child processes and file I/O (from source), and a scan for streams that won't connect",
        entry: "tools/mod_info.py",
        // it only parses the source (stdlib ast), so it runs on any python, with no project environment
        stdlibOnly: true,
    },
    {
        name: "browser_gpu",
        kind: "python",
        description: "Headless Chromium that draws WebGL on the GPU (Metal on macOS, Vulkan/EGL on NVIDIA Linux) and refuses to run on SwiftShader/llvmpipe: check, flags, record, shot, bench, or run your own Playwright script through it",
        entry: "tools/browser_gpu.py",
        extraFiles: ["tools/browser_gpu.json", "tools/browser_gpu_bench.html"],
        stdlibOnly: true,
        withPackages: ["playwright==1.58.0", "psutil"],
    },
    {
        name: "controller_record",
        kind: "python",
        description: "Record the dim-controller page (or any page) to a webm with headless Chromium on the GPU; `--check` prints the WebGL renderer",
        entry: "tools/controller_record.py",
        extraFiles: ["tools/browser_gpu.py", "tools/browser_gpu.json", "tools/browser_gpu_bench.html"],
        stdlibOnly: true,
        withPackages: ["playwright==1.58.0", "psutil"],
    },
    {
        name: "restart_module",
        kind: "python",
        description: "Restart one module of the running blueprint in place, with new config, without restarting the blueprint",
        entry: "tools/restart_module.py",
        needsDimosModule: "dimos/porcelain/dimos.py",
    },
    {
        name: "blueprint_graph",
        kind: "python",
        description: "Print a blueprint's module/topic graph as json",
        entry: "tools/blueprint_graph.py",
        needsDimosModule: "dimos/robot/get_all_blueprints.py",
    },
    {
        name: "blueprint_tf",
        kind: "python",
        description: "Print the tf tree a blueprint file's modules declare, for every combination of its choices, as json",
        entry: "tools/tf_tree.py",
        needsDimosModule: "dimos/core/coordination/blueprints.py",
    },
    {
        name: "log_path",
        kind: "python",
        description: "Print where dimos is writing its jsonl log",
        entry: "tools/log_path.py",
        needsDimosModule: "dimos/constants.py",
    },
    {
        name: "spy",
        kind: "binary",
        description: "Passively sniff LCM and zenoh traffic, as newline-delimited json",
        repo: "jeff-hykin/dim-lcm-constellation",
        assets: {
            "x86_64-unknown-linux-gnu": "spy-x86_64-linux",
            "aarch64-unknown-linux-gnu": "spy-aarch64-linux",
            "aarch64-apple-darwin": "spy-aarch64-macos",
        },
    },
    {
        name: "g1_cmd",
        kind: "python",
        description: "Drive a Unitree G1's loco service over DDS: damp, stiffen, self-balance, get up",
        entry: "tools/g1_cmd.py",
        // It imports unitree_sdk2py, which is not on pypi — it comes from the
        // unitree extra of a dimos checkout, so resolve to one that has the G1
        // connection module and borrow its environment.
        needsDimosModule: "dimos/robot/unitree/g1/wholebody_connection.py",
    },
    {
        name: "web_ctrl",
        kind: "binary",
        description: "Web control panel and live viewer for a robot over zenoh",
        repo: "jeff-hykin/temp_web_controller",
        assets: {
            "x86_64-unknown-linux-gnu": "web_ctrl-x86_64-linux",
            "aarch64-unknown-linux-gnu": "web_ctrl-aarch64-linux",
            "aarch64-apple-darwin": "web_ctrl-aarch64-macos",
        },
    },
    {
        name: "lite_record",
        kind: "binary",
        description: "Handheld multi-sensor mcap recorder for RealSense, Orbbec and Livox Mid-360",
        repo: "jeff-hykin/lite_record",
        assets: {
            "x86_64-unknown-linux-gnu": "lite_record-x86_64-linux",
            "aarch64-unknown-linux-gnu": "lite_record-aarch64-linux",
            "aarch64-apple-darwin": "lite_record-aarch64-macos",
        },
        // Its linux builds are nix's, and they are not static: the camera SDKs
        // are dynamic libraries living in /nix/store. The release carries a
        // tarball of exactly those store paths beside each binary; dtk unpacks
        // it and runs the binary through the loader inside it, so the target
        // needs neither nix nor root. The mac build is plain cargo and needs
        // nothing.
        runtime: {
            "x86_64-unknown-linux-gnu": "lite_record-x86_64-linux.runtime.tar.gz",
            "aarch64-unknown-linux-gnu": "lite_record-aarch64-linux.runtime.tar.gz",
        },
    },
    {
        name: "icp_stitch",
        kind: "binary",
        description: "Offline loop-closure post-processing for memory2 recordings: tag PGO + ICP stitching",
        repo: "jeff-hykin/icp_stitch",
        assets: {
            "x86_64-unknown-linux-gnu": "icp_stitch-x86_64-linux",
            "aarch64-unknown-linux-gnu": "icp_stitch-aarch64-linux",
            "aarch64-apple-darwin": "icp_stitch-aarch64-macos",
        },
    },
    {
        name: "scene_toolkit",
        kind: "flake",
        description: "3D assets -> simulator-ready USD: mesh-to-usd, mjcf-to-usd, blender-to-usd, usdcat/usdtree/usdchecker/usdzip, coacd, gltf-transform, assimp",
        flake: "github:jeff-hykin/scene_toolkit",
        // run with no command: this one lists the rest
        defaultCommand: "scene-toolkit",
        // commands that live in another package of the flake (blender is ~1 GB, so it is its own)
        packages: { "blender-to-usd": "blender", "blender": "blender" },
    },
]

export const toolsByName = Object.fromEntries(tools.map((each) => [each.name, each]))
