#!/usr/bin/env -S deno run --allow-read --allow-write --allow-net --allow-env --allow-run

// flythrough — a USD stage flown along a camera path, rendered by usdcam or Blender (Cycles), as an mp4.

import { Command, EnumType } from "https://esm.sh/jsr/@cliffy/command@1.2.1"

const USDCAM_REPO = "https://github.com/jeff-hykin/usdcam"
const CACHE = `${Deno.env.get("DTK_CACHE") || `${Deno.env.get("HOME")}/.cache/dtk`}/flythrough`

// Blender's side: import the stage, fly the OpenCV-axes T_world_cam poses, one PNG per pose.
const BLENDER_SCRIPT = `
import bpy, sys, json, mathutils, os
stage, poses_file, out_dir, width, height, fovy, samples = sys.argv[sys.argv.index("--") + 1:]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.wm.usd_import(filepath=stage, import_usd_preview=True, import_visible_only=True)
sc = bpy.context.scene
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
sc.collection.objects.link(cam)
sc.camera = cam
cam.data.sensor_fit = "VERTICAL"
cam.data.angle_y = float(fovy) * 3.141592653589793 / 180
cam.data.clip_start, cam.data.clip_end = 0.05, 10000
sc.render.engine = "CYCLES"
sc.cycles.samples = int(samples)
sc.cycles.use_denoising = True
prefs = bpy.context.preferences.addons["cycles"].preferences
for kind in ("METAL", "OPTIX", "CUDA", "HIP", "ONEAPI"):
    try:
        prefs.compute_device_type = kind
        prefs.get_devices()
        if any(d.type == kind for d in prefs.devices):
            for d in prefs.devices:
                d.use = True
            sc.cycles.device = "GPU"
            break
    except TypeError:
        pass
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = int(width), int(height), 100
sc.view_settings.view_transform = "AgX"
flip = mathutils.Matrix(((1, 0, 0, 0), (0, -1, 0, 0), (0, 0, -1, 0), (0, 0, 0, 1)))
for i, line in enumerate(open(poses_file).read().splitlines()):
    cam.matrix_world = mathutils.Matrix(json.loads(line)["T_world_cam"]) @ flip
    sc.render.filepath = os.path.join(out_dir, f"frame_{i:05d}.png")
    bpy.ops.render.render(write_still=True)
    print(f"FLYTHROUGH_FRAME {i}", flush=True)
`

async function sha256(text) {
    const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text))
    return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("").slice(0, 16)
}

async function exists(path) {
    try {
        await Deno.stat(path)
        return true
    } catch {
        return false
    }
}

async function run(cmd, args, options = {}) {
    const result = await new Deno.Command(cmd, { args, stdout: "inherit", stderr: "inherit", ...options }).output()
    if (!result.success) {
        throw new Error(`${cmd} ${args.slice(0, 3).join(" ")} ... exited ${result.code}`)
    }
    return result
}

// The path used last for this stage (by its real path) when none is given; a given one becomes that.
async function flightPath(stage, given) {
    const key = await sha256(stage)
    const cached = `${CACHE}/paths/${key}.jsonl`
    await Deno.mkdir(`${CACHE}/paths`, { recursive: true })
    if (given) {
        const text = await Deno.readTextFile(given)
        await Deno.writeTextFile(cached, text)
        await Deno.writeTextFile(`${CACHE}/paths/${key}.json`, JSON.stringify({ stage, from: await Deno.realPath(given), saved: new Date().toISOString() }, null, 4))
        return { lines: poseLines(text, given), from: given }
    }
    if (!(await exists(cached))) {
        throw new Error(`no flight path given and none remembered for ${stage}: pass one (a .jsonl of {"T_world_cam": 4x4 row-major, OpenCV axes} per line)`)
    }
    const from = JSON.parse(await Deno.readTextFile(`${CACHE}/paths/${key}.json`)).from
    return { lines: poseLines(await Deno.readTextFile(cached), cached), from: `${from} (remembered)` }
}

function poseLines(text, name) {
    const lines = text.split("\n").filter((l) => l.trim())
    for (const [i, line] of lines.entries()) {
        if (!Array.isArray(JSON.parse(line).T_world_cam)) {
            throw new Error(`${name} line ${i + 1}: no T_world_cam`)
        }
    }
    if (!lines.length) {
        throw new Error(`${name}: no poses`)
    }
    return lines
}

// usdcam, ffmpeg and Blender from usdcam's flake at main's current commit (nix builds or fetches them once; nothing
// is taken from PATH). $USDCAM_FLAKE points at another flake ref (a local checkout), $USDCAM_BIN / $BLENDER at a binary.
const tools = {}
async function flakeRef() {
    if (Deno.env.get("USDCAM_FLAKE")) {
        return Deno.env.get("USDCAM_FLAKE")
    }
    const heads = await new Deno.Command("git", { args: ["ls-remote", USDCAM_REPO, "refs/heads/main"], stdout: "piped", stderr: "null" }).output().catch(() => null)
    const sha = heads?.success ? new TextDecoder().decode(heads.stdout).split(/\s/)[0] : ""
    const pinned = `${CACHE}/last_flake.txt`
    if (sha) {
        const ref = `github:jeff-hykin/usdcam/${sha}`
        await Deno.mkdir(CACHE, { recursive: true })
        await Deno.writeTextFile(pinned, ref)
        return ref
    }
    if (await exists(pinned)) {
        return (await Deno.readTextFile(pinned)).trim()
    }
    throw new Error(`can't reach ${USDCAM_REPO} and no usdcam flake was used before`)
}

async function tool(output, program) {
    const key = `${output}/${program}`
    if (!tools[key]) {
        const ref = `${await flakeRef()}#${output}`
        console.error(`nix: ${ref} (built or fetched once, then cached)`)
        const built = await new Deno.Command("nix", { args: ["build", "--no-link", "--print-out-paths", ref], stdout: "piped", stderr: "inherit" }).output()
        if (!built.success) {
            throw new Error(`nix build ${ref} failed`)
        }
        const paths = new TextDecoder().decode(built.stdout).trim().split("\n")
        const found = paths.map((p) => `${p}/bin/${program}`).find((p) => { try { Deno.statSync(p); return true } catch { return false } })
        if (!found) {
            throw new Error(`${ref} has no bin/${program}`)
        }
        tools[key] = found
    }
    return tools[key]
}

const usdcamBinary = () => Deno.env.get("USDCAM_BIN") || tool("usdcam", "usdcam")
const blenderBinary = () => Deno.env.get("BLENDER") || tool("blender", "blender")
const ffmpegBinary = () => tool("ffmpeg", "ffmpeg")

function encoder(out, fps, input) {
    return ["-loglevel", "error", "-y", ...input, "-r", String(fps), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", out]
}

async function withUsdcam(stage, lines, o) {
    const usdcam = await usdcamBinary()
    const args = ["poses", stage, "--width", String(o.width), "--height", String(o.height), "--fovy", String(o.fovy)]
    if (o.look) {
        args.push("--look", o.look)
    }
    const renderer = new Deno.Command(usdcam, { args, stdin: "piped", stdout: "piped", stderr: "inherit" }).spawn()
    const ffmpeg = new Deno.Command(await ffmpegBinary(), {
        args: encoder(o.out, o.fps, ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", `${o.width}x${o.height}`, "-r", String(o.fps), "-i", "-"]),
        stdin: "piped", stdout: "inherit", stderr: "inherit",
    }).spawn()
    const piped = renderer.stdout.pipeTo(ffmpeg.stdin)
    const writer = renderer.stdin.getWriter()
    // usdcam stopping early (no GPU, a bad stage) closes its stdin: its exit status says why, not the broken pipe
    await writer.write(new TextEncoder().encode(lines.join("\n") + "\n")).then(() => writer.close()).catch(() => {})
    const [drawn] = await Promise.all([renderer.status, piped.catch(() => {})])
    const encoded = await ffmpeg.status
    if (!drawn.success || !encoded.success) {
        throw new Error(`usdcam exited ${drawn.code}, ffmpeg ${encoded.code}`)
    }
}

async function withBlender(stage, lines, o) {
    const blender = await blenderBinary()
    const work = await Deno.makeTempDir({ prefix: "dtk_flythrough_" })
    try {
        await Deno.writeTextFile(`${work}/fly.py`, BLENDER_SCRIPT)
        await Deno.writeTextFile(`${work}/poses.jsonl`, lines.join("\n") + "\n")
        const child = new Deno.Command(blender, {
            args: ["-b", "-P", `${work}/fly.py`, "--", stage, `${work}/poses.jsonl`, work, String(o.width), String(o.height), String(o.fovy), String(o.samples)],
            stdout: "piped", stderr: "piped",
        }).spawn()
        const started = Date.now()
        let done = 0
        const report = async (stream) => {
            for await (const chunk of stream.pipeThrough(new TextDecoderStream())) {
                for (const line of chunk.split("\n")) {
                    if (line.startsWith("FLYTHROUGH_FRAME")) {
                        done += 1
                        const left = ((Date.now() - started) / done) * (lines.length - done) / 1000
                        Deno.stderr.writeSync(new TextEncoder().encode(`\rblender: ${done}/${lines.length} frames, ~${Math.round(left)} s left   `))
                    } else if (/Error|Traceback/.test(line)) {
                        console.error(line)
                    }
                }
            }
        }
        await Promise.all([report(child.stdout), report(child.stderr)])
        console.error("")
        if (!(await child.status).success || done === 0) {
            throw new Error("blender failed")
        }
        await run(await ffmpegBinary(), encoder(o.out, o.fps, ["-framerate", String(o.fps), "-i", `${work}/frame_%05d.png`]))
    } finally {
        await Deno.remove(work, { recursive: true }).catch(() => {})
    }
}

await new Command()
    .name("flythrough")
    .description("Fly a camera through a USD stage and write an mp4, rendered by usdcam (fast) or Blender Cycles (reference).\n" +
        "The path is a .jsonl of {\"T_world_cam\": 4x4 row-major world-from-camera, OpenCV axes: x right, y down, z forward} per line.\n" +
        "Without one, the last path used for this stage is flown again.")
    .type("renderer", new EnumType(["usdcam", "blender"]))
    .arguments("<stage:string> [path:string]")
    .option("-r, --renderer <renderer:renderer>", "usdcam or blender", { default: "usdcam" })
    .option("-o, --out <mp4:string>", "output (default: <stage name>_<renderer>.mp4 here)")
    .option("--width <px:integer>", "", { default: 1920 })
    .option("--height <px:integer>", "", { default: 1080 })
    .option("--fovy <deg:number>", "vertical field of view", { default: 60 })
    .option("--fps <n:number>", "frames per second of the path (the video keeps the path's duration with --every)", { default: 30 })
    .option("--every <n:integer>", "render every nth pose (Blender at ~3 s a frame: --every 3)", { default: 1 })
    .option("--frames <n:integer>", "only the first n poses")
    .option("--samples <n:integer>", "Blender's Cycles samples (denoised)", { default: 32 })
    .option("--look <json:string>", "usdcam's look as JSON (e.g. '{\"tone_map\":\"agx\"}' to match Blender's AgX)")
    .example("usdcam", "dtk flythrough scene.usda path.jsonl")
    .example("Blender, same path (remembered)", "dtk flythrough scene.usda -r blender --every 3")
    .action(async (o, stageArg, pathArg) => {
        const stage = await Deno.realPath(stageArg)
        const { lines: all, from } = await flightPath(stage, pathArg)
        const lines = all.slice(0, o.frames ?? all.length).filter((_, i) => i % o.every === 0)
        const fps = o.fps / o.every
        const name = stage.split("/").pop().replace(/\.(usda|usdc|usdz|usd)$/, "")
        const out = o.out ?? `${name}_${o.renderer}.mp4`
        console.error(`${o.renderer}: ${lines.length} poses from ${from} -> ${out} (${o.width}x${o.height}, ${fps} fps)`)
        const started = Date.now()
        await (o.renderer === "usdcam" ? withUsdcam : withBlender)(stage, lines, { ...o, fps, out })
        console.log(`${out} (${lines.length} frames in ${((Date.now() - started) / 1000).toFixed(1)} s)`)
    })
    .parse(Deno.args)
