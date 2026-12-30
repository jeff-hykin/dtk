#!/usr/bin/env -S deno run --allow-read --allow-write --allow-run --allow-env --allow-net

// detect_flicker — find frames of a video where a patch changes for 1-3 frames and changes back (motion does not come back).

import { Command } from "https://esm.sh/jsr/@cliffy/command@1.2.1"

/** Frames of `video` as small RGB pictures `width` across (color: a red flash on a background as bright is color alone). */
async function* frames(video, width) {
    const probe = await new Deno.Command("ffprobe", {
        args: ["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,avg_frame_rate", "-of", "json", video],
        stdout: "piped",
        stderr: "piped",
    }).output()
    if (!probe.success) {
        throw new Error(`ffprobe could not read ${video}: ${new TextDecoder().decode(probe.stderr).trim()}`)
    }
    const stream = JSON.parse(new TextDecoder().decode(probe.stdout)).streams?.[0]
    if (!stream) {
        throw new Error(`no video stream in ${video}`)
    }
    const [num, den] = String(stream.avg_frame_rate || "30/1").split("/").map(Number)
    const fps = den ? num / den : num || 30
    const height = Math.max(2, Math.round((stream.height / stream.width) * width / 2) * 2)
    const decoder = new Deno.Command("ffmpeg", {
        args: ["-v", "error", "-i", video, "-vf", `scale=${width}:${height}:flags=area`, "-pix_fmt", "rgb24", "-f", "rawvideo", "-"],
        stdout: "piped",
        stderr: "inherit",
    }).spawn()
    const size = width * height * 3
    let pending = new Uint8Array(0)
    yield { fps, width, height, sourceWidth: stream.width, sourceHeight: stream.height }
    for await (const chunk of decoder.stdout) {
        const joined = new Uint8Array(pending.length + chunk.length)
        joined.set(pending)
        joined.set(chunk, pending.length)
        let at = 0
        while (joined.length - at >= size) {
            yield joined.slice(at, at + size)
            at += size
        }
        pending = joined.slice(at)
    }
    await decoder.status
}

/** Whether the `block` square of `frame` at `x`, `y` is in `other` within `reach` px: something that moved, not appeared. */
function movedFrom(frame, other, x, y, width, height, block, reach, change) {
    for (let dy = -reach; dy <= reach; dy += 2) {
        for (let dx = -reach; dx <= reach; dx += 2) {
            const ox = x + dx, oy = y + dy
            if (ox < 0 || oy < 0 || ox + block > width || oy + block > height) {
                continue
            }
            let sum = 0
            for (let yy = 0; yy < block; yy++) {
                for (let xx = 0; xx < block; xx++) {
                    const i = ((y + yy) * width + x + xx) * 3, j = ((oy + yy) * width + ox + xx) * 3
                    sum += Math.abs(frame[i] - other[j]) + Math.abs(frame[i + 1] - other[j + 1]) + Math.abs(frame[i + 2] - other[j + 2])
                }
            }
            if (sum / (block * block * 3) < change / 2) {
                return true
            }
        }
    }
    return false
}

/** Share of squares where most pixels jump into `b`, jump out of `last` into `c`, and `c` is back near `a`. */
function flashed(a, b, last, c, width, height, block, change, reach) {
    const across = Math.floor(width / block), down = Math.floor(height / block)
    let flagged = 0
    let box = null
    let brighter = 0, darker = 0
    for (let by = 0; by < down; by++) {
        for (let bx = 0; bx < across; bx++) {
            let flashing = 0
            let sign = 0
            for (let y = by * block; y < (by + 1) * block; y++) {
                for (let x = bx * block; x < (bx + 1) * block; x++) {
                    const i = (y * width + x) * 3
                    // The channel that changed most going in, and how far each step went in color.
                    let into = 0, out = 0, back = 0, brightness = 0
                    for (let k = i; k < i + 3; k++) {
                        into = Math.max(into, Math.abs(b[k] - a[k]))
                        out = Math.max(out, Math.abs(c[k] - last[k]))
                        back = Math.max(back, Math.abs(c[k] - a[k]))
                        brightness += b[k] - a[k]
                    }
                    if (into > change && out > change && back * 2 < Math.min(into, out, change)) {
                        flashing++
                        sign += Math.sign(brightness)
                    }
                }
            }
            // What flashes in is nowhere near in the frame before or after; what moves (a post a turn sweeps past) is.
            if (flashing * 2 > block * block && !movedFrom(b, a, bx * block, by * block, width, height, block, reach, change) && !movedFrom(last, c, bx * block, by * block, width, height, block, reach, change)) {
                flagged++
                if (sign > 0) {
                    brighter++
                } else {
                    darker++
                }
                box = box ? [Math.min(box[0], bx), Math.min(box[1], by), Math.max(box[2], bx), Math.max(box[3], by)] : [bx, by, bx, by]
            }
        }
    }
    return { share: flagged / (across * down), box: box && box.map((v, k) => (k < 2 ? v * block : (v + 1) * block)), brighter, darker }
}

await new Command()
    .name("detect_flicker")
    .description(
        "Find frames of a video that flash: a patch that changes for a frame and changes back (a flickering texture, a " +
            "popping mesh, a blinking shadow, a black frame), told apart from motion, which does not come back.",
    )
    .arguments("<video:string>")
    .option("--width <px:number>", "Width the frames are compared at (smaller is faster, coarser).", { default: 320 })
    .option("--block <px:number>", "Side of the squares judged (at that width).", { default: 8 })
    .option("--change <levels:number>", "Brightness change (of 255) a pixel must make into a frame and back out.", { default: 24 })
    .option("--min-area <percent:number>", "Least share of the picture that must flash for a frame to count.", { default: 0.2 })
    .option("--longest <frames:number>", "Longest flash looked for, in frames (a flash this long or shorter).", { default: 3 })
    .option("--reach <percent:number>", "How far (share of the width) a patch may have moved between frames and still count as motion, not a flash.", { default: 8 })
    .option("--frames <dir:string>", "Write each event's frame before, the flashing frame and the frame after there, full size.")
    .option("--json", "Print the events as JSON.")
    .action(async (opts, video) => {
        let info = null
        const window = []
        const events = []
        let index = -1
        for await (const item of frames(video, opts.width)) {
            if (!info) {
                info = item
                continue
            }
            index++
            window.push(item)
            if (window.length > opts.longest + 2) {
                window.shift()
            }
            // The newest frame as the one after a flash of each length that would end just before it.
            const c = window[window.length - 1]
            for (let frames = 1; frames <= opts.longest && frames + 2 <= window.length; frames++) {
                const a = window[window.length - frames - 2], b = window[window.length - frames - 1], last = window[window.length - 2]
                const f = flashed(a, b, last, c, info.width, info.height, opts.block, opts.change, Math.round(info.width * opts.reach / 100))
                if (f.share * 100 >= opts.minArea) {
                    const frame = index - frames
                    // A longer flash also reads as a shorter one at its edges: one event a starting frame, the longest.
                    if (events.at(-1)?.frame === frame) {
                        events.pop()
                    }
                    const scale = info.sourceWidth / info.width
                    events.push({
                        frame,
                        frames,
                        seconds: +(frame / info.fps).toFixed(3),
                        percent: +(f.share * 100).toFixed(2),
                        kind: f.brighter && f.darker ? "both" : f.brighter ? "brighter" : "darker",
                        box: f.box.map((v) => Math.round(v * scale)),
                    })
                }
            }
        }
        if (!info) {
            console.error(`detect_flicker: no frames in ${video}`)
            Deno.exit(1)
        }
        const total = index + 1
        if (opts.frames && events.length) {
            await Deno.mkdir(opts.frames, { recursive: true })
            for (const e of events.slice(0, 50)) {
                for (const [label, frame] of [["before", e.frame - 1], ["flash", e.frame], ["after", e.frame + e.frames]]) {
                    await new Deno.Command("ffmpeg", {
                        args: ["-v", "error", "-y", "-i", video, "-vf", `select=eq(n\\,${frame})`, "-frames:v", "1", `${opts.frames}/${String(e.frame).padStart(6, "0")}_${label}.png`],
                    }).output()
                }
            }
        }
        if (opts.json) {
            console.log(JSON.stringify({ video, frames: total, fps: info.fps, events }, null, 2))
            return
        }
        console.log(`${video}: ${total} frames at ${info.fps.toFixed(2)} fps, ${events.length} flickering`)
        for (const e of events.slice(0, 200)) {
            console.log(`  frame ${e.frame} (${e.seconds.toFixed(2)} s), ${e.frames} frame${e.frames > 1 ? "s" : ""}: ${e.percent}% of the picture went ${e.kind} and back, in x ${e.box[0]}-${e.box[2]}, y ${e.box[1]}-${e.box[3]}`)
        }
        if (events.length > 200) {
            console.log(`  ... ${events.length - 200} more (--json for all)`)
        }
        if (opts.frames && events.length) {
            console.log(`frames before/flash/after of the first ${Math.min(50, events.length)}: ${opts.frames}`)
        }
    })
    .parse(Deno.args)
