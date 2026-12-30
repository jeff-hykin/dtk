#!/usr/bin/env -S deno run --allow-read --allow-write --allow-net --allow-env --allow-run --allow-ffi --unstable-ffi

// to_video — an image or video stream in a memory2 .db or an .mcap as an mp4 (h264/h265/av1 copied, not re-encoded).

import { Command } from "https://esm.sh/jsr/@cliffy/command@1.2.1"
import { Image, CompressedImage } from "https://esm.sh/jsr/@dimos/msgs@0.1.4/sensor_msgs"
import { CompressedVideo } from "https://esm.sh/jsr/@dimos/msgs@0.1.4/foxglove_msgs"
import lz4 from "npm:lz4js@0.2.0"

const WORKER_NAME = "to_video_chunk"
const MCAP_MAGIC = [0x89, 0x4d, 0x43, 0x41, 0x50]

// Recorded image streams are lz4-framed around the LCM bytes; everything else is
// plain LCM. The frame magic tells them apart without consulting the registry.
const LZ4_MAGIC = 0x184d2204

function unLz4(blob) {
    const view = new DataView(blob.buffer, blob.byteOffset, blob.byteLength)
    if (blob.byteLength < 4 || view.getUint32(0, true) !== LZ4_MAGIC) {
        return blob
    }
    const bytes = lz4.decompress(blob)
    return bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes)
}

// ---------------------------------------------------------------- zstd

// Native zstd first (node:zlib, libzstd over FFI, the zstd binary); pure-JS fzstd (~34 MB/s) last.
async function zstdBackend() {
    try {
        const zlib = await import("node:zlib")
        const probe = new Uint8Array([0x28, 0xb5, 0x2f, 0xfd, 0x20, 0x01, 0x09, 0x00, 0x00, 0x61])
        if (zlib.zstdDecompressSync(probe)[0] === 0x61) {
            return { name: "node:zlib", decompress: (bytes) => new Uint8Array(zlib.zstdDecompressSync(bytes)) }
        }
    } catch {
        // older deno: no native binding behind node:zlib's zstd
    }
    const candidates = [
        Deno.env.get("DTK_LIBZSTD"),
        "/opt/homebrew/lib/libzstd.dylib",
        "/usr/local/lib/libzstd.dylib",
        "libzstd.so.1",
        "/usr/lib/x86_64-linux-gnu/libzstd.so.1",
        "/usr/lib/aarch64-linux-gnu/libzstd.so.1",
    ].filter(Boolean)
    for (const path of candidates) {
        try {
            const lib = Deno.dlopen(path, {
                ZSTD_decompress: { parameters: ["buffer", "usize", "buffer", "usize"], result: "usize" },
                ZSTD_isError: { parameters: ["usize"], result: "u32" },
            })
            return {
                name: `libzstd (${path})`,
                decompress: (bytes, size) => {
                    const out = new Uint8Array(Number(size))
                    const got = lib.symbols.ZSTD_decompress(out, BigInt(out.length), bytes, BigInt(bytes.length))
                    if (lib.symbols.ZSTD_isError(got)) {
                        throw new Error("zstd: chunk failed to decompress")
                    }
                    return out
                },
            }
        } catch {
            // not at this path
        }
    }
    try {
        await new Deno.Command("zstd", { args: ["--version"], stdout: "null", stderr: "null" }).output()
        return {
            name: "zstd subprocess",
            decompress: async (bytes) => {
                const child = new Deno.Command("zstd", { args: ["-dc"], stdin: "piped", stdout: "piped" }).spawn()
                const writer = child.stdin.getWriter()
                writer.write(bytes).then(() => writer.close())
                const { stdout } = await child.output()
                return stdout
            },
        }
    } catch {
        // no zstd binary
    }
    const { decompress } = await import("npm:fzstd@0.1.1")
    return { name: "fzstd (pure JS, slow)", decompress: (bytes, size) => decompress(bytes, new Uint8Array(Number(size))) }
}

// ---------------------------------------------------------------- mcap reading

class Cursor {
    constructor(bytes, at = 0) {
        this.bytes = bytes
        this.view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
        this.at = at
    }
    u8() { return this.view.getUint8(this.at++) }
    u16() { const v = this.view.getUint16(this.at, true); this.at += 2; return v }
    u32() { const v = this.view.getUint32(this.at, true); this.at += 4; return v }
    u64() { const v = this.view.getBigUint64(this.at, true); this.at += 8; return v }
    num() { return Number(this.u64()) }
    take(n) { const v = this.bytes.subarray(this.at, this.at + n); this.at += n; return v }
    str() { return new TextDecoder().decode(this.take(this.u32())) }
    map(read) {
        const end = this.at + 4 + this.u32()
        const out = new Map()
        while (this.at < end) {
            out.set(...read(this))
        }
        return out
    }
}

async function readAt(file, offset, length) {
    const out = new Uint8Array(length)
    await file.seek(offset, Deno.SeekMode.Start)
    let got = 0
    while (got < length) {
        const n = await file.read(out.subarray(got))
        if (n === null) {
            throw new Error(`mcap: file ends early at ${offset + got}`)
        }
        got += n
    }
    return out
}

function parseSchema(c) {
    return { id: c.u16(), name: c.str(), encoding: c.str() }
}

function parseChannel(c) {
    const id = c.u16()
    const schemaId = c.u16()
    const topic = c.str()
    const messageEncoding = c.str()
    const metadata = c.map((m) => [m.str(), m.str()])
    return { id, schemaId, topic, messageEncoding, metadata }
}

// Chunk header fields, read from the start of a chunk record's body.
function parseChunkHead(c) {
    const startTime = c.u64()
    const endTime = c.u64()
    const uncompressedSize = c.num()
    c.u32()
    const compression = c.str()
    const recordsLength = c.num()
    return { startTime, endTime, uncompressedSize, compression, recordsLength, headLength: c.at }
}

/** Schemas, channels, per-channel counts and chunk list, from the summary or by a scan. */
async function readMcapIndex(path) {
    const file = await Deno.open(path, { read: true })
    const size = (await file.stat()).size
    const tail = await readAt(file, size - 37, 37)
    const footer = new Cursor(tail, 9)
    const summaryStart = footer.num()
    const schemas = new Map()
    const channels = new Map()
    const counts = new Map()
    const chunks = []
    if (summaryStart > 0) {
        const summary = await readAt(file, summaryStart, size - 37 - summaryStart)
        const c = new Cursor(summary)
        while (c.at < summary.length) {
            const op = c.u8()
            const length = c.num()
            const body = new Cursor(c.take(length))
            if (op === 0x03) {
                const schema = parseSchema(body)
                schemas.set(schema.id, schema)
            } else if (op === 0x04) {
                const channel = parseChannel(body)
                channels.set(channel.id, channel)
            } else if (op === 0x08) {
                const startTime = body.u64()
                body.u64()
                const offset = body.num()
                const length = body.num()
                const channelIds = new Set(body.map((m) => [m.u16(), m.u64()]).keys())
                body.u64()
                const compression = body.str()
                const compressedSize = body.num()
                const uncompressedSize = body.num()
                chunks.push({ startTime, offset, length, channelIds, compression, compressedSize, uncompressedSize })
            } else if (op === 0x0b) {
                body.at += 8 + 2 + 4 + 4 + 4 + 4 + 8 + 8
                for (const [id, n] of body.map((m) => [m.u16(), m.u64()])) {
                    counts.set(id, Number(n))
                }
            }
        }
    }
    if (chunks.length === 0) {
        // No chunk index: walk the records, reading only headers and skipping bodies.
        let at = 8
        while (at + 9 <= size - 37) {
            const head = new Cursor(await readAt(file, at, 9))
            const op = head.u8()
            const length = head.num()
            if (op === 0x03 || op === 0x04) {
                const body = new Cursor(await readAt(file, at + 9, length))
                if (op === 0x03) {
                    const schema = parseSchema(body)
                    schemas.set(schema.id, schema)
                } else {
                    const channel = parseChannel(body)
                    channels.set(channel.id, channel)
                }
            } else if (op === 0x06) {
                const chunkHead = parseChunkHead(new Cursor(await readAt(file, at + 9, Math.min(length, 4096))))
                chunks.push({
                    startTime: chunkHead.startTime,
                    offset: at,
                    length: 9 + length,
                    channelIds: null,
                    compression: chunkHead.compression,
                    compressedSize: chunkHead.recordsLength,
                    uncompressedSize: chunkHead.uncompressedSize,
                })
            } else if (op === 0x05) {
                throw new Error("mcap: messages outside chunks are not supported")
            } else if (op === 0x02) {
                break
            }
            at += 9 + length
        }
    }
    file.close()
    chunks.sort((a, b) => (a.startTime < b.startTime ? -1 : a.startTime > b.startTime ? 1 : a.offset - b.offset))
    return { schemas, channels, counts, chunks }
}

// One chunk in, the chosen channel's messages out, all in one transferable buffer.
async function chunkMessages(file, zstd, job) {
    const record = await readAt(file, job.offset, job.length)
    const c = new Cursor(record, 9)
    const head = parseChunkHead(c)
    const packed = c.take(head.recordsLength)
    let records
    if (head.compression === "") {
        records = packed
    } else if (head.compression === "zstd") {
        records = await zstd.decompress(packed, head.uncompressedSize)
    } else if (head.compression === "lz4") {
        records = new Uint8Array(lz4.decompress(packed, head.uncompressedSize))
    } else {
        throw new Error(`mcap: unknown chunk compression "${head.compression}"`)
    }
    const r = new Cursor(records)
    const found = []
    let total = 0
    while (r.at < records.length) {
        const op = r.u8()
        const length = r.num()
        const end = r.at + length
        if (op === 0x05 && r.view.getUint16(r.at, true) === job.channelId) {
            r.at += 2 + 4
            const logTime = r.u64()
            r.at += 8
            found.push({ logTime, start: r.at, end })
            total += end - r.at
        }
        r.at = end
    }
    found.sort((a, b) => (a.logTime < b.logTime ? -1 : a.logTime > b.logTime ? 1 : 0))
    const data = new Uint8Array(total)
    const bounds = new Float64Array(found.length * 2)
    let at = 0
    found.forEach((m, i) => {
        data.set(records.subarray(m.start, m.end), at)
        bounds[i * 2] = Number(m.logTime) / 1e9
        bounds[i * 2 + 1] = at += m.end - m.start
    })
    return { data, bounds, bytesRead: job.length }
}

if (self.name === WORKER_NAME) {
    const zstd = await zstdBackend()
    const files = new Map()
    // One job at a time, since jobs share a file handle's seek position.
    let queue = Promise.resolve()
    const run = async (job) => {
        try {
            if (!files.has(job.path)) {
                files.set(job.path, await Deno.open(job.path, { read: true }))
            }
            const out = await chunkMessages(files.get(job.path), zstd, job)
            self.postMessage({ id: job.id, ...out }, [out.data.buffer, out.bounds.buffer])
        } catch (error) {
            self.postMessage({ id: job.id, error: String(error?.stack ?? error) })
        }
    }
    self.onmessage = ({ data: job }) => {
        queue = queue.then(() => run(job))
    }
    self.postMessage({ ready: zstd.name })
}

/** One channel's messages in order, as { ts, bytes }, decompressed by a pool of workers. */
async function* mcapMessages(path, index, channelId, stats) {
    const chunks = index.chunks.filter((chunk) => chunk.channelIds === null || chunk.channelIds.has(channelId))
    stats.chunks = chunks.length
    stats.compressedTotal = chunks.reduce((sum, chunk) => sum + chunk.length, 0)
    const count = Math.max(1, Math.min(navigator.hardwareConcurrency ?? 4, 16, chunks.length))
    const workers = []
    for (let i = 0; i < count; i++) {
        const worker = new Worker(import.meta.url, { type: "module", name: WORKER_NAME })
        await new Promise((resolve) => {
            worker.onmessage = ({ data }) => {
                stats.zstd = data.ready
                resolve()
            }
        })
        workers.push(worker)
    }
    const results = new Map()
    let wake = null
    for (const worker of workers) {
        worker.onmessage = ({ data }) => {
            results.set(data.id, data)
            wake?.()
        }
    }
    // Keep each worker two chunks deep, and hand chunks out round-robin.
    let next = 0
    const inFlight = () => next - stats.chunksDone
    const send = () => {
        while (next < chunks.length && inFlight() < count * 2) {
            const chunk = chunks[next]
            workers[next % count].postMessage({ id: next, path, offset: chunk.offset, length: chunk.length, channelId })
            next++
        }
    }
    stats.chunksDone = 0
    stats.bytesRead = 0
    try {
        send()
        while (stats.chunksDone < chunks.length) {
            while (!results.has(stats.chunksDone)) {
                await new Promise((resolve) => (wake = resolve))
            }
            const result = results.get(stats.chunksDone)
            results.delete(stats.chunksDone)
            if (result.error) {
                throw new Error(result.error)
            }
            stats.chunksDone++
            stats.bytesRead += result.bytesRead
            send()
            let start = 0
            for (let i = 0; i < result.bounds.length; i += 2) {
                const end = result.bounds[i + 1]
                yield { ts: result.bounds[i], bytes: result.data.subarray(start, end) }
                start = end
            }
        }
    } finally {
        for (const worker of workers) {
            worker.terminate()
        }
    }
}

// ---------------------------------------------------------------- message decoding

/** The message type a channel carries, as "pkg.Type", whatever wrote it. */
function channelType(channel, schemas) {
    const schema = schemas.get(channel.schemaId)
    const name = channel.metadata.get("lcm_type") ?? schema?.name ?? channel.topic.split("/").at(-1)
    return name.replace("/msg/", ".").replace("/", ".")
}

// "dimos/<name>/<pkg>.<Type>" (dimos's recorder) is <name>; any other topic loses its leading slash.
function shortName(topic) {
    const parts = topic.split("/")
    if (parts.length === 3 && parts[0] === "dimos" && /^\w+\.\w+$/.test(parts[2])) {
        return parts[1]
    }
    return topic.replace(/^\//, "")
}

const VIDEO_TYPES = new Set(["foxglove_msgs.CompressedVideo"])
const IMAGE_TYPES = new Set(["sensor_msgs.Image", "sensor_msgs.CompressedImage", "foxglove_msgs.CompressedImage", "foxglove_msgs.RawImage"])
const isPictureType = (type) => VIDEO_TYPES.has(type) || IMAGE_TYPES.has(type)

// A ROS 2 CDR message: 4-byte encapsulation header, then fields aligned to their size.
class Cdr {
    constructor(bytes) {
        this.bytes = bytes
        this.view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
        this.little = bytes[1] === 1
        this.at = 4
    }
    align(n) { this.at += (n - ((this.at - 4) % n)) % n }
    u8() { return this.view.getUint8(this.at++) }
    u32() { this.align(4); const v = this.view.getUint32(this.at, this.little); this.at += 4; return v }
    time() { return { sec: this.u32(), nsec: this.u32() } }
    str() { const n = this.u32(); const v = new TextDecoder().decode(this.bytes.subarray(this.at, this.at + Math.max(0, n - 1))); this.at += n; return v }
    seq() { const n = this.u32(); const v = this.bytes.subarray(this.at, this.at + n); this.at += n; return v }
}

/** A message as a { kind: "video" | "compressed" | "raw", ... } frame. */
function decodeFrame(type, encoding, bytes) {
    if (encoding === "cdr") {
        const cdr = new Cdr(bytes)
        if (type === "foxglove_msgs.CompressedVideo") {
            cdr.time()
            cdr.str()
            const data = cdr.seq()
            return { kind: "video", codec: cdr.str(), data }
        }
        if (type === "sensor_msgs.CompressedImage") {
            cdr.time()
            cdr.str()
            const format = cdr.str()
            return { kind: "compressed", format, data: cdr.seq() }
        }
        if (type === "foxglove_msgs.CompressedImage") {
            cdr.time()
            cdr.str()
            const data = cdr.seq()
            return { kind: "compressed", format: cdr.str(), data }
        }
        if (type === "sensor_msgs.Image") {
            cdr.time()
            cdr.str()
            const height = cdr.u32()
            const width = cdr.u32()
            const imageEncoding = cdr.str()
            cdr.u8()
            cdr.u32()
            return { kind: "raw", width, height, encoding: imageEncoding, data: cdr.seq() }
        }
        throw new Error(`to_video: cannot read CDR ${type}`)
    }
    const lcm = unLz4(bytes)
    if (type === "foxglove_msgs.CompressedVideo") {
        const video = CompressedVideo.decode(lcm)
        return { kind: "video", codec: video.format, data: video.data }
    }
    if (type === "sensor_msgs.CompressedImage") {
        const image = CompressedImage.decode(lcm)
        return { kind: "compressed", format: image.format, data: image.data }
    }
    // A jpeg codec blob is the jpeg itself.
    if (lcm[0] === 0xff && lcm[1] === 0xd8) {
        return { kind: "compressed", format: "jpeg", data: lcm }
    }
    const image = Image.decode(lcm)
    // Some recordings keep an Image's frames already compressed; those go to ffmpeg as they are.
    if (COMPRESSED.has(image.encoding)) {
        return { kind: "compressed", format: image.encoding, data: image.data }
    }
    return { kind: "raw", width: image.width, height: image.height, encoding: image.encoding, data: image.data }
}

/** ffmpeg's pixel format for a ROS encoding, plus how many bytes a pixel takes. */
function pixelFormat(encoding) {
    const table = {
        mono8: ["gray", 1],
        "8UC1": ["gray", 1],
        rgb8: ["rgb24", 3],
        bgr8: ["bgr24", 3],
        rgba8: ["rgba", 4],
        bgra8: ["bgra", 4],
        mono16: ["gray16le", 2],
        "16UC1": ["gray16le", 2],
    }
    return table[encoding] ?? null
}

const COMPRESSED = new Set(["jpeg", "jpg", "png", "webp"])

// ffmpeg's demuxer for each video codec's elementary stream (Annex-B / OBU).
const VIDEO_DEMUXERS = { h264: "h264", h265: "hevc", hevc: "hevc", av1: "obu" }

/** Depth is 16-bit millimetres; squash it to 8-bit so the mp4 is watchable. */
function depthToGray(data, range) {
    const source = new DataView(data.buffer, data.byteOffset, data.byteLength)
    const out = new Uint8Array(data.byteLength / 2)
    for (let i = 0; i < out.length; i++) {
        const mm = source.getUint16(i * 2, true)
        out[i] = mm === 0 ? 0 : Math.min(255, Math.round((mm / range) * 255))
    }
    return out
}

// ---------------------------------------------------------------- sources

function isMcap(path) {
    const file = Deno.openSync(path, { read: true })
    const head = new Uint8Array(5)
    file.readSync(head)
    file.close()
    return MCAP_MAGIC.every((byte, i) => head[i] === byte)
}

/** { name, topic, type, count } for each image/video stream in an mcap. */
function mcapStreams(index) {
    return [...index.channels.values()]
        .map((channel) => ({
            channel,
            name: shortName(channel.topic),
            topic: channel.topic,
            type: channelType(channel, index.schemas),
            count: index.counts.get(channel.id),
        }))
        .filter((stream) => isPictureType(stream.type))
}

async function openMcap(path, wanted, stats) {
    const index = await readMcapIndex(path)
    const streams = mcapStreams(index)
    if (wanted === undefined) {
        return { streams }
    }
    const exact = streams.filter((s) => s.topic === wanted || s.topic === `/${wanted}`)
    const named = streams.filter((s) => s.name === wanted)
    const lastSegment = streams.filter((s) => s.topic.split("/").at(-1) === wanted)
    const matches = [exact, named, lastSegment].find((found) => found.length > 0) ?? []
    if (matches.length !== 1) {
        const why = matches.length === 0 ? "no image or video stream" : "more than one stream"
        console.error(`to_video: ${why} named "${wanted}". Try --list.\n${matches.map((s) => `  ${s.topic}`).join("\n")}`)
        Deno.exit(1)
    }
    const [stream] = matches
    const encoding = stream.channel.messageEncoding
    return {
        name: stream.name,
        count: stream.count,
        frames: (async function* () {
            for await (const message of mcapMessages(path, index, stream.channel.id, stats)) {
                yield { ts: message.ts, frame: decodeFrame(stream.type, encoding, message.bytes) }
            }
        })(),
    }
}

async function openDb(path, wanted) {
    const { Database } = await import("jsr:@db/sqlite@0.12")
    const db = new Database(path, { readonly: true })
    const streams = []
    for (const [name, config] of db.prepare("SELECT name, config FROM _streams").values()) {
        const type = JSON.parse(config).payload_module.split(".").slice(-3, -1).join(".")
        if (isPictureType(type)) {
            const [count] = db.prepare(`SELECT COUNT(*) FROM "${name}"`).values()[0]
            streams.push({ name, topic: name, type, count })
        }
    }
    if (wanted === undefined) {
        db.close()
        return { streams }
    }
    const stream = streams.find((s) => s.name === wanted)
    if (stream === undefined) {
        db.close()
        console.error(`to_video: no image or video stream named "${wanted}". Try --list.`)
        Deno.exit(1)
    }
    const rows = db.prepare(
        `SELECT s.ts, b.data FROM "${wanted}_blob" b JOIN "${wanted}" s ON s.id = b.id ORDER BY s.ts`,
    ).values()
    db.close()
    return {
        name: wanted,
        count: rows.length,
        frames: (async function* () {
            for (const [ts, data] of rows) {
                yield { ts, frame: decodeFrame(stream.type, "lcm", new Uint8Array(data)) }
            }
        })(),
    }
}

// ---------------------------------------------------------------- command

const megabytes = (bytes) => (bytes / 1e6).toFixed(1)

await (self.name === WORKER_NAME ? null : new Command()
    .name("to_video")
    .version("2.0.0")
    .description(
        "Encode an image or video stream from a memory2 .db or an .mcap as an mp4. A stream is " +
            "named by its topic or its short name (front_camera for dimos/front_camera/foxglove_msgs.CompressedVideo). " +
            "h264/h265/av1 video is copied into the mp4 without re-encoding.",
    )
    .arguments("<recording:string> [stream:string] [output:string]")
    .option("--fps <n:number>", "Override the frame rate (default: the stream's own, from its timestamps)")
    // These videos are a sanity check on a recording, not a deliverable, so the
    // default trades a lot of size for quality nobody is going to inspect.
    .option("--crf <n:integer>", "x264 quality, lower is better (when encoding)", { default: 28 })
    .option("--scale <px:integer>", "Scale the long edge down to this many pixels (re-encodes video)")
    .option("--stride <n:integer>", "Use every Nth frame (re-encodes video)", { default: 1 })
    .option("--depth-range <m:number>", "Metres mapped to white for 16-bit depth", { default: 8 })
    .option("--list", "List the image and video streams in the recording and exit")
    .action(async (options, recording, wanted, output) => {
        const mcap = isMcap(recording)
        const stats = {}
        const opened = options.list || wanted === undefined
            ? await (mcap ? openMcap(recording, undefined, stats) : openDb(recording, undefined))
            : await (mcap ? openMcap(recording, wanted, stats) : openDb(recording, wanted))
        if (opened.streams) {
            for (const stream of opened.streams) {
                const count = stream.count === undefined ? "" : `${stream.count} frames`
                console.log(`  ${stream.name.padEnd(24)} ${stream.type.padEnd(32)} ${count.padStart(14)}  ${stream.topic}`)
            }
            if (!options.list) {
                console.error("to_video: name a stream")
                Deno.exit(1)
            }
            return
        }

        // The frame rate comes from the first few hundred timestamps, held until it is known.
        const iterator = opened.frames[Symbol.asyncIterator]()
        const held = []
        while (held.length < 300) {
            const { value, done } = await iterator.next()
            if (done) {
                break
            }
            held.push(value)
        }
        if (held.length === 0) {
            console.error(`to_video: no frames in "${wanted}". Try --list.`)
            Deno.exit(1)
        }
        const gaps = held.slice(1).map((m, i) => m.ts - held[i].ts).filter((gap) => gap > 0).sort((a, b) => a - b)
        const median = gaps[Math.floor(gaps.length / 2)] || 1 / 30
        const sourceFps = options.fps ?? Math.round((1 / median) * 100) / 100
        const fps = Math.round((sourceFps / options.stride) * 100) / 100
        const first = held[0].frame
        const target = output ?? `${recording.replace(/\.(db|mcap)$/, "")}_${opened.name}.mp4`
        const reencode = options.scale !== undefined || options.stride > 1
        const scale = options.scale ? [`scale='if(gt(iw,ih),${options.scale},-2)':'if(gt(iw,ih),-2,${options.scale})'`] : []

        let input
        let encode = ["-c:v", "libx264", "-preset", "veryfast", "-crf", String(options.crf), "-pix_fmt", "yuv420p"]
        let filters = scale
        let pixBytes = 0
        let depth = false
        if (first.kind === "video") {
            const demuxer = VIDEO_DEMUXERS[first.codec]
            if (demuxer === undefined) {
                console.error(`to_video: unsupported video format "${first.codec}"`)
                Deno.exit(1)
            }
            input = ["-f", demuxer, "-framerate", String(sourceFps)]
            if (reencode) {
                filters = [...(options.stride > 1 ? [`framestep=${options.stride}`] : []), ...scale]
            } else {
                encode = ["-c:v", "copy"]
            }
            console.log(`to_video: ${opened.name} ${first.codec} video, ${reencode ? "re-encoded" : "copied without re-encoding"}`)
        } else if (first.kind === "compressed") {
            // A compressed frame carries its own size and format, so the demuxer reads them off the frame.
            input = ["-f", "image2pipe", "-framerate", String(fps)]
            console.log(`to_video: ${opened.name} ${first.format} frames`)
        } else {
            const format = pixelFormat(first.encoding)
            if (format === null) {
                console.error(`to_video: unsupported encoding "${first.encoding}"`)
                Deno.exit(1)
            }
            // 16-bit depth goes to ffmpeg as 8-bit greyscale.
            depth = format[0] === "gray16le"
            const [pixFmt, bytes] = depth ? ["gray", 1] : format
            pixBytes = first.width * first.height * bytes
            input = ["-f", "rawvideo", "-pix_fmt", pixFmt, "-s", `${first.width}x${first.height}`, "-framerate", String(fps)]
            console.log(`to_video: ${opened.name} ${first.width}x${first.height} ${first.encoding} -> ${pixFmt}`)
        }
        const expected = opened.count === undefined ? "" : `${opened.count} frames, `
        console.log(`to_video: ${expected}${sourceFps} fps from timestamps${options.stride > 1 ? `, 1 in ${options.stride} -> ${fps} fps` : ""}`)

        const ffmpeg = new Deno.Command("ffmpeg", {
            args: [
                "-hide_banner", "-loglevel", "error", "-y",
                ...input,
                "-i", "pipe:0",
                ...(filters.length > 0 ? ["-vf", filters.join(",")] : []),
                ...encode,
                ...(first.kind === "video" && !reencode ? [] : ["-r", String(fps)]),
                target,
            ],
            stdin: "piped",
            stdout: "inherit",
            stderr: "inherit",
        }).spawn()

        const writer = ffmpeg.stdin.getWriter()
        const started = performance.now()
        let lastReport = started
        let seen = 0
        let written = 0
        let skipped = 0
        let firstTs = null
        let lastTs = null
        const report = () => {
            const seconds = (performance.now() - started) / 1000
            const rate = stats.bytesRead ? `, read ${megabytes(stats.bytesRead)}/${megabytes(stats.compressedTotal)} MB at ${(stats.bytesRead / 1e6 / seconds).toFixed(0)} MB/s` : ""
            console.log(`to_video: ${written} frames in ${seconds.toFixed(0)}s${rate}`)
        }
        const handle = async ({ ts, frame }) => {
            firstTs ??= ts
            lastTs = ts
            // Video frames depend on each other, so the stride is ffmpeg's job there.
            const take = first.kind === "video" || seen % options.stride === 0
            seen++
            if (!take) {
                return
            }
            const data = depth ? depthToGray(frame.data, options.depthRange * 1000) : frame.data
            // A raw frame of the wrong size would desync every frame after it.
            if (first.kind === "raw" && data.byteLength !== pixBytes) {
                skipped++
                return
            }
            await writer.write(data)
            written++
            if (performance.now() - lastReport > 10000) {
                lastReport = performance.now()
                report()
            }
        }
        for (const message of held) {
            await handle(message)
        }
        while (true) {
            const { value, done } = await iterator.next()
            if (done) {
                break
            }
            await handle(value)
        }
        await writer.close()
        const status = await ffmpeg.status

        if (skipped > 0) {
            console.warn(`to_video: skipped ${skipped} frames whose size did not match the first`)
        }
        if (!status.success) {
            console.error(`to_video: ffmpeg exited ${status.code}`)
            Deno.exit(status.code)
        }
        report()
        if (stats.zstd) {
            console.log(`to_video: ${stats.chunks} chunks hold the stream, zstd via ${stats.zstd}`)
        }
        const span = lastTs - firstTs
        let videoSeconds = written / (first.kind === "video" ? sourceFps : fps)
        // A stream that dropped frames runs slower than its median gap says: stretch the mp4's timestamps (no re-encode) so it plays in real time.
        if (options.fps === undefined && span > 0 && seen < 0.95 * (span * sourceFps + 1)) {
            // The mp4's own length, since a copied h264 stream keeps the rate its headers declare.
            const probe = await new Deno.Command("ffprobe", {
                args: ["-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", target],
            }).output()
            const scale = span / Number(new TextDecoder().decode(probe.stdout).trim())
            const retimed = `${target}.retimed.mp4`
            const remux = await new Deno.Command("ffmpeg", {
                args: ["-hide_banner", "-loglevel", "error", "-y", "-itsscale", String(scale), "-i", target, "-c", "copy", "-movflags", "+faststart", retimed],
                stdout: "inherit",
                stderr: "inherit",
            }).output()
            if (!remux.success) {
                console.error(`to_video: retiming the mp4 failed (ffmpeg exited ${remux.code})`)
                Deno.exit(remux.code)
            }
            await Deno.rename(retimed, target)
            console.log(`to_video: ${seen} frames over ${span.toFixed(0)}s is ${(seen / span).toFixed(1)} fps, not ${sourceFps}: retimed the mp4 to play in real time`)
            videoSeconds = span
        }
        const size = (await Deno.stat(target)).size
        console.log(`to_video: ${written} frames, ${videoSeconds.toFixed(1)}s, ${megabytes(size)} MB -> ${target}`)
    })
    .parse(Deno.args))
