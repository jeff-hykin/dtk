#!/usr/bin/env -S deno run --allow-read --allow-write --allow-net --allow-env --allow-ffi --unstable-ffi

// markup_image — draw over an image in its own pixels (overlay SVG viewBox = 0 0 W H via resvg, Skia canvas composites), concat or grid images.

import { initWasm, Resvg } from "https://esm.sh/@resvg/resvg-wasm@2.6.2"
import { Command } from "https://esm.sh/jsr/@cliffy/command@1.2.1"

const cacheRoot = Deno.env.get("DTK_CACHE") ?? `${Deno.env.get("HOME")}/.cache/dtk`
const RESVG_WASM = "https://cdn.jsdelivr.net/npm/@resvg/resvg-wasm@2.6.2/index_bg.wasm"
const FONTS = {
    "Inter-Regular.otf": "https://cdn.jsdelivr.net/gh/rsms/inter@v3.19/docs/font-files/Inter-Regular.otf",
    "Inter-SemiBold.otf": "https://cdn.jsdelivr.net/gh/rsms/inter@v3.19/docs/font-files/Inter-SemiBold.otf",
    "Inter-Bold.otf": "https://cdn.jsdelivr.net/gh/rsms/inter@v3.19/docs/font-files/Inter-Bold.otf",
    "JetBrainsMono-Medium.ttf": "https://cdn.jsdelivr.net/gh/JetBrains/JetBrainsMono@v2.304/fonts/ttf/JetBrainsMono-Medium.ttf",
    "JetBrainsMono-Bold.ttf": "https://cdn.jsdelivr.net/gh/JetBrains/JetBrainsMono@v2.304/fonts/ttf/JetBrainsMono-Bold.ttf",
}
// fonts that can't be fetched from a CDN (licensed), used when installed: family -> [regular, bold] candidates
const SYSTEM_FONTS = {
    "Times New Roman": [
        "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
        "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf",
        "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf",
        "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold.ttf",
    ],
}

// @gfx/canvas has no linux-aarch64 build, so there we use ours (tools/build_skia_canvas_linux_aarch64.sh) via DENO_SKIA_PATH
const LINUX_ARM_SKIA = {
    url: "https://github.com/jeff-hykin/dtk/releases/download/skia-canvas-0.5.8/libnative_canvas-0.5.8-aarch64-linux.so.gz",
    sha256: "1f67975610f09ba68c1dca8af39a5502d9f385d1c4cbd0b3cceeef1d6fe5abea",
}

// --- cache -------------------------------------------------------------------

async function cached(url, path) {
    try {
        return Deno.readFileSync(path)
    } catch {
        // not fetched yet
    }
    const response = await fetch(url)
    if (!response.ok) {
        throw new Error(`markup_image: couldn't download ${url} (${response.status})`)
    }
    const bytes = new Uint8Array(await response.arrayBuffer())
    Deno.mkdirSync(path.replace(/\/[^/]*$/, ""), { recursive: true })
    Deno.writeFileSync(`${path}.part`, bytes)
    Deno.renameSync(`${path}.part`, path)
    return bytes
}

const hex = (bytes) => [...new Uint8Array(bytes)].map((each) => each.toString(16).padStart(2, "0")).join("")

/** Downloads, checks and caches our linux-aarch64 Skia library; returns its path. */
async function linuxArmSkiaPath() {
    const path = `${cacheRoot}/markup_image/libnative_canvas-${LINUX_ARM_SKIA.sha256.slice(0, 12)}.so`
    try {
        Deno.statSync(path)
        return path
    } catch {
        // not fetched yet
    }
    const response = await fetch(LINUX_ARM_SKIA.url)
    if (!response.ok) {
        throw new Error(`markup_image: couldn't download ${LINUX_ARM_SKIA.url} (${response.status})`)
    }
    const bytes = new Uint8Array(await new Response(response.body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer())
    const digest = hex(await crypto.subtle.digest("SHA-256", bytes))
    if (digest !== LINUX_ARM_SKIA.sha256) {
        throw new Error(`markup_image: ${LINUX_ARM_SKIA.url} has sha256 ${digest}, expected ${LINUX_ARM_SKIA.sha256}`)
    }
    Deno.mkdirSync(path.replace(/\/[^/]*$/, ""), { recursive: true })
    Deno.writeFileSync(`${path}.part`, bytes, { mode: 0o755 })
    Deno.renameSync(`${path}.part`, path)
    return path
}

let skiaModule = null
let createCanvas, Image, ImageData
/** The @gfx/canvas module, imported on first use (after DENO_SKIA_PATH is set where we supply the library). */
export async function skia() {
    if (!skiaModule) {
        if (Deno.build.os === "linux" && Deno.build.arch === "aarch64" && !Deno.env.get("DENO_SKIA_PATH")) {
            Deno.env.set("DENO_SKIA_PATH", await linuxArmSkiaPath())
        }
        skiaModule = await import("jsr:@gfx/canvas@0.5.8")
        ;({ createCanvas, Image, ImageData } = skiaModule)
    }
    return skiaModule
}

let engine = null
/** resvg initialised and the fonts loaded (once per process). */
async function getEngine() {
    if (engine) {
        return engine
    }
    const [{ createCanvas, Fonts }, wasm, ...fonts] = await Promise.all([
        skia(),
        cached(RESVG_WASM, `${cacheRoot}/markup_image/resvg-2.6.2.wasm`),
        ...Object.entries(FONTS).map(([name, url]) => cached(url, `${cacheRoot}/fonts/${name}`)),
    ])
    await initWasm(wasm)
    const byName = Object.fromEntries(Object.keys(FONTS).map((name, index) => [name, fonts[index]]))
    // canvas only measures text, so one face per family is enough
    Fonts.register(byName["Inter-SemiBold.otf"], "Inter")
    Fonts.register(byName["JetBrainsMono-Bold.ttf"], "JetBrains Mono")
    const measurable = new Set(["Inter", "JetBrains Mono"])
    for (const [family, paths] of Object.entries(SYSTEM_FONTS)) {
        for (const path of paths) {
            const bytes = await Deno.readFile(path).catch(() => null)
            if (bytes) {
                fonts.push(bytes)
                Fonts.register(bytes, family)
                measurable.add(family)
            }
        }
    }
    engine = { fonts, measurable, measurer: createCanvas(8, 8).getContext("2d") }
    return engine
}

// --- colors ------------------------------------------------------------------

const NAMED_COLORS = new Set(("aliceblue antiquewhite aqua aquamarine azure beige bisque black blanchedalmond blue " +
    "blueviolet brown burlywood cadetblue chartreuse chocolate coral cornflowerblue cornsilk crimson cyan darkblue " +
    "darkcyan darkgoldenrod darkgray darkgreen darkgrey darkkhaki darkmagenta darkolivegreen darkorange darkorchid " +
    "darkred darksalmon darkseagreen darkslateblue darkslategray darkslategrey darkturquoise darkviolet deeppink " +
    "deepskyblue dimgray dimgrey dodgerblue firebrick floralwhite forestgreen fuchsia gainsboro ghostwhite gold " +
    "goldenrod gray green greenyellow grey honeydew hotpink indianred indigo ivory khaki lavender lavenderblush " +
    "lawngreen lemonchiffon lightblue lightcoral lightcyan lightgoldenrodyellow lightgray lightgreen lightgrey " +
    "lightpink lightsalmon lightseagreen lightskyblue lightslategray lightslategrey lightsteelblue lightyellow lime " +
    "limegreen linen magenta maroon mediumaquamarine mediumblue mediumorchid mediumpurple mediumseagreen " +
    "mediumslateblue mediumspringgreen mediumturquoise mediumvioletred midnightblue mintcream mistyrose moccasin " +
    "navajowhite navy oldlace olive olivedrab orange orangered orchid palegoldenrod palegreen paleturquoise " +
    "palevioletred papayawhip peachpuff peru pink plum powderblue purple rebeccapurple red rosybrown royalblue " +
    "saddlebrown salmon sandybrown seagreen seashell sienna silver skyblue slateblue slategray slategrey snow " +
    "springgreen steelblue tan teal thistle tomato turquoise violet wheat white whitesmoke yellow yellowgreen " +
    "transparent none").split(" "))

export function isColor(text) {
    const value = text.trim().toLowerCase()
    return NAMED_COLORS.has(value) || /^#([0-9a-f]{3,4}|[0-9a-f]{6}|[0-9a-f]{8})$/.test(value) ||
        /^(rgb|rgba|hsl|hsla)\([^)]*\)$/.test(value)
}

// distinct, saturated, and all readable under a white halo
const PALETTE = ["#ff3b30", "#007aff", "#34c759", "#ff9500", "#af52de", "#00c7be", "#ff2d55", "#5856d6", "#a2845e", "#ffcc00"]

// --- svg building --------------------------------------------------------------

const escapeXml = (text) =>
    String(text).replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;")
const num = (value) => Number.isInteger(value) ? String(value) : value.toFixed(2).replace(/\.?0+$/, "")

/** Sizes that suit an image of width x height; any of them can be overridden. */
export function defaultStyle(width, height, overrides = {}) {
    const base = Math.min(width, height)
    const style = {
        color: "#ff3b30",
        textColor: "black",
        outlineColor: "white",
        fontSize: Math.max(12, Math.round(base / 28)),
        strokeWidth: Math.max(2, Math.round(base / 320)),
        font: "Inter",
        fontWeight: 600,
        palette: false,
    }
    for (const [key, value] of Object.entries(overrides)) {
        if (value !== undefined && value !== null) {
            style[key] = value
        }
    }
    return style
}

function textWidth(text, size, style) {
    const ctx = engine.measurer
    ctx.font = `${size}px ${engine.measurable.has(style.font) ? style.font : "Inter"}`
    return ctx.measureText(text).width
}

/** Halo text: fill in textColor over a round-joined outlineColor stroke. Lines split on \n. */
function svgText(x, y, text, style, { size = style.fontSize, anchor = "start", color = style.textColor, outline = style.outlineColor } = {}) {
    const lines = String(text).split(/\n|\\n/)
    return lines.map((line, index) =>
        `<text x="${num(x)}" y="${num(y + index * size * 1.2)}" font-size="${num(size)}" font-family="${escapeXml(style.font)}" ` +
        `font-weight="${style.fontWeight}" text-anchor="${anchor}" fill="${escapeXml(color)}" stroke="${escapeXml(outline)}" ` +
        `stroke-width="${num(Math.max(2, size * 0.22))}" stroke-linejoin="round" paint-order="stroke">${escapeXml(line)}</text>`
    ).join("")
}

/** Where a block of text starting at (x, baseline y) goes so it stays on the image. */
function fitText(x, y, text, size, style, bounds, anchor = "start") {
    const lines = String(text).split(/\n|\\n/)
    const width = Math.max(...lines.map((line) => textWidth(line, size, style)))
    const margin = Math.max(2, size * 0.15)
    let left = anchor === "end" ? x - width : anchor === "middle" ? x - width / 2 : x
    left = Math.min(Math.max(left, bounds.x + margin), bounds.x + bounds.w - width - margin)
    const top = Math.min(Math.max(y - size * 0.8, bounds.y + margin), bounds.y + bounds.h - lines.length * size * 1.2 - margin)
    return { x: left, y: top + size * 0.8, width }
}

function haloWidth(style) {
    return style.strokeWidth + 2 * Math.max(1, Math.round(style.strokeWidth * 0.6))
}

/** One overlay item as svg. Items are plain objects (the --spec JSON format). */
function itemSvg(item, style, bounds, index) {
    const color = item.color ?? (style.palette ? PALETTE[index % PALETTE.length] : style.color)
    const strokeWidth = item.strokeWidth ?? style.strokeWidth
    const size = item.fontSize ?? style.fontSize
    const local = { ...style, strokeWidth, fontSize: size, textColor: item.textColor ?? style.textColor, outlineColor: item.outlineColor ?? style.outlineColor }
    const halo = haloWidth(local)
    const outline = escapeXml(local.outlineColor)
    const paint = escapeXml(color)
    const label = item.label ?? item.text
    const shape = (tag, attributes) =>
        `<${tag} ${attributes} fill="none" stroke="${outline}" stroke-width="${num(halo)}" stroke-linejoin="round" stroke-linecap="round"/>` +
        `<${tag} ${attributes} fill="none" stroke="${paint}" stroke-width="${num(strokeWidth)}" stroke-linejoin="round" stroke-linecap="round"/>`
    const textAt = (x, y, anchor = "start") => {
        const placed = fitText(x, y, label, size, local, bounds, anchor)
        return svgText(placed.x, placed.y, label, local)
    }
    switch (item.type) {
        case "box": {
            const [x, y, w, h] = boxOf(item)
            let out = shape("rect", `x="${num(x)}" y="${num(y)}" width="${num(w)}" height="${num(h)}"`)
            if (label !== undefined && label !== "") {
                const gap = halo / 2 + size * 0.25
                const above = y - gap - size * 0.2
                const fits = above - size * 0.8 >= bounds.y
                out += textAt(x - halo / 2, fits ? above : y + halo / 2 + size * 0.9)
            }
            return out
        }
        case "point": {
            const r = item.r ?? Math.max(4, strokeWidth * 2)
            let out = `<circle cx="${num(item.x)}" cy="${num(item.y)}" r="${num(r + halo / 2)}" fill="${outline}"/>` +
                `<circle cx="${num(item.x)}" cy="${num(item.y)}" r="${num(r)}" fill="${paint}"/>`
            if (label !== undefined && label !== "") {
                const width = textWidth(String(label).split(/\n|\\n/)[0], size, local)
                const right = item.x + r + halo + size * 0.3
                const onLeft = right + width > bounds.x + bounds.w
                out += textAt(onLeft ? item.x - r - halo - size * 0.3 : right, item.y + size * 0.35, onLeft ? "end" : "start")
            }
            return out
        }
        case "circle": {
            let out = shape("circle", `cx="${num(item.cx)}" cy="${num(item.cy)}" r="${num(item.r)}"`)
            if (label !== undefined && label !== "") {
                out += textAt(item.cx, item.cy - item.r - halo / 2 - size * 0.4, "middle")
            }
            return out
        }
        case "arrow": {
            const { x1, y1, x2, y2 } = item
            const length = Math.hypot(x2 - x1, y2 - y1) || 1
            const [ux, uy] = [(x2 - x1) / length, (y2 - y1) / length]
            const head = Math.min(length, item.head ?? Math.max(12, strokeWidth * 5))
            const [bx, by] = [x2 - ux * head, y2 - uy * head]
            const [px, py] = [-uy * head * 0.5, ux * head * 0.5]
            const points = `${num(x2)},${num(y2)} ${num(bx + px)},${num(by + py)} ${num(bx - px)},${num(by - py)}`
            const shaft = `x1="${num(x1)}" y1="${num(y1)}" x2="${num(x2 - ux * head * 0.8)}" y2="${num(y2 - uy * head * 0.8)}"`
            let out = `<line ${shaft} stroke="${outline}" stroke-width="${num(halo)}" stroke-linecap="round"/>` +
                `<polygon points="${points}" fill="${outline}" stroke="${outline}" stroke-width="${num(halo - strokeWidth)}" stroke-linejoin="round"/>` +
                `<line ${shaft} stroke="${paint}" stroke-width="${num(strokeWidth)}" stroke-linecap="round"/>` +
                `<polygon points="${points}" fill="${paint}"/>`
            if (label !== undefined && label !== "") {
                // the text sits behind the tail, on the side the arrow comes from
                const tx = x1 - ux * size * 0.5
                const ty = y1 - uy * size * 0.5 + size * 0.35 - (uy < -0.5 ? -size * 0.5 : uy > 0.5 ? size * 0.5 : 0)
                out += textAt(tx, ty, ux > 0.3 ? "end" : ux < -0.3 ? "start" : "middle")
            }
            return out
        }
        case "label": {
            const pos = item.pos ?? "tl"
            const lines = String(label).split(/\n|\\n/)
            const pad = size * 0.5
            const block = lines.length * size * 1.2
            const top = pos.startsWith("b") ? bounds.y + bounds.h - pad - block + size * 0.2 : bounds.y + pad
            const anchor = pos.endsWith("r") ? "end" : pos.endsWith("c") ? "middle" : "start"
            const x = anchor === "end" ? bounds.x + bounds.w - pad : anchor === "middle" ? bounds.x + bounds.w / 2 : bounds.x + pad
            return textAt(x, top + size * 0.8, anchor)
        }
        case "text": {
            return textAt(item.x, item.y, item.anchor ?? "start")
        }
        case "svg": {
            return userSvg(item.svg, bounds, local)
        }
        default:
            throw new Error(`markup_image: unknown item type ${JSON.stringify(item.type)} (box, point, circle, arrow, label, text, svg)`)
    }
}

/** [x, y, w, h] of a box item given as x,y,w,h or x1,y1,x2,y2. */
function boxOf(item) {
    if (item.x1 !== undefined) {
        return [Math.min(item.x1, item.x2), Math.min(item.y1, item.y2), Math.abs(item.x2 - item.x1), Math.abs(item.y2 - item.y1)]
    }
    return [item.x, item.y, item.w, item.h]
}

/** The user's svg over bounds: a fragment is in image pixels, an <svg> without viewBox gets 0 0 W H, bare <text> gets the halo. */
function userSvg(source, bounds, style) {
    let svg = source.trim().replace(/^<\?xml[^>]*\?>/, "").replace(/<!DOCTYPE[^>]*>/i, "").trim()
    svg = svg.replace(/<text\b([^>]*?)(\/?)>/g, (_, attributes, selfClosing) => {
        const has = (name) => new RegExp(`(^|\\s)${name}\\s*=|style\\s*=\\s*"[^"]*\\b${name}\\s*:`).test(attributes)
        const sizeMatch = attributes.match(/font-size\s*=\s*"([\d.]+)/)
        const size = sizeMatch ? Number(sizeMatch[1]) : style.fontSize
        let extra = ""
        if (!has("fill")) {
            extra += ` fill="${escapeXml(style.textColor)}"`
        }
        if (!has("stroke")) {
            extra += ` stroke="${escapeXml(style.outlineColor)}" stroke-width="${num(Math.max(2, size * 0.22))}" stroke-linejoin="round"`
        }
        if (!has("paint-order")) {
            extra += ` paint-order="stroke"`
        }
        return `<text${attributes}${extra}${selfClosing}>`
    })
    const group = `font-family="${escapeXml(style.font)}" font-size="${num(style.fontSize)}" font-weight="${style.fontWeight}"`
    const root = svg.match(/^<svg\b([^>]*)>/)
    if (!root) {
        return `<g transform="translate(${num(bounds.x)} ${num(bounds.y)})" ${group}>${svg}</g>`
    }
    let attributes = root[1].replace(/\s(width|height|x|y)\s*=\s*("[^"]*"|'[^']*')/g, "")
    if (!/viewBox\s*=/.test(attributes)) {
        attributes += ` viewBox="0 0 ${bounds.w} ${bounds.h}"`
    }
    if (!/preserveAspectRatio\s*=/.test(attributes)) {
        attributes += ` preserveAspectRatio="none"`
    }
    const inner = svg.slice(root[0].length).replace(/<\/svg>\s*$/, "")
    return `<svg x="${num(bounds.x)}" y="${num(bounds.y)}" width="${num(bounds.w)}" height="${num(bounds.h)}"${attributes}><g ${group}>${inner}</g></svg>`
}

/** Faint grid lines every `step` px, numbered along the top and left edges, for reading off coordinates. */
function rulerSvg(width, height, step, style) {
    const size = Math.max(10, Math.round(style.fontSize * 0.55))
    const local = { ...style, fontSize: size, font: "JetBrains Mono" }
    let lines = ""
    let labels = ""
    for (let x = step; x < width; x += step) {
        lines += `M${x} 0V${height}`
        labels += svgText(x + 2, size * 0.95, String(x), local, { size })
    }
    for (let y = step; y < height; y += step) {
        lines += `M0 ${y}H${width}`
        labels += svgText(2, y - 3, String(y), local, { size })
    }
    return `<path d="${lines}" stroke="white" stroke-opacity="0.55" stroke-width="3"/>` +
        `<path d="${lines}" stroke="black" stroke-opacity="0.75" stroke-width="1"/>${labels}`
}

/** A nice ruler step: about ten lines across the shorter side, rounded to 1/2/5 x 10^n. */
export function rulerStep(width, height) {
    const raw = Math.min(width, height) / 8
    const power = 10 ** Math.floor(Math.log10(raw))
    return [1, 2, 5, 10].map((each) => each * power).find((each) => each >= raw) ?? power * 10
}

/** The full overlay svg (viewBox = 0 0 width height) for a list of items. */
export function overlaySvg(width, height, items, style, { ruler = 0 } = {}) {
    const whole = { x: 0, y: 0, w: width, h: height }
    let body = ruler ? rulerSvg(width, height, ruler, style) : ""
    items.forEach((item, index) => {
        body += itemSvg(item, style, item.bounds ?? whole, index)
    })
    return `<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">${body}</svg>`
}

// --- rendering -----------------------------------------------------------------

/** Draws the overlay svg onto ctx, rasterising only the part with something in it (resvg gives premultiplied RGBA; canvas ImageData wants it straight). */
function drawSvg(ctx, svg, width, height) {
    const resvg = new Resvg(svg, {
        fitTo: { mode: "original" },
        font: {
            fontBuffers: engine.fonts,
            loadSystemFonts: false,
            defaultFontFamily: "Inter",
            sansSerifFamily: "Inter",
            serifFamily: engine.measurable.has("Times New Roman") ? "Times New Roman" : "Inter",
            monospaceFamily: "JetBrains Mono",
        },
    })
    const box = resvg.innerBBox()
    if (!box) {
        return
    }
    // whole pixels, a pixel of slack for antialiasing, clipped to the image; filters and images get it all
    const whole = /<filter|<image/i.test(svg)
    const left = whole ? 0 : Math.max(0, Math.floor(box.x) - 1)
    const top = whole ? 0 : Math.max(0, Math.floor(box.y) - 1)
    const right = whole ? width : Math.min(width, Math.ceil(box.x + box.width) + 1)
    const bottom = whole ? height : Math.min(height, Math.ceil(box.y + box.height) + 1)
    if (right <= left || bottom <= top) {
        return
    }
    box.x = left
    box.y = top
    box.width = right - left
    box.height = bottom - top
    resvg.cropByBBox(box)
    const rendered = resvg.render()
    const pixels = rendered.pixels
    for (let i = 3; i < pixels.length; i += 4) {
        const alpha = pixels[i]
        if (alpha !== 0 && alpha !== 255) {
            pixels[i - 3] = Math.min(255, Math.round(pixels[i - 3] * 255 / alpha))
            pixels[i - 2] = Math.min(255, Math.round(pixels[i - 2] * 255 / alpha))
            pixels[i - 1] = Math.min(255, Math.round(pixels[i - 1] * 255 / alpha))
        }
    }
    const layer = createCanvas(rendered.width, rendered.height)
    layer.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(pixels.buffer, pixels.byteOffset, pixels.length), rendered.width, rendered.height), 0, 0)
    ctx.drawImage(layer, left, top)
}

export async function loadImage(path) {
    await skia()
    try {
        return await Image.load(path)
    } catch (error) {
        throw new Error(`markup_image: couldn't read ${path} as an image (${error.message})`)
    }
}

/** Draws items (and the ruler) over an image; returns the canvas. */
export async function markup(image, items, styleOverrides = {}, { ruler = 0 } = {}) {
    await getEngine()
    const canvas = createCanvas(image.width, image.height)
    const ctx = canvas.getContext("2d")
    ctx.drawImage(image, 0, 0)
    const style = defaultStyle(image.width, image.height, styleOverrides)
    const step = ruler === true ? rulerStep(image.width, image.height) : ruler
    if (items.length || step) {
        drawSvg(ctx, overlaySvg(image.width, image.height, items, style, { ruler: step }), image.width, image.height)
    }
    return canvas
}

/**
 * A tile of a sheet.
 * @typedef {{ image: any, caption?: string, items?: object[], w?: number, h?: number, cellW?: number, cellH?: number }} Tile
 * @typedef {{ title?: string, tiles: Tile[] }} Row
 */

/** Images side by side (dir "h", common height) or stacked (dir "v", common width), with optional captions. */
export async function concat(images, { dir = "h", gap = 4, background = "white", size = null, captions = [], captionPos = "tl", captionStyle = "bar", tileItems = [], title, style = {} } = {}) {
    await getEngine()
    const horizontal = dir === "h"
    const common = size ?? Math.max(...images.map((image) => horizontal ? image.height : image.width))
    const tiles = images.map((image, index) => {
        const scale = common / (horizontal ? image.height : image.width)
        const w = horizontal ? Math.round(image.width * scale) : common
        const h = horizontal ? common : Math.round(image.height * scale)
        return { image, caption: captions[index], items: tileItems[index], w, h }
    })
    const rows = horizontal ? [{ tiles }] : tiles.map((tile) => ({ tiles: [tile] }))
    return await layoutSheet(rows, { gap, background, captionPos, captionStyle, title, style })
}

/** Images in a grid, each fit (aspect kept) and centred in a cell; cell size defaults to the first image's. */
export async function grid(images, { cols = null, gap = 4, background = "white", cell = null, captions = [], captionPos = "tl", captionStyle = "bar", tileItems = [], rowTitles = [], title, style = {} } = {}) {
    await getEngine()
    const columns = cols ?? Math.ceil(Math.sqrt(images.length))
    const [cellW, cellH] = cell ?? [images[0].width, images[0].height]
    const rows = []
    images.forEach((image, index) => {
        const scale = Math.min(cellW / image.width, cellH / image.height)
        const tile = { image, caption: captions[index], items: tileItems[index], w: Math.round(image.width * scale), h: Math.round(image.height * scale), cellW, cellH }
        if (index % columns === 0) {
            rows.push({ title: rowTitles[rows.length], tiles: [] })
        }
        rows.at(-1).tiles.push(tile)
    })
    return await layoutSheet(rows, { gap, background, captionPos, captionStyle, title, style, columns })
}

/**
 * A whole sheet from a spec: { title, rows: [{ title, tiles: [tile] }] } or { tiles: [tile], cols }, where a tile is
 * "path" or { image, caption, items } and items are in that image's own pixels. Tiles are scaled to a common height
 * (spec.height, default the first image's) or fit into spec.cell [w, h]. Paths are relative to baseDir.
 */
export async function sheet(spec, { baseDir = ".", style = {} } = {}) {
    await getEngine()
    const specRows = spec.rows ?? chunk(spec.tiles ?? [], spec.cols ?? Math.ceil(Math.sqrt((spec.tiles ?? []).length)))
        .map((tiles, index) => ({ title: spec.rowTitles?.[index], tiles }))
    const resolve = (path) => path.startsWith("/") ? path : `${baseDir}/${path}`
    const rows = await Promise.all(specRows.map(async (row) => {
        const rowSpec = Array.isArray(row) ? { tiles: row } : row
        const tiles = await Promise.all(rowSpec.tiles.map(async (tile) => {
            const tileSpec = typeof tile === "string" ? { image: tile } : tile
            return { ...tileSpec, image: await loadImage(resolve(tileSpec.image)), path: tileSpec.image }
        }))
        return { title: rowSpec.title, tiles }
    }))
    const all = rows.flatMap((row) => row.tiles)
    if (!all.length) {
        throw new Error("markup_image: the sheet has no tiles")
    }
    const [cellW, cellH] = spec.cell ?? [null, null]
    const height = spec.height ?? all[0].image.height
    for (const tile of all) {
        const scale = cellW ? Math.min(cellW / tile.image.width, cellH / tile.image.height) : height / tile.image.height
        tile.w = Math.round(tile.image.width * scale)
        tile.h = Math.round(tile.image.height * scale)
        if (cellW) {
            tile.cellW = cellW
            tile.cellH = cellH
        }
    }
    const merged = { ...pick(spec, ["color", "textColor", "outlineColor", "fontSize", "strokeWidth", "font", "fontWeight", "palette"]), ...dropEmpty(style) }
    const out = await layoutSheet(rows, {
        gap: spec.gap ?? 4,
        background: spec.background ?? "white",
        captionPos: spec.captionPos ?? "tl",
        captionStyle: spec.captionStyle ?? "bar",
        title: spec.title,
        style: merged,
    })
    return { ...out, paths: all.map((tile) => tile.path) }
}

const chunk = (list, size) => Array.from({ length: Math.ceil(list.length / size) }, (_, index) => list.slice(index * size, (index + 1) * size))
const pick = (object, keys) => Object.fromEntries(keys.filter((key) => object[key] !== undefined).map((key) => [key, object[key]]))
const dropEmpty = (object) => Object.fromEntries(Object.entries(object).filter(([, value]) => value !== undefined && value !== null))

/** Bar text: one font size that fits every line into width (never bigger than size). */
function fitBarSize(texts, size, width, style) {
    let fitted = size
    for (const text of texts) {
        for (const line of String(text).split(/\n|\\n/)) {
            const measured = textWidth(line, size, style)
            if (measured > width) {
                fitted = Math.min(fitted, size * width / measured)
            }
        }
    }
    return Math.max(6, fitted)
}

const lineCount = (text) => String(text).split(/\n|\\n/).length

/** A filled bar with left-aligned text (no halo: the bar is the background). */
function barSvg(x, y, w, h, text, size, style, { fill, weight = 600 }) {
    const pad = size * 0.45
    const lines = String(text).split(/\n|\\n/)
    const textTop = y + (h - lines.length * size * 1.2) / 2
    return `<rect x="${num(x)}" y="${num(y)}" width="${num(w)}" height="${num(h)}" fill="${escapeXml(fill)}"/>` +
        lines.map((line, index) =>
            `<text x="${num(x + pad)}" y="${num(textTop + size * (0.95 + index * 1.2))}" font-size="${num(size)}" font-family="${escapeXml(style.font)}" ` +
            `font-weight="${weight}" fill="${escapeXml(style.barTextColor)}" stroke="none">${escapeXml(line)}</text>`
        ).join("")
}

/**
 * Lays rows of tiles out (each tile drawn at w x h, centred in its cell), with caption bars above tiles, a title bar
 * above each titled row, and a sheet title on top. Tile items are drawn in the tile's own pixels before scaling.
 * @param {Row[]} rows
 */
async function layoutSheet(rows, { gap, background, captionPos, captionStyle, title, style, columns = null }) {
    const base = { ...defaultStyle(1000, 1000, {}), ...dropEmpty(style) }
    base.barTextColor = style.barTextColor ?? "black"
    const barFill = style.barColor ?? "#ececec"
    const headFill = style.headColor ?? "#d4d4d4"
    const bars = captionStyle === "bar"
    for (const row of rows) {
        for (const tile of row.tiles) {
            tile.cellW = tile.cellW ?? tile.w
            tile.cellH = tile.cellH ?? tile.h
        }
    }
    const rowWidth = (row) => {
        const count = columns ?? row.tiles.length
        const cellW = row.tiles[0].cellW
        return columns ? count * cellW + (count - 1) * gap : row.tiles.reduce((total, tile) => total + tile.cellW, 0) + (row.tiles.length - 1) * gap
    }
    const width = Math.max(...rows.map(rowWidth))
    const smallestCell = Math.min(...rows.flatMap((row) => row.tiles.map((tile) => Math.min(tile.cellW, tile.cellH))))
    const captionSize = style.fontSize ?? Math.max(13, Math.round(smallestCell / 18))
    const anyCaption = rows.some((row) => row.tiles.some((tile) => tile.caption))
    const svg = []
    const overlayItems = []
    const panels = []
    let y = 0
    if (title) {
        const size = fitBarSize([title], Math.round(captionSize * 1.5), width - captionSize, base)
        const h = Math.round(lineCount(title) * size * 1.2 + size * 0.7)
        svg.push(barSvg(0, y, width, h, title, size, base, { fill: headFill, weight: 700 }))
        y += h + gap
    }
    for (const row of rows) {
        if (row.title) {
            const size = fitBarSize([row.title], Math.round(captionSize * 1.15), rowWidth(row) - captionSize, base)
            const h = Math.round(lineCount(row.title) * size * 1.2 + size * 0.6)
            svg.push(barSvg(0, y, rowWidth(row), h, row.title, size, base, { fill: headFill, weight: 700 }))
            y += h
        }
        let captionH = 0
        let captionFont = captionSize
        if (bars && anyCaption) {
            const lines = Math.max(1, ...row.tiles.map((tile) => tile.caption ? lineCount(tile.caption) : 1))
            captionFont = Math.min(...row.tiles.map((tile) => fitBarSize([tile.caption ?? ""], captionSize, tile.cellW - captionSize * 0.9, base)))
            captionH = Math.round(lines * captionFont * 1.2 + captionFont * 0.5)
        }
        const cellH = Math.max(...row.tiles.map((tile) => tile.cellH))
        let x = 0
        for (const tile of row.tiles) {
            if (captionH) {
                svg.push(barSvg(x, y, tile.cellW, captionH, tile.caption ?? "", captionFont, base, { fill: barFill }))
            }
            const panel = { x: x + Math.round((tile.cellW - tile.w) / 2), y: y + captionH + Math.round((cellH - tile.h) / 2), w: tile.w, h: tile.h }
            panels.push(panel)
            if (!bars && tile.caption) {
                overlayItems.push({ type: "label", text: tile.caption, pos: captionPos, bounds: panel, fontSize: defaultStyle(panel.w, panel.h, style).fontSize })
            }
            tile.panel = panel
            x += tile.cellW + gap
        }
        y += captionH + cellH + gap
    }
    const height = y - gap
    const canvas = createCanvas(width, height)
    const ctx = canvas.getContext("2d")
    ctx.fillStyle = background
    ctx.fillRect(0, 0, width, height)
    for (const tile of rows.flatMap((row) => row.tiles)) {
        // marks drawn in the image's own pixels, sized so they read at the size the tile is shown
        const shown = tile.w / tile.image.width
        const tileStyle = { fontSize: Math.round(captionSize * 0.9 / shown), strokeWidth: Math.max(3, captionSize / 11) / shown, ...dropEmpty(style) }
        const source = tile.items?.length ? await markup(tile.image, tile.items, tileStyle) : tile.image
        ctx.drawImage(source, tile.panel.x, tile.panel.y, tile.panel.w, tile.panel.h)
    }
    const body = svg.join("")
    const overlay = overlayItems.length ? overlaySvg(width, height, overlayItems, defaultStyle(width, height, style)) : null
    if (body) {
        drawSvg(ctx, `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}">${body}</svg>`, width, height)
    }
    if (overlay) {
        drawSvg(ctx, overlay, width, height)
    }
    const scales = rows.flatMap((row) => row.tiles.map((tile) => tile.w / tile.image.width))
    return { canvas, panels, scales }
}

// --- output ----------------------------------------------------------------------

const CRC_TABLE = (() => {
    const table = new Uint32Array(256)
    for (let n = 0; n < 256; n++) {
        let c = n
        for (let k = 0; k < 8; k++) {
            c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1
        }
        table[n] = c >>> 0
    }
    return table
})()

function crc32(bytes) {
    let c = 0xffffffff
    for (const byte of bytes) {
        c = CRC_TABLE[(c ^ byte) & 0xff] ^ (c >>> 8)
    }
    return (c ^ 0xffffffff) >>> 0
}

function pngChunk(type, body) {
    const out = new Uint8Array(12 + body.length)
    const view = new DataView(out.buffer)
    view.setUint32(0, body.length, false)
    out.set(new TextEncoder().encode(type), 4)
    out.set(body, 8)
    view.setUint32(8 + body.length, crc32(out.subarray(4, 8 + body.length)), false)
    return out
}

/** PNG by hand: Skia's encoder takes ~1 s for a 1280x800 frame, CompressionStream ~50 ms. RGB when opaque. */
async function encodePng(rgba, width, height) {
    let opaque = true
    for (let i = 3; i < rgba.length; i += 4) {
        if (rgba[i] !== 255) {
            opaque = false
            break
        }
    }
    const channels = opaque ? 3 : 4
    const stride = width * channels + 1
    const raw = new Uint8Array(height * stride)
    for (let y = 0; y < height; y++) {
        let at = y * stride + 1
        if (opaque) {
            for (let x = 0, i = y * width * 4; x < width; x++, i += 4) {
                raw[at++] = rgba[i]
                raw[at++] = rgba[i + 1]
                raw[at++] = rgba[i + 2]
            }
        } else {
            raw.set(rgba.subarray(y * width * 4, (y + 1) * width * 4), at)
        }
    }
    const header = new Uint8Array(13)
    const view = new DataView(header.buffer)
    view.setUint32(0, width, false)
    view.setUint32(4, height, false)
    header[8] = 8
    header[9] = opaque ? 2 : 6
    const stream = new Blob([raw]).stream().pipeThrough(new CompressionStream("deflate"))
    const idat = new Uint8Array(await new Response(stream).arrayBuffer())
    const parts = [new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), pngChunk("IHDR", header), pngChunk("IDAT", idat), pngChunk("IEND", new Uint8Array(0))]
    const png = new Uint8Array(parts.reduce((total, part) => total + part.length, 0))
    let at = 0
    for (const part of parts) {
        png.set(part, at)
        at += part.length
    }
    return png
}

/** Writes the canvas as png, jpg/jpeg or webp (by extension), optionally scaled. */
export async function save(canvas, path, { scale = 1, quality = 92 } = {}) {
    let out = canvas
    if (scale !== 1) {
        out = createCanvas(Math.max(1, Math.round(canvas.width * scale)), Math.max(1, Math.round(canvas.height * scale)))
        out.getContext("2d").drawImage(canvas, 0, 0, out.width, out.height)
    }
    const extension = path.toLowerCase().match(/\.([a-z]+)$/)?.[1] ?? "png"
    let bytes
    if (extension === "png") {
        const data = out.getContext("2d").getImageData(0, 0, out.width, out.height).data
        bytes = await encodePng(data, out.width, out.height)
    } else if (extension === "jpg" || extension === "jpeg") {
        bytes = out.encode("jpeg", quality)
    } else if (extension === "webp") {
        bytes = out.encode("webp", quality)
    } else {
        throw new Error(`markup_image: can't write .${extension} (png, jpg, jpeg, webp)`)
    }
    Deno.writeFileSync(path, bytes)
    return { width: out.width, height: out.height }
}

// --- cli parsing ---------------------------------------------------------------------

/** "a,b,c:red" -> { fields: ["a","b","c"], color: "red" }; text after the numbers keeps its commas. */
export function parseItemSpec(spec, numberCount, what) {
    let body = spec
    let color
    const colon = spec.lastIndexOf(":")
    if (colon !== -1 && isColor(spec.slice(colon + 1))) {
        color = spec.slice(colon + 1).trim()
        body = spec.slice(0, colon)
    }
    const parts = body.split(",")
    const numbers = parts.slice(0, numberCount).map(Number)
    if (parts.length < numberCount || numbers.some((each) => !Number.isFinite(each))) {
        throw new Error(`markup_image: ${what} wants ${numberCount} numbers, got ${JSON.stringify(spec)}`)
    }
    const text = parts.length > numberCount ? parts.slice(numberCount).join(",") : undefined
    return { numbers, text, color }
}

function itemsFromOptions(options) {
    const items = []
    const box = (spec, labelled) => {
        const { numbers: [a, b, c, d], text, color } = parseItemSpec(spec, 4, labelled ? "--box-label" : "--box")
        const corners = options.xyxy ? { x1: a, y1: b, x2: c, y2: d } : { x: a, y: b, w: c, h: d }
        items.push({ type: "box", ...corners, label: text, color })
    }
    for (const spec of options.box ?? []) {
        box(spec, false)
    }
    for (const spec of options.boxLabel ?? []) {
        box(spec, true)
    }
    for (const spec of options.point ?? []) {
        const { numbers: [x, y], text, color } = parseItemSpec(spec, 2, "--point")
        items.push({ type: "point", x, y, label: text, color })
    }
    for (const spec of options.circle ?? []) {
        const { numbers: [cx, cy, r], text, color } = parseItemSpec(spec, 3, "--circle")
        items.push({ type: "circle", cx, cy, r, label: text, color })
    }
    for (const spec of options.arrow ?? []) {
        const { numbers: [x1, y1, x2, y2], text, color } = parseItemSpec(spec, 4, "--arrow")
        items.push({ type: "arrow", x1, y1, x2, y2, label: text, color })
    }
    for (const text of options.label ?? []) {
        items.push({ type: "label", text, pos: options.labelPos })
    }
    return items
}

async function readSpec(path) {
    const parsed = JSON.parse(path === "-" ? await new Response(Deno.stdin.readable).text() : Deno.readTextFileSync(path))
    const list = Array.isArray(parsed) ? parsed : parsed.items ?? []
    if (!Array.isArray(parsed) && parsed.label) {
        list.push({ type: "label", text: parsed.label, pos: parsed.labelPos })
    }
    return list
}

function styleFromOptions(options) {
    return {
        color: options.color,
        textColor: options.textColor,
        outlineColor: options.outlineColor,
        fontSize: options.fontSize,
        strokeWidth: options.strokeWidth,
        font: options.font,
        fontWeight: options.fontWeight,
        palette: options.palette,
    }
}

const panelReport = (paths, panels, scales, scale) =>
    panels.map((p, i) =>
        `  ${paths[i]}: x=${Math.round(p.x * scale)} y=${Math.round(p.y * scale)} w=${Math.round(p.w * scale)} h=${Math.round(p.h * scale)}` +
        (scales ? ` (${num(scales[i] * scale)} sheet px per image px)` : "")
    ).join("\n")

const defaultOutput = (input, suffix) => input.replace(/\.[^./]+$/, "") + `_${suffix}.png`

function report(path, size, extra = "") {
    console.error(`wrote ${path} (${size.width}x${size.height})${extra}`)
}

async function readSvgArgument(svg) {
    if (svg === undefined) {
        return null
    }
    if (svg === "-") {
        return await new Response(Deno.stdin.readable).text()
    }
    if (svg.trim().startsWith("<")) {
        return svg
    }
    return Deno.readTextFileSync(svg)
}

/** The item options (shared by the main command and `--tile N` sections). */
const itemOptions = (command) => command
    .option("--label <text:string>", "Caption for the whole image (repeatable; \\n for new lines)", { collect: true })
    .option("--label-pos <pos:string>", "tl, tc, tr, bl, bc, br", { default: "tl" })
    .option("--box <x_y_w_h:string>", "Bounding box: x,y,w,h[:color] (repeatable)", { collect: true })
    .option("--box-label <x_y_w_h_text:string>", "Bounding box with text above it: x,y,w,h,text[:color] (repeatable)", { collect: true })
    .option("--xyxy", "Read --box/--box-label numbers as x1,y1,x2,y2 corners instead of x,y,w,h")
    .option("--point <x_y_text:string>", "Dot with text beside it: x,y[,text][:color] (repeatable)", { collect: true })
    .option("--circle <cx_cy_r_text:string>", "Circle outline: cx,cy,r[,text][:color] (repeatable)", { collect: true })
    .option("--arrow <x1_y1_x2_y2_text:string>", "Arrow pointing at x2,y2, text at the tail: x1,y1,x2,y2[,text][:color] (repeatable)", { collect: true })
    .option("--spec <file:string>", "Items as JSON: [{type: box|point|circle|arrow|label|text|svg, ...}] (- for stdin)")

const styleOptions = (command) => command
    .option("-o, --output <path:string>", "Output .png, .jpg/.jpeg or .webp (default: <first image>_marked.png / _concat.png / _grid.png)")
    .option("--color <color:string>", "Default shape color (default #ff3b30); per item: --box 1,2,3,4:blue")
    .option("--palette", "Give each item without its own color the next of 10 distinct colors")
    .option("--text-color <color:string>", "Text fill (default black)")
    .option("--outline-color <color:string>", "Text halo and shape outline (default white)")
    .option("--font-size <px:number>", "Text size in image px (default: shorter side / 28; sheet captions: tile's shorter side / 18)")
    .option("--stroke-width <px:number>", "Shape line width in image px (default: shorter side / 320, min 2)")
    .option("--font <family:string>", "Inter (default), JetBrains Mono, or Times New Roman (when installed)")
    .option("--font-weight <weight:number>", "Text weight (default 600; 400 = regular)")
    .option("--scale <factor:number>", "Scale the final image (e.g. 0.5)", { default: 1 })
    .option("--quality <q:number>", "jpg/webp quality", { default: 92 })

const layoutOptions = (command) => styleOptions(command)
    .option("--gap <px:number>", "Space between images", { default: 4 })
    .option("--background <color:string>", "Gap / letterbox color", { default: "white" })
    .option("--captions <list:string>", "Comma-separated caption per image")
    .option("--caption <text:string>", "Caption for the next image (repeatable; use instead of --captions when captions have commas)", { collect: true })
    .option("--caption-style <style:string>", "bar (a strip above each image, default) or overlay (text on the image)", { default: "bar" })
    .option("--caption-pos <pos:string>", "Where overlay captions go: tl, tc, tr, bl, bc, br", { default: "tl" })
    .option("--title <text:string>", "Title bar across the top of the sheet")
    .option("--bar-color <color:string>", "Caption bar color (default #ececec)")
    .option("--head-color <color:string>", "Title and row-title bar color (default #d4d4d4)")
    .option("--tile <n:number>", "Item options right after --tile N (--box, --arrow, ... in that image's own pixels) mark up image N (1 = first); repeatable")

const captionsOf = (options) => options.caption?.length ? options.caption : options.captions ? options.captions.split(",") : []

const sheetStyle = (options) => ({ ...styleFromOptions(options), barColor: options.barColor, headColor: options.headColor })

/** Items from the main command's item options (spec, flags, svg). */
async function itemsOf(options, svgArgument) {
    const items = [
        ...(options.spec ? await readSpec(options.spec) : []),
        ...itemsFromOptions(options),
    ]
    const svg = await readSvgArgument(svgArgument)
    if (svg) {
        items.push({ type: "svg", svg })
    }
    return items
}

const TILE_FLAGS = new Set(["--xyxy", "--palette"])
const TILE_VALUES = new Set(["--label", "--label-pos", "--box", "--box-label", "--point", "--circle", "--arrow", "--spec", "--svg", "--color", "--text-color", "--outline-color", "--font-size", "--stroke-width"])

/** Pulls `--tile N <item options...>` sections out of concat/grid args: [rest, Map(index -> args)]. */
export function splitTileArgs(args) {
    const rest = []
    const tiles = new Map()
    for (let i = 0; i < args.length; i++) {
        const tileMatch = args[i].match(/^--tile(?:=(.*))?$/)
        if (!tileMatch) {
            rest.push(args[i])
            continue
        }
        const value = tileMatch[1] ?? args[++i]
        const index = Number(value)
        if (!Number.isInteger(index) || index < 1) {
            throw new Error(`markup_image: --tile wants an image number from 1, got ${JSON.stringify(value)}`)
        }
        const section = tiles.get(index - 1) ?? []
        while (i + 1 < args.length) {
            const [flag] = args[i + 1].split("=")
            if (TILE_FLAGS.has(flag)) {
                section.push(args[++i])
            } else if (TILE_VALUES.has(flag)) {
                section.push(args[++i])
                if (!args[i].includes("=")) {
                    section.push(args[++i])
                }
            } else {
                break
            }
        }
        tiles.set(index - 1, section)
    }
    return [rest, tiles]
}

/** Items for each tile from its `--tile` section. */
async function tileItemsOf(tileArgs) {
    const out = []
    for (const [index, args] of tileArgs) {
        let parsed = null
        await itemOptions(new Command())
            .option("--svg <svg:string>", "svg string or file")
            .option("--color <color:string>", "")
            .option("--palette", "")
            .option("--text-color <color:string>", "")
            .option("--outline-color <color:string>", "")
            .option("--font-size <px:number>", "")
            .option("--stroke-width <px:number>", "")
            .noExit()
            .action((options) => {
                parsed = options
            })
            .parse(args)
        const items = await itemsOf(parsed, parsed.svg)
        const style = dropEmpty(styleFromOptions(parsed))
        out[index] = items.map((item) => ({ ...pick(style, ["color", "textColor", "outlineColor", "fontSize", "strokeWidth"]), ...item }))
        if (parsed.palette) {
            out[index].forEach((item, itemIndex) => {
                item.color = item.color ?? PALETTE[itemIndex % PALETTE.length]
            })
        }
    }
    return out
}

const concatCommand = (tileArgs) => layoutOptions(new Command())
    .description("Put images side by side (-d h, common height) or stacked (-d v, common width), captions in bars above them")
    .arguments("<images...:string>")
    .option("-d, --dir <dir:string>", "h or v", { default: "h" })
    .option("--size <px:number>", "Common height (h) or width (v); default the largest")
    .example("real | before | after", "dtk markup_image concat real.jpg before.png after.png --captions real,before,after --tile 3 --arrow 900,200,700,350,'roof too low' -o cmp.jpg")
    .action(async (options, ...paths) => {
        const images = await Promise.all(paths.map(loadImage))
        const { canvas, panels, scales } = await concat(images, {
            dir: options.dir, gap: options.gap, background: options.background, size: options.size, captions: captionsOf(options),
            captionPos: options.captionPos, captionStyle: options.captionStyle, title: options.title, tileItems: await tileItemsOf(tileArgs), style: sheetStyle(options),
        })
        const output = options.output ?? defaultOutput(paths[0], "concat")
        report(output, await save(canvas, output, options), "\n" + panelReport(paths, panels, scales, options.scale))
    })

const gridCommand = (tileArgs) => layoutOptions(new Command())
    .description("Put images in a grid (row by row), each fit into a cell and centred, captions in bars above them")
    .arguments("<images...:string>")
    .option("--cols <n:number>", "Columns (default: ceil(sqrt(count)))")
    .option("--cell <size:string>", "Cell size (default: the first image's size)")
    .option("--row-title <text:string>", "Title bar above the next row (repeatable)", { collect: true })
    .example("3x2 with captions", "dtk markup_image grid --cols 3 a.png b.png c.png d.png e.png f.png --captions a,b,c,d,e,f -o grid.png")
    .action(async (options, ...paths) => {
        const images = await Promise.all(paths.map(loadImage))
        const cell = options.cell ? options.cell.toLowerCase().split("x").map(Number) : null
        const { canvas, panels, scales } = await grid(images, {
            cols: options.cols, gap: options.gap, background: options.background, cell, captions: captionsOf(options), captionPos: options.captionPos,
            captionStyle: options.captionStyle, rowTitles: options.rowTitle ?? [], title: options.title, tileItems: await tileItemsOf(tileArgs), style: sheetStyle(options),
        })
        const output = options.output ?? defaultOutput(paths[0], "grid")
        report(output, await save(canvas, output, options), "\n" + panelReport(paths, panels, scales, options.scale))
    })

/** Runs one sheet spec (an object) and writes it. */
async function runSheet(spec, baseDir, options) {
    const { canvas, panels, scales, paths } = await sheet(spec, { baseDir, style: sheetStyle(options) })
    const output = options.output ?? spec.output ?? "sheet.png"
    const resolved = output.startsWith("/") || options.output ? output : `${baseDir}/${output}`
    const saveOptions = { scale: options.scale !== 1 ? options.scale : spec.scale ?? 1, quality: spec.quality ?? options.quality }
    report(resolved, await save(canvas, resolved, saveOptions), "\n" + panelReport(paths, panels, scales, saveOptions.scale))
}

const sheetCommand = () => styleOptions(new Command())
    .description(
        "A whole comparison sheet from JSON: {title, rows: [{title, tiles: [...]}]} or {tiles: [...], cols}. A tile is \"path\" or\n" +
            "{image, caption, items: [...]} with items (as in --spec) in that image's own pixels. Tiles scale to a common height\n" +
            "(height, default the first image's) or fit cell [w, h]. Also: gap, background, captionStyle (bar|overlay), output,\n" +
            "scale, quality, fontSize, color. Paths are relative to the spec file. - reads stdin.",
    )
    .arguments("<spec:string>")
    .example("real | sim per view", "dtk markup_image sheet sheet.json -o sheet.jpg")
    .action(async (options, specPath) => {
        const text = specPath === "-" ? await new Response(Deno.stdin.readable).text() : Deno.readTextFileSync(specPath)
        const baseDir = specPath === "-" ? "." : specPath.includes("/") ? specPath.replace(/\/[^/]*$/, "") : "."
        await runSheet(JSON.parse(text), baseDir, options)
    })

/** A fresh command tree (cliffy keeps parsed state on it, so batch builds one per job). */
const mainCommand = (tileArgs = new Map()) => itemOptions(styleOptions(new Command()))
    .name("markup_image")
    .description(
        "Draw on an image. The SVG overlay's viewBox is the image's pixel size, so SVG coordinates are image pixels:\n" +
            "(x, y) is the top-left corner of pixel (x, y). Text is black with a white halo unless told otherwise.\n" +
            "[svg] is an svg string, a .svg file, or - for stdin: a fragment (<rect .../>) or a whole <svg>.",
    )
    .arguments("<image:string> [svg:string]")
    .option("--ruler [step:number]", "Numbered grid lines every step px (default ~1/8 of the shorter side), to read coordinates off")
    .option("--info", "Print the image's size and exit")
    .example("boxes", "dtk markup_image photo.jpg --box 120,80,200,150 --box-label 400,60,180,220,person:blue -o out.png")
    .example("svg overlay", `dtk markup_image photo.jpg '<rect x="10" y="10" width="50" height="40" fill="none" stroke="lime"/>'`)
    .example("find coordinates", "dtk markup_image photo.jpg --ruler -o ruler.png")
    .action(async (options, imagePath, svgArgument) => {
        const image = await loadImage(imagePath)
        if (options.info) {
            console.log(`${image.width}x${image.height}`)
            return
        }
        const canvas = await markup(image, await itemsOf(options, svgArgument), styleFromOptions(options), { ruler: options.ruler ?? 0 })
        const output = options.output ?? defaultOutput(imagePath, "marked")
        report(output, await save(canvas, output, options))
    })
    .command("concat", concatCommand(tileArgs))
    .command("grid", gridCommand(tileArgs))
    .command("sheet", sheetCommand())
    .command("batch", batchCommand())

/** Parses and runs one command line (concat/grid get their --tile sections split off first). */
async function run(args, { exit = true } = {}) {
    const [rest, tileArgs] = ["concat", "grid"].includes(args[0]) ? splitTileArgs(args) : [args, new Map()]
    const command = mainCommand(tileArgs)
    await (exit ? command : command.noExit()).parse(rest)
}

function batchCommand() {
    return new Command()
        .description(
            "Run many jobs in one process, so each costs only its own work (no startup). One job per line of <jobs>: a JSON array of\n" +
                "the arguments you would give markup_image (\"concat\"/\"grid\"/\"sheet\" first for those), or a sheet spec object. - reads stdin.",
        )
        .arguments("<jobs:string>")
        .example("two frames", `printf '%s\\n' '["a.jpg","--box","10,10,50,50","-o","a_out.png"]' '["concat","a_out.png","b.jpg","-o","ab.png"]' | dtk markup_image batch -`)
        .action(async (_options, jobsPath) => {
            const text = jobsPath === "-" ? await new Response(Deno.stdin.readable).text() : Deno.readTextFileSync(jobsPath)
            const lines = text.split("\n").map((line) => line.trim()).filter((line) => line && !line.startsWith("#"))
            let failed = 0
            for (const [index, line] of lines.entries()) {
                try {
                    const job = JSON.parse(line)
                    if (Array.isArray(job) && job[0] !== "batch") {
                        await run(job.map(String), { exit: false })
                    } else if (job && typeof job === "object" && !Array.isArray(job)) {
                        await runSheet(job, ".", { scale: 1, quality: 92 })
                    } else {
                        throw new Error("a job is a JSON array of markup_image arguments or a sheet spec object")
                    }
                } catch (error) {
                    failed += 1
                    console.error(`job ${index + 1}: ${error.message}`)
                }
            }
            if (failed) {
                throw new Error(`markup_image: ${failed} of ${lines.length} jobs failed`)
            }
        })
}

if (import.meta.main) {
    try {
        await run(Deno.args)
    } catch (error) {
        console.error(error.message)
        Deno.exit(1)
    }
}
