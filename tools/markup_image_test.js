// deno test -A tools/markup_image_test.js
import { assert, assertEquals } from "jsr:@std/assert@1"
import { concat, grid, markup, parseItemSpec, sheet, skia, splitTileArgs } from "./markup_image.js"

const { createCanvas } = await skia()

function blank(width, height, color = "#808080") {
    const canvas = createCanvas(width, height)
    const ctx = canvas.getContext("2d")
    ctx.fillStyle = color
    ctx.fillRect(0, 0, width, height)
    return canvas
}

const pixel = (canvas, x, y) => [...canvas.getContext("2d").getImageData(x, y, 1, 1).data]
const near = (got, want, tolerance = 12) => want.every((value, index) => Math.abs(got[index] - value) <= tolerance)

Deno.test("a box's edge is drawn in its color on the pixel it names, with the white halo just outside", async () => {
    const out = await markup(blank(200, 200), [{ type: "box", x: 50, y: 50, w: 100, h: 100, color: "#ff0000" }], { strokeWidth: 4 })
    assert(near(pixel(out, 100, 50), [255, 0, 0, 255]), `top edge ${pixel(out, 100, 50)}`)
    assert(near(pixel(out, 50, 100), [255, 0, 0, 255]), `left edge ${pixel(out, 50, 100)}`)
    assert(near(pixel(out, 100, 46), [255, 255, 255, 255]), `halo ${pixel(out, 100, 46)}`)
    assert(near(pixel(out, 100, 100), [128, 128, 128, 255]), "inside untouched")
})

Deno.test("svg coordinates are image pixels", async () => {
    const out = await markup(blank(300, 120), [{ type: "svg", svg: '<rect x="10" y="20" width="1" height="1" fill="#00ff00"/>' }])
    assert(near(pixel(out, 10, 20), [0, 255, 0, 255], 2))
    assert(near(pixel(out, 11, 20), [128, 128, 128, 255], 2))
    assert(near(pixel(out, 10, 21), [128, 128, 128, 255], 2))
})

Deno.test("a whole-image label is black text in a white halo", async () => {
    const out = await markup(blank(400, 200), [{ type: "label", text: "HELLO WORLD" }])
    const data = out.getContext("2d").getImageData(0, 0, 200, 40).data
    let black = 0
    let white = 0
    for (let i = 0; i < data.length; i += 4) {
        black += data[i] < 30 && data[i + 1] < 30 && data[i + 2] < 30 ? 1 : 0
        white += data[i] > 225 && data[i + 1] > 225 && data[i + 2] > 225 ? 1 : 0
    }
    assert(black > 50 && white > 50, `black ${black}, white ${white}`)
})

Deno.test("grid and concat sizes", async () => {
    const five = Array.from({ length: 5 }, () => blank(100, 50))
    const { canvas: gridded } = await grid(five, { cols: 3, gap: 4, captions: ["a", "b", "c", "d", "e"], captionStyle: "overlay" })
    assertEquals([gridded.width, gridded.height], [308, 104])
    const { canvas: joined, panels } = await concat([blank(100, 50), blank(50, 100)], { dir: "h", gap: 4 })
    assertEquals([joined.width, joined.height], [254, 100])
    assertEquals(panels[1], { x: 204, y: 0, w: 50, h: 100 })
    const { canvas: stacked } = await concat([blank(100, 50), blank(50, 100)], { dir: "v", gap: 0 })
    assertEquals([stacked.width, stacked.height], [100, 250])
})

Deno.test("item specs: text keeps commas and colons, a trailing color is split off", () => {
    assertEquals(parseItemSpec("1,2,3,4,car: 0.9:blue", 4, "box"), { numbers: [1, 2, 3, 4], text: "car: 0.9", color: "blue" })
    assertEquals(parseItemSpec("1,2,3,4,a,b", 4, "box"), { numbers: [1, 2, 3, 4], text: "a,b", color: undefined })
    assertEquals(parseItemSpec("5,6:#0af", 2, "point"), { numbers: [5, 6], text: undefined, color: "#0af" })
})

Deno.test("caption bars sit above the tiles, not on them, and a title bar above everything", async () => {
    const { canvas, panels } = await concat([blank(200, 100), blank(200, 100)], { gap: 4, captions: ["real", "sim"], title: "vf20" })
    assert(panels[0].y > 0, `tile starts below the bars, at ${panels[0].y}`)
    assertEquals(canvas.height, panels[0].y + 100)
    assertEquals(panels[1].y, panels[0].y)
    assert(near(pixel(canvas, 100, panels[0].y + 50), [128, 128, 128, 255]), "tile untouched by its caption")
    assert(near(pixel(canvas, 199, panels[0].y - 2), [236, 236, 236, 255]), `caption bar ${pixel(canvas, 199, panels[0].y - 2)}`)
})

Deno.test("tile items are in the tile's own pixels, before it is scaled into the sheet", async () => {
    const big = blank(400, 200)
    const { canvas, panels } = await concat([blank(100, 50), big], {
        gap: 0,
        size: 50,
        tileItems: [undefined, [{ type: "svg", svg: '<rect x="200" y="100" width="20" height="20" fill="#00ff00"/>' }]],
    })
    // 400x200 -> 100x50: image pixel (210, 110) lands at sheet (100 + 52.5, 27.5)
    assert(near(pixel(canvas, panels[1].x + 52, panels[1].y + 27), [0, 255, 0, 255], 4), `${pixel(canvas, panels[1].x + 52, panels[1].y + 27)}`)
    assert(near(pixel(canvas, panels[1].x + 40, panels[1].y + 27), [128, 128, 128, 255], 4))
})

Deno.test("--tile sections are split off and stop at the first non-item option", () => {
    const [rest, tiles] = splitTileArgs(["concat", "a.jpg", "b.jpg", "--tile", "2", "--box", "1,2,3,4", "--xyxy", "--arrow=1,2,3,4,x", "-o", "out.png", "--tile=1", "--label", "hi"])
    assertEquals(rest, ["concat", "a.jpg", "b.jpg", "-o", "out.png"])
    assertEquals(tiles.get(1), ["--box", "1,2,3,4", "--xyxy", "--arrow=1,2,3,4,x"])
    assertEquals(tiles.get(0), ["--label", "hi"])
})

Deno.test("a sheet spec lays rows out at a common height with row titles", async () => {
    const dir = Deno.makeTempDirSync()
    const { createCanvas } = await skia()
    for (const [name, w, h] of [["a.png", 200, 100], ["b.png", 100, 100]]) {
        const canvas = createCanvas(w, h)
        canvas.getContext("2d").fillRect(0, 0, w, h)
        Deno.writeFileSync(`${dir}/${name}`, canvas.encode("png"))
    }
    const { canvas, panels } = await sheet({ height: 50, gap: 2, rows: [{ title: "row 1", tiles: [{ image: "a.png", caption: "a" }, "b.png"] }] }, { baseDir: dir })
    assertEquals(panels.map((p) => [p.w, p.h]), [[100, 50], [50, 50]])
    assertEquals(panels[1].x, 102)
    assertEquals(canvas.width, 152)
    Deno.removeSync(dir, { recursive: true })
})
