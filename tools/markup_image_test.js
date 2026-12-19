// deno test -A tools/markup_image_test.js
import { assert, assertEquals } from "jsr:@std/assert@1"
import { createCanvas } from "jsr:@gfx/canvas@0.5.8"
import { concat, grid, markup, parseItemSpec } from "./markup_image.js"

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
    const { canvas: gridded } = await grid(five, { cols: 3, gap: 4, captions: ["a", "b", "c", "d", "e"] })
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
