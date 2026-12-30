import { toolsByName } from "../../registry.js"

Deno.test("calibration download includes all runtime modules", async () => {
    const files = new Set(toolsByName.data_calibrate.extraFiles)
    for await (const entry of Deno.readDir(new URL(".", import.meta.url))) {
        if (entry.isFile && entry.name.endsWith(".py") && !entry.name.startsWith("test_")) {
            const path = `tools/calibration/${entry.name}`
            if (!files.delete(path)) throw new Error(`Missing from calibration download: ${path}`)
        }
    }
    if (files.size) throw new Error(`Unexpected calibration imports: ${[...files].join(", ")}`)
})
