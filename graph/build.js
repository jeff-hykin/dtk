// Rebuilds graph/index.html (dtk graph's page template) from graph/src against a dimos-react checkout:
//     deno run -A graph/build.js ~/repos/dimos-react
// The page is dimos-react's BlueprintGraph bundled into one file, so dtk graph only has to inline the data.
import $ from "jsr:@david/dax@0.42.0"

const reactRepo = $.path(Deno.args[0] ?? `${Deno.env.get("HOME")}/repos/dimos-react`).resolve()
const here = $.path(import.meta.dirname)
const staging = reactRepo.join(".dtk_graph_build")
await staging.remove({ recursive: true }).catch(() => {})
await $`cp -R ${here.join("src")} ${staging}`
staging.join("vite.config.ts").writeTextSync(`
import { defineConfig } from "vite"
import react from "@vitejs/plugin-react"
import { viteSingleFile } from "vite-plugin-singlefile"
export default defineConfig({
    root: ${JSON.stringify(staging.toString())},
    plugins: [react(), viteSingleFile()],
    resolve: { alias: [
        { find: /^dimos-react\\/graph$/, replacement: ${JSON.stringify(reactRepo.join("src/graph.ts").toString())} },
        { find: /^dimos-react$/, replacement: ${JSON.stringify(reactRepo.join("src/index.ts").toString())} },
    ] },
    build: { outDir: "dist", emptyOutDir: true, target: "es2022" },
})
`)
try {
    // node, not deno: vite 8 needs node:util APIs the pinned deno lacks
    await $`${reactRepo.join("node_modules/.bin/vite")} build --config ${staging.join("vite.config.ts")}`.cwd(reactRepo)
    await staging.join("dist/index.html").copyFile(here.join("index.html"))
    const commit = (await $`git -C ${reactRepo} rev-parse --short HEAD`.text()).trim()
    console.log(`graph/index.html rebuilt from dimos-react ${commit}`)
} finally {
    await staging.remove({ recursive: true })
}
