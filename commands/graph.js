import { Command } from "jsr:@cliffy/command@1.0.0-rc.7"
import { DtkError } from "../errors.js"
import { toolsByName } from "../registry.js"
import { runPython } from "../python.js"
import { cacheDir, ensureDownloaded } from "../tool_store.js"
import { dim } from "../style.js"

// The blueprint is read by blueprint_graph.py (the same reading `dtk run` and
// constellation use); the page in ../graph/ draws it with the data inlined, so
// the one html file opens anywhere, offline included, except for its layout library.

async function blueprintGraph(name) {
    const tool = toolsByName["blueprint_graph"]
    const { code, stdout } = await runPython({
        script: await ensureDownloaded(tool),
        args: [name],
        needsDimosModule: tool.needsDimosModule,
        capture: true,
    })
    let graph = null
    try {
        // libraries print banners on stdout (pygame) before the json line
        graph = JSON.parse(stdout.split("\n").findLast((line) => line.startsWith("{")))
    } catch {
        // reported below
    }
    if (code !== 0 || graph === null || graph.unknown) {
        throw new DtkError(`dtk graph: could not read blueprint ${name} (is it in this dimos checkout? \`dimos list\`)`)
    }
    return graph
}

export default new Command()
    .name("graph")
    .description("Draw a blueprint's modules, topics and calls as an interactive html page")
    .arguments("<blueprint:string>")
    .option("-o, --out <file:string>", "Where to write the page (default ~/.cache/dtk/graph/<blueprint>.html)")
    .option("--json", "Print the graph data instead of writing a page")
    .option("--no-open", "Do not open the page in a browser")
    .example("a robot", "dtk graph unitree-go2-agentic")
    .action(async (options, name) => {
        const graph = await blueprintGraph(name)
        if (options.json) {
            console.log(JSON.stringify(graph, null, 1))
            return
        }
        // fetch reads file: and https: alike, so this works from a checkout or a remote install
        const template = await (await fetch(new URL("../graph/index.html", import.meta.url))).text()
        // `</` inside the json would end the script tag early
        const data = JSON.stringify(graph).replaceAll("</", "<\\/")
        const page = template.replace("/*GRAPH_DATA*/", () => data)
        const out = options.out ?? `${cacheDir}/graph/${name}.html`
        Deno.mkdirSync(out.replace(/\/[^/]*$/, "") || ".", { recursive: true })
        Deno.writeTextFileSync(out, page)
        console.log(out)
        const topics = new Set(graph.edges.map((edge) => edge.topic))
        console.log(dim(`${Object.keys(graph.modules).length} modules, ${topics.size} topics, ${graph.refs?.filter((ref) => ref.target).length ?? 0} calls`))
        if (options.open) {
            const opener = Deno.build.os === "darwin" ? "open" : "xdg-open"
            await new Deno.Command(opener, { args: [out], stdout: "null", stderr: "null" }).output()
        }
    })
