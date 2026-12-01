import { Command } from "jsr:@cliffy/command@1.0.0-rc.7"
import { DtkError } from "../errors.js"
import { toolsByName } from "../registry.js"
import { runPython } from "../python.js"
import { cacheDir, ensureDownloaded } from "../tool_store.js"
import { dim } from "../style.js"

// The blueprints are read by blueprint_graph.py (like `dtk run`); each page is ../graph/index.html with its data inlined.

async function blueprintGraphs(target) {
    const tool = toolsByName["blueprint_graph"]
    const file = target.replace(/:[^/:]*$/, "")
    const { code, stdout, stderr } = await runPython({
        script: await ensureDownloaded(tool),
        args: [target],
        // the environment of the repo the file is in
        startPaths: [file],
        needsDimosModule: tool.needsDimosModule,
        capture: true,
    })
    let result = null
    try {
        // libraries print banners on stdout (pygame) before the json line
        result = JSON.parse(stdout.split("\n").findLast((line) => line.startsWith("{")))
    } catch {
        // reported below
    }
    if (code !== 0 || !result || result.unknown || !result.graphs?.length) {
        const why = (stderr ?? "").split("\n").findLast((line) => /^blueprint_graph:|Error/.test(line))
        throw new DtkError(`dtk graph: no blueprints read from ${target}${why ? `: ${why}` : ""}`)
    }
    return result
}

export default new Command()
    .name("graph")
    .description("Draw the blueprints in a python file (modules, topics, calls) as interactive html pages")
    .arguments("<file:string>")
    .option("-o, --out <file:string>", "Where to write the page, when there's one blueprint (default ~/.cache/dtk/graph/<file>.<blueprint>.html)")
    .option("--json", "Print the graph data instead of writing pages")
    .option("--no-open", "Do not open the pages in a browser")
    .example("every blueprint in a file", "dtk graph dimos/robot/unitree/go2/blueprints/agentic/unitree_go2_agentic.py")
    .example("one of them (underscore names too)", "dtk graph dimos/robot/unitree/g1/blueprints/agentic/_agentic_skills.py:_agentic_skills")
    .action(async (options, target) => {
        const { file, graphs } = await blueprintGraphs(target)
        if (options.json) {
            console.log(JSON.stringify({ file, graphs }, null, 1))
            return
        }
        if (options.out && graphs.length > 1) {
            throw new DtkError(`dtk graph: ${file} has ${graphs.length} blueprints (${graphs.map((graph) => graph.blueprint).join(", ")}); pick one with ${target}:<name> to use --out`)
        }
        // fetch reads file: and https: alike, so this works from a checkout or a remote install
        const template = await (await fetch(new URL("../graph/index.html", import.meta.url))).text()
        const stem = file.split("/").pop().replace(/\.py$/, "")
        for (const graph of graphs) {
            if (graph.unknown) {
                console.log(`${graph.blueprint}: could not be read: ${graph.error ?? "unknown error"}`)
                continue
            }
            // `</` inside the json would end the script tag early
            const page = template.replace("/*GRAPH_DATA*/", () => JSON.stringify(graph).replaceAll("</", "<\\/"))
            const out = options.out ?? `${cacheDir}/graph/${stem}.${graph.blueprint}.html`
            Deno.mkdirSync(out.replace(/\/[^/]*$/, "") || ".", { recursive: true })
            Deno.writeTextFileSync(out, page)
            const topics = new Set(graph.edges.map((edge) => edge.topic))
            console.log(`${out}  ${dim(`${graph.blueprint}: ${Object.keys(graph.modules).length} modules, ${topics.size} topics, ${graph.refs?.filter((ref) => ref.target).length ?? 0} calls`)}`)
            if (options.open) {
                const opener = Deno.build.os === "darwin" ? "open" : "xdg-open"
                await new Deno.Command(opener, { args: [out], stdout: "null", stderr: "null" }).output()
            }
        }
    })
