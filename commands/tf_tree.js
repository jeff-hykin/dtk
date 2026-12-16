import { Command } from "jsr:@cliffy/command@1.0.0-rc.7"
import { DtkError } from "../errors.js"
import { toolsByName } from "../registry.js"
import { runPython } from "../python.js"
import { cacheDir, ensureDownloaded } from "../tool_store.js"
import { dim } from "../style.js"

// The trees are read by tools/tf_tree.py from what modules declare (nothing runs); the page is ../tf_tree/index.html with them inlined.

async function blueprintTrees(target) {
    const tool = toolsByName["blueprint_tf"]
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
    if (code !== 0 || !result || result.unknown || !result.blueprints?.length) {
        const why = (stderr ?? "").split("\n").findLast((line) => /^tf_tree:|Error/.test(line))
        throw new DtkError(`dtk tf_tree: no blueprints read from ${target}${why ? `: ${why}` : ""}`)
    }
    return result
}

export default new Command()
    .name("tf_tree")
    .description("Draw the tf tree the blueprints in a python file declare (pick their choices on the page); nothing is run")
    .arguments("<file:string>")
    .option("-o, --out <file:string>", "Where to write the page (default ~/.cache/dtk/tf_tree/<file>.html)")
    .option("--json", "Print the trees instead of writing the page")
    .option("--no-open", "Do not open the page in a browser")
    .example("every blueprint in a file, every combination of its choices", "dtk tf_tree dimos/packages/m20/blueprints/m20.py")
    .example("one of them (underscore names too)", "dtk tf_tree dimos/packages/m20/blueprints/m20.py:_m20_sim")
    .action(async (options, target) => {
        const result = await blueprintTrees(target)
        if (options.json) {
            console.log(JSON.stringify(result, null, 1))
            return
        }
        // fetch reads file: and https: alike, so this works from a checkout or a remote install
        const template = await (await fetch(new URL("../tf_tree/index.html", import.meta.url))).text()
        // `</` inside the json would end the script tag early
        const page = template.replace("/*TF_DATA*/", () => JSON.stringify(result).replaceAll("</", "<\\/"))
        const stem = result.file.split("/").pop().replace(/\.py$/, "")
        const name = target.includes(".py:") ? `${stem}.${target.split(".py:").pop()}` : stem
        const out = options.out ?? `${cacheDir}/tf_tree/${name}.html`
        Deno.mkdirSync(out.replace(/\/[^/]*$/, "") || ".", { recursive: true })
        Deno.writeTextFileSync(out, page)
        console.log(out)
        for (const blueprint of result.blueprints) {
            if (blueprint.error) {
                console.log(`  ${blueprint.blueprint}: could not be read: ${blueprint.error}`)
                continue
            }
            for (const tree of blueprint.trees) {
                const picked = Object.entries(tree.choices).map(([choice, option]) => `${choice}=${option}`).join(" ")
                const undeclared = (tree.undeclared?.length ? `, ${tree.undeclared.length} undeclared tf publishers` : "") + (tree.errors?.length ? `, ${tree.errors.length} modules not read` : "")
                const problems = tree.problems ?? {}
                const broken = (problems.multiple_paths?.length ?? 0) + (problems.extra_roots?.length ?? 0) + (problems.shared_edges?.length ?? 0)
                console.log(dim(`  ${blueprint.blueprint}${picked ? ` ${picked}` : ""}: ${tree.error ? `does not solidify: ${tree.error}` : `${tree.edges.length} edges${undeclared}${broken ? `, ${broken} tree problems` : ""}`}`))
            }
        }
        if (anyCut(result)) {
            console.log(dim("  (choices cut at the combination cap; the page says which)"))
        }
        if (options.open) {
            const opener = Deno.build.os === "darwin" ? "open" : "xdg-open"
            await new Deno.Command(opener, { args: [out], stdout: "null", stderr: "null" }).output()
        }
    })

function anyCut(result) {
    return result.blueprints.some((blueprint) => blueprint.cut)
}
