// Blueprints the PR adds or changes: read at the PR head, drawn, and checked for wiring mistakes the PR introduces.
import { toolsByName } from "../../registry.js"
import { ensureDownloaded } from "../../tool_store.js"
import $ from "jsr:@david/dax@0.42.0"
import { isTest } from "../context.js"

const registryPath = "dimos/robot/all_blueprints.py"
const entryPattern = /^\s*"([^"]+)":\s*"([\w.]+):(\w+)",?\s*$/

function registry(text) {
    const entries = new Map()
    for (const line of text.split("\n")) {
        const match = entryPattern.exec(line)
        if (match) {
            entries.set(match[1], { module: match[2], variable: match[3], file: `${match[2].replaceAll(".", "/")}.py` })
        }
    }
    return entries
}

export function wiringWarnings(graph) {
    const label = (id) => graph.modules[id]?.label ?? id
    const topics = new Map()
    for (const edge of graph.edges) {
        const topic = topics.get(edge.topic) ?? { type: edge.type, writers: [], readers: [] }
        topics.set(edge.topic, topic)
        ;(edge.direction === "out" ? topic.writers : topic.readers).push(edge.module)
    }
    const warnings = []
    for (const [name, topic] of topics) {
        // tf is one shared tree that many modules add frames to
        if (topic.writers.length > 1 && topic.type !== "TFMessage") {
            warnings.push({ kind: "topic_fighting", topic: name, message: `${name} is written by ${topic.writers.map(label).join(", ")}` })
        }
        if (topic.writers.length === 0 && !name.startsWith("_")) {
            warnings.push({ kind: "no_writer", topic: name, message: `${name} (${topic.type}) is read by ${topic.readers.map(label).join(", ")}, but nothing writes it` })
        }
    }
    const loose = (pick) => [...topics].filter(([name, topic]) => !name.startsWith("_") && pick(topic))
    for (const [output, outputTopic] of loose((topic) => topic.readers.length === 0)) {
        for (const [input, inputTopic] of loose((topic) => topic.writers.length === 0)) {
            if (outputTopic.type === inputTopic.type) {
                warnings.push({ kind: "misspelling", topic: input, message: `misspelling? ${output} (nothing reads it) and ${input} (nothing writes it) are both ${outputTopic.type}` })
            }
        }
    }
    for (const ref of graph.refs ?? []) {
        if (ref.error) {
            warnings.push({ kind: "bad_reference", topic: `${ref.module}.${ref.ref}`, message: `${label(ref.module)}.${ref.ref}: ${ref.error}` })
        } else if (!ref.target && !ref.outside && !ref.optional) {
            warnings.push({ kind: "unprovided_reference", topic: `${ref.module}.${ref.ref}`, message: `${label(ref.module)}.${ref.ref} needs a ${ref.spec}; nothing in the blueprint provides one` })
        }
    }
    return warnings
}

function markdownOf(name, graph, warnings) {
    const lines = [`### ${name}`, ""]
    for (const module of Object.values(graph.modules)) {
        const ins = module.inputs.map((stream) => `${stream.wire ?? stream.name}: ${stream.type}`).join(", ")
        const outs = module.outputs.map((stream) => `${stream.wire ?? stream.name}: ${stream.type}`).join(", ")
        lines.push(`- ${module.label}  in: ${ins || "-"}  out: ${outs || "-"}`)
    }
    if (warnings.length) {
        lines.push("", "Wiring warnings:", ...warnings.map((warning) => `- ${warning.new ? "" : "(already before this PR) "}${warning.message}`))
    }
    return lines.join("\n")
}

export default {
    id: "blueprints",
    title: "Blueprints added or changed, drawn and wiring-checked",
    tools: ["git"],
    async run(pr) {
        const before = registry(await pr.readBase(registryPath))
        const after = registry(pr.read(registryPath))
        const changedFiles = new Set(pr.files.filter((file) => !isTest(file.path)).map((file) => file.path))
        const added = [...after.keys()].filter((name) => !before.has(name))
        const removed = [...before.keys()].filter((name) => !after.has(name))
        const edited = [...after].filter(([name, entry]) => before.has(name) && changedFiles.has(entry.file)).map(([name]) => name)
        const checked = []
        const errors = []
        const flags = []
        // a dtk installed from its URL has no local tools/: fetch the script like every other dtk tool
        const graphScript = await ensureDownloaded(toolsByName.blueprint_graph)
        const pageTemplate = await (await fetch(new URL("../../graph/index.html", import.meta.url))).text()
        Deno.mkdirSync(`${pr.dir}/graphs`, { recursive: true })
        // the dimos checkout's environment, importing the given checkout's source first
        const readGraph = async (name, checkout) => {
            const result = await $`${pr.python()} ${graphScript} ${name}`.cwd(checkout).env({ PYTHONPATH: checkout }).quiet().noThrow()
            try {
                // libraries print banners on stdout (pygame) before the json line
                const graph = JSON.parse(result.stdout.split("\n").findLast((line) => line.startsWith("{")))
                if (!graph.unknown) {
                    return { graph }
                }
            } catch {
                // reported below
            }
            const stderr = result.stderr.trim().split("\n")
            return { error: stderr.findLast((line) => /^blueprint_graph:|Error|Exception|No module/.test(line)) ?? stderr.at(-1) }
        }
        for (const name of [...added, ...edited]) {
            const { graph, error } = await readGraph(name, pr.worktree)
            if (!graph) {
                errors.push(`${name}: could not be read at the PR head: ${error}`)
                continue
            }
            // a warning the blueprint already had before this PR is reported, but not flagged as the PR's doing
            let before = new Set()
            if (!added.includes(name)) {
                const old = await readGraph(name, await pr.baseWorktree())
                before = new Set((old.graph ? wiringWarnings(old.graph) : []).map((warning) => warning.message))
            }
            const warnings = wiringWarnings(graph).map((warning) => ({ ...warning, new: !before.has(warning.message) }))
            const html = `${pr.dir}/graphs/${name}.html`
            Deno.writeTextFileSync(html, pageTemplate.replace("/*GRAPH_DATA*/", () => JSON.stringify(graph).replaceAll("</", "<\\/")))
            checked.push({ name, added: added.includes(name), file: after.get(name).file, html, modules: Object.keys(graph.modules).length, warnings, markdown: markdownOf(name, graph, warnings) })
            for (const warning of warnings.filter((each) => each.new)) {
                flags.push({ key: `${name}:${warning.message}`, file: after.get(name).file, message: `${name}: ${warning.message}` })
            }
        }
        return {
            data: { added, removed, edited, blueprints: checked, errors },
            flags,
            skills: checked.length ? ["mod_info"] : [],
            exceptionRules: checked.some((each) => each.warnings.some((warning) => warning.new))
                ? ["Every wiring warning on a blueprint this PR adds or changes (two writers on a topic, an input nothing writes, an unprovided module reference) must be fixed, or be on the list with why it's intended."]
                : [],
        }
    },
}
