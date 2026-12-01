// dimos modules this PR adds or edits (classes deriving a *Module base), so their topics can be checked and listed.
import { isTest } from "../context.js"
import { touchedLines } from "../context.js"
import { baseNames, endLineOf, findAll, kids, lineOf, nameOf, parsePython } from "../python_ast.js"

const moduleBase = /(^|[a-z])Module$|^ModuleBase$|^NativeModule$/

export default {
    id: "modules",
    title: "Modules added or edited",
    tools: ["git"],
    async run(pr) {
        const modules = []
        for (const file of pr.files) {
            if (!file.path.endsWith(".py") || isTest(file.path) || file.status === "deleted") {
                continue
            }
            const tree = await parsePython(file.path, pr.read(file.path))
            const touched = touchedLines(file)
            for (const classNode of findAll(tree.rootNode, "class_definition")) {
                const bases = baseNames(classNode)
                if (!bases.some((base) => moduleBase.test(base))) {
                    continue
                }
                const start = lineOf(classNode)
                const end = endLineOf(classNode)
                const changed = [...touched].filter((line) => line >= start && line <= end)
                if (!changed.length) {
                    continue
                }
                const streams = findAll(classNode, "type")
                    .map((annotation) => /^(In|Out|IO)\[(.+)\]$/.exec(annotation.text))
                    .filter(Boolean)
                    .map(([, direction, type]) => `${direction}[${type}]`)
                modules.push({
                    name: nameOf(classNode),
                    file: file.path,
                    line: start,
                    added: file.status === "added" || touched.has(start) && changed.length === end - start + 1,
                    bases,
                    changedLines: changed.length,
                    streamCount: streams.length,
                    inspect: `dtk mod_info ${nameOf(classNode)} --repo ${pr.worktree}`,
                })
            }
        }
        return {
            data: { modules },
            skills: modules.length ? ["mod_info"] : [],
            exceptionRules: modules.length
                ? [`Modules added or edited: ${modules.map((module) => `${module.name} (${module.added ? "added" : "edited"}, ${module.file}:${module.line})`).join(", ")}. The list must have a Modules block naming each one with its new or changed input and output topics and their types; a module missing from that block is "missing".`]
                : [],
        }
    },
}
