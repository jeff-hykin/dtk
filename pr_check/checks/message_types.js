// New stream message types, and the `seq` field carrying something other than a message counter.
import { isTest } from "../context.js"
import { findAll, kids, lineOf, nameOf, parsePython } from "../python_ast.js"

const counterLike = /seq|sequence|count|counter|index|idx|^\d+$|\+\s*1/i

export default {
    id: "message_types",
    title: "New message types, and seq used for other data",
    tools: ["git"],
    async run(pr) {
        const added = []
        const seqUses = []
        for (const file of pr.files) {
            if (!file.path.endsWith(".py") || isTest(file.path) || file.status === "deleted" || !file.added.size) {
                continue
            }
            const text = pr.read(file.path)
            const tree = await parsePython(file.path, text)
            for (const classNode of findAll(tree.rootNode, "class_definition")) {
                const isMessage = /^dimos\/msgs\//.test(file.path) || /msg_name\s*:\s*ClassVar/.test(classNode.text) || /\(\s*LCM\w+/.test(classNode.text.split("\n")[0])
                if (isMessage && file.added.has(lineOf(classNode))) {
                    added.push({ name: nameOf(classNode), file: file.path, line: lineOf(classNode) })
                }
            }
            for (const [line, code] of file.added) {
                if (/^dimos\/msgs\//.test(file.path)) {
                    continue
                }
                const set = /\bseq\s*=\s*([^,)]+)/.exec(code)
                const read = /\.seq\b/.exec(code)
                const copied = /\bseq\s*=\s*\w+\.seq\b/.test(code)
                if (set && !copied && !counterLike.test(set[1])) {
                    seqUses.push({ file: file.path, line, code: code.trim().slice(0, 100), how: "set" })
                } else if (read && !copied && !/seq\s*[<>=!]=?|[<>=!]=?\s*\w+\.seq/.test(code)) {
                    seqUses.push({ file: file.path, line, code: code.trim().slice(0, 100), how: "read" })
                }
            }
        }
        return {
            data: { added, seqUses },
            flags: seqUses.map((use) => ({
                key: `seq:${use.file}:${use.code}`,
                file: use.file,
                line: use.line,
                message: `seq ${use.how === "set" ? "set to" : "used as"} something other than a message counter at ${use.file}:${use.line} (\`${use.code}\`): seq only orders messages; carry other data (an id, a region, a count) in a proper field of a proper type`,
            })),
            skills: added.length || seqUses.length ? ["dimos_messages"] : [],
            context: added.length
                ? [`This PR adds message types: ${added.map((each) => `${each.name} (${each.file}:${each.line})`).join(", ")}. Read the dimos_messages skill: reuse an existing type when one fits, and every new type goes on the exception list with why none of the existing ones work.`]
                : [],
            exceptionRules: added.length ? [`New message types: ${added.map((each) => each.name).join(", ")}. Each one is listed with why no existing type fits; reusing a type by stuffing other data into its fields (seq, frame_id, header) is never allowed.`] : [],
        }
    },
}
