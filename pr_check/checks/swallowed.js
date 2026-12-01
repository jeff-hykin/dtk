// Problems hidden instead of fixed: bare or broad excepts that do nothing, and new type-checker / linter suppressions.
import { isTest } from "../context.js"
import { findAll, kids, lineOf, parsePython } from "../python_ast.js"

const suppressions = /#\s*type:\s*ignore|#\s*noqa|#\s*pragma:\s*no cover|#\[allow\(|@ts-ignore|@ts-expect-error|eslint-disable|deno-lint-ignore/

export default {
    id: "swallowed",
    title: "Swallowed errors and new linter/type-checker suppressions",
    tools: ["git"],
    async run(pr) {
        const excepts = []
        const silenced = []
        for (const file of pr.files) {
            if (isTest(file.path) || file.status === "deleted") {
                continue
            }
            for (const [line, text] of file.added) {
                const match = suppressions.exec(text)
                if (match) {
                    silenced.push({ file: file.path, line, kind: match[0].replace(/\s+/g, " "), text: text.trim().slice(0, 100) })
                }
            }
            if (!file.path.endsWith(".py") || !file.added.size) {
                continue
            }
            const tree = await parsePython(file.path, pr.read(file.path))
            for (const clause of findAll(tree.rootNode, "except_clause")) {
                if (!file.added.has(lineOf(clause))) {
                    continue
                }
                const header = clause.text.split("\n")[0].trim()
                const block = kids(clause).find((child) => child.type === "block")
                const body = block ? kids(block).map((statement) => statement.text.trim()) : []
                const bare = /^except\s*:/.test(header)
                const broad = /^except\s*\(?\s*(Exception|BaseException)\b/.test(header)
                const silent = body.every((statement) => /^(pass|continue|\.\.\.|return( None)?)$/.test(statement))
                if (bare || (broad && silent)) {
                    excepts.push({ file: file.path, line: lineOf(clause), header, body: body.join("; ").slice(0, 60) })
                }
            }
        }
        return {
            data: { excepts, silenced },
            flags: [
                ...excepts.map((each) => ({
                    key: `except:${each.file}:${each.header}:${each.body}`,
                    file: each.file,
                    line: each.line,
                    message: `\`${each.header}\` at ${each.file}:${each.line} swallows the error${each.body ? ` (\`${each.body}\`)` : ""}: catch the specific exception and handle it, or let it raise`,
                })),
                ...silenced.map((each) => ({
                    key: `silenced:${each.file}:${each.text}`,
                    file: each.file,
                    line: each.line,
                    message: `\`${each.kind}\` added at ${each.file}:${each.line}: fix what it hides instead of silencing it`,
                })),
            ],
        }
    },
}
