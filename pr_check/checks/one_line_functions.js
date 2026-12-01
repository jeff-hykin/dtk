// Python functions the PR adds whose whole body is one statement (a forwarding wrapper reviewers ask to inline); Rust one-liners are fine.
import { isTest } from "../context.js"
import { ancestor, baseNames, findAll, kids, lineOf, nameOf, parsePython } from "../python_ast.js"

// decorators that make a one-liner the right shape (a property, an interface method, an overload)
const shapeDecorators = /@(property|\w+\.setter|abstractmethod|overload|override|cached_property|staticmethod|classmethod|rpc|skill|pytest\.fixture|fixture)\b/

export default {
    id: "one_line_functions",
    title: "Functions with a one-line body",
    tools: ["git"],
    async run(pr) {
        const found = []
        for (const file of pr.files) {
            if (!file.path.endsWith(".py") || isTest(file.path) || file.status === "deleted" || !file.added.size) {
                continue
            }
            const tree = await parsePython(file.path, pr.read(file.path))
            for (const fn of findAll(tree.rootNode, "function_definition")) {
                const name = nameOf(fn)
                if (!file.added.has(lineOf(fn)) || name.startsWith("__")) {
                    continue
                }
                const decorated = fn.parent?.type === "decorated_definition" ? fn.parent.text.split("\ndef")[0] : ""
                if (shapeDecorators.test(decorated)) {
                    continue
                }
                const owner = ancestor(fn, "class_definition")
                if (owner && baseNames(owner).some((base) => /^(Protocol|Spec|ABC)$|Spec$/.test(base))) {
                    continue
                }
                const block = kids(fn).find((child) => child.type === "block")
                const statements = (block ? kids(block) : []).filter((statement, index) => !(index === 0 && statement.type === "expression_statement" && kids(statement)[0]?.type === "string"))
                // a with/if/for/try block is more than one line of logic, even as one statement
                const compound = /_statement$/.test(statements[0]?.type ?? "") && !["expression_statement", "return_statement"].includes(statements[0].type)
                if (statements.length !== 1 || compound || /^(pass|\.\.\.|raise NotImplementedError)/.test(statements[0].text.trim())) {
                    continue
                }
                found.push({ file: file.path, line: lineOf(fn), name, body: statements[0].text.trim().slice(0, 90) })
            }
        }
        return {
            data: { found },
            flags: found.map((each) => ({
                key: `${each.file}:${each.name}:${each.body}`,
                file: each.file,
                line: each.line,
                message: `${each.name}() at ${each.file}:${each.line} is one line (\`${each.body}\`): inline it at its callers unless the name says something the code doesn't`,
            })),
        }
    },
}
