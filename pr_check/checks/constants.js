// Tuning-looking numbers in added non-test code that aren't in config or constants.py (Config class defaults are fine).
import { isLockfile, isTest } from "../context.js"
import { ancestor, findAll, kids, lineOf, nameOf, parsePython } from "../python_ast.js"
import { inRustTest, parseRust, rustName } from "../rust_ast.js"

const trivial = new Set(["0", "1", "2", "-1", "0.0", "1.0", "0.5", "10", "100", "1000", "1024", "1e3", "1e6", "1e9", "255", "256", "360", "180", "90"])
// where a number is a choice someone tuned, not a fact of the math
const tunedContexts = new Set(["assignment", "keyword_argument", "default_parameter", "typed_default_parameter", "comparison_operator", "argument_list"])
const rustContexts = new Set(["const_item", "static_item", "let_declaration", "arguments", "assignment_expression", "field_initializer"])
const rustComparison = /^(<|>|<=|>=|==|!=)$/

// Rust: climb through arithmetic (`56 * 1024 * 1024`) to where the number is used
function rustUse(number) {
    let node = number.parent?.type === "unary_expression" ? number.parent : number
    while (node.parent?.type === "binary_expression" && !kids(node.parent).some((child) => rustComparison.test(child.type))) {
        node = node.parent
    }
    const parent = node.parent
    if (parent?.type === "binary_expression") {
        return "comparison"
    }
    return rustContexts.has(parent?.type) ? parent.type : null
}

export default {
    id: "constants",
    title: "Possible hardcoded constants (not in constants.py or config)",
    tools: ["git"],
    async run(pr) {
        const found = []
        for (const file of pr.files) {
            if (!file.path.endsWith(".py") || isTest(file.path) || isLockfile(file.path) || file.status === "deleted" || /(^|\/)constants\.py$/.test(file.path)) {
                continue
            }
            const tree = await parsePython(file.path, pr.read(file.path))
            for (const number of findAll(tree.rootNode, ["integer", "float"])) {
                const line = lineOf(number)
                if (!file.added.has(line) || trivial.has(number.text.replace(/_/g, ""))) {
                    continue
                }
                const parent = number.parent?.type === "unary_operator" ? number.parent.parent : number.parent
                if (!parent || !tunedContexts.has(parent.type) || ancestor(number, "subscript")) {
                    continue
                }
                const owner = ancestor(number, "class_definition")
                if (owner && /Config$|Settings$|Params$/.test(nameOf(owner)) && !ancestor(number, "function_definition")) {
                    continue
                }
                const statement = file.added.get(line).trim()
                found.push({ file: file.path, line, number: number.text, code: statement.slice(0, 100) })
            }
        }
        for (const file of pr.files) {
            if (!file.path.endsWith(".rs") || isTest(file.path) || file.status === "deleted" || !file.added.size || /(^|\/)constants\.rs$/.test(file.path)) {
                continue
            }
            const tree = await parseRust(file.path, pr.read(file.path))
            for (const number of findAll(tree.rootNode, ["integer_literal", "float_literal"])) {
                const line = lineOf(number)
                const value = number.text.replace(/_/g, "").replace(/(u|i|f)(8|16|32|64|128|size)$/, "")
                if (!file.added.has(line) || trivial.has(value) || !rustUse(number) || ancestor(number, "index_expression") || inRustTest(number)) {
                    continue
                }
                const impl = ancestor(number, "impl_item")
                if (impl && /Config|Settings|Params/.test(rustName(impl)) && /Default/.test(impl.text.split("{")[0])) {
                    continue
                }
                found.push({ file: file.path, line, number: number.text, code: file.added.get(line).trim().slice(0, 100) })
            }
        }
        // one flag per line: `56 * 1024 * 1024` is one value
        const perLine = [...new Map(found.map((each) => [`${each.file}:${each.line}`, each])).values()]
        found.length = 0
        found.push(...perLine)
        return {
            data: { count: found.length, found },
            flags: found.map((each) => ({
                key: `${each.file}:${each.code}`,
                file: each.file,
                line: each.line,
                message: `hardcoded ${each.number} at ${each.file}:${each.line} \`${each.code}\`: make it a config field (with why someone would change it) or derive it; a true constant goes in constants.py`,
            })),
            exceptionRules: found.length
                ? ["Every hardcoded number this tool flags that the author kept (not moved to config, derived, or put in constants.py) goes on the list with why it can't be a setting."]
                : [],
        }
    },
}
