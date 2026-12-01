// Numbers written into non-test code that look like tuning values (timeouts, rates, thresholds, sizes) rather than
// coming from config or constants.py. Config classes' field defaults are where such values belong, so they're skipped.
import { isLockfile, isTest } from "../context.js"
import { ancestor, findAll, kids, lineOf, nameOf, parsePython } from "../python_ast.js"

const trivial = new Set(["0", "1", "2", "-1", "0.0", "1.0", "0.5", "10", "100", "1000", "1e3", "1e6", "1e9", "255", "256", "360", "180", "90"])
// where a number is a choice someone tuned, not a fact of the math
const tunedContexts = new Set(["assignment", "keyword_argument", "default_parameter", "typed_default_parameter", "comparison_operator", "argument_list"])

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
