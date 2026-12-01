// Trial: frame names written as string literals in logic instead of coming from config (frame_id, tf lookups).
import { isTest } from "../context.js"
import { ancestor, findAll, lineOf, nameOf, parsePython } from "../python_ast.js"

const frameName = /^(world|map|odom|base_link|base_footprint|body|sensor|lidar|imu|camera)$|_link$|_frame$|_optical$/

export default {
    id: "frame_names",
    title: "Hardcoded frame names (trial)",
    tools: ["git"],
    async run(pr) {
        const found = []
        for (const file of pr.files) {
            if (!file.path.endsWith(".py") || isTest(file.path) || file.status === "deleted" || !file.added.size || /(^|\/)constants\.py$/.test(file.path)) {
                continue
            }
            const tree = await parsePython(file.path, pr.read(file.path))
            for (const literal of findAll(tree.rootNode, "string")) {
                const value = literal.text.replace(/^[rbuf]*["']+|["']+$/g, "")
                if (!file.added.has(lineOf(literal)) || !frameName.test(value)) {
                    continue
                }
                const owner = ancestor(literal, "class_definition")
                if (owner && /Config$|Settings$|Params$/.test(nameOf(owner)) && !ancestor(literal, "function_definition")) {
                    continue
                }
                if (ancestor(literal, ["default_parameter", "typed_default_parameter"])) {
                    continue
                }
                found.push({ file: file.path, line: lineOf(literal), frame: value, code: pr.read(file.path).split("\n")[lineOf(literal) - 1].trim().slice(0, 100) })
            }
        }
        return {
            data: { found },
            flags: found.map((each) => ({
                key: `${each.file}:${each.code}`,
                file: each.file,
                line: each.line,
                message: `frame name "${each.frame}" hardcoded at ${each.file}:${each.line} (\`${each.code}\`): take it from the module's config (with this as the default) so other robots and namespaces work`,
            })),
        }
    },
}
