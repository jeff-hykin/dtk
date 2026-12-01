// Unused code the PR adds: vulture for Python; for Rust, added private items whose name appears nowhere else in the repo.
import $ from "jsr:@david/dax@0.42.0"
import { isTest } from "../context.js"
import { ancestor, findAll, lineOf } from "../python_ast.js"
import { attributesOf, inRustTest, isPublic, isTraitImpl, parseRust, rustName } from "../rust_ast.js"

async function pythonDeadCode(pr) {
    const changed = pr.files.filter((file) => file.path.endsWith(".py") && !isTest(file.path) && file.status !== "deleted")
    if (!changed.length) {
        return []
    }
    const roots = [...new Set(changed.map((file) => file.path.split("/")[0]))]
    const result = await $`uvx vulture ${roots} --min-confidence 60 --exclude ${"*/test_*.py,*/tests/*,*/conftest.py"}`
        .cwd(pr.worktree).quiet().noThrow()
    if (result.code !== 0 && result.code !== 3 && !result.stdout) {
        throw new Error(`vulture failed: ${result.stderr.trim().slice(-300)}`)
    }
    const found = []
    for (const row of result.stdout.split("\n")) {
        const match = /^(.+?):(\d+): (.+) \((\d+)% confidence/.exec(row)
        const file = match && changed.find((each) => each.path === match[1])
        if (file?.added.has(Number(match[2]))) {
            found.push({ file: match[1], line: Number(match[2]), message: match[3], confidence: Number(match[4]) })
        }
    }
    return found
}

async function rustDeadCode(pr) {
    const found = []
    for (const file of pr.files) {
        if (!file.path.endsWith(".rs") || isTest(file.path) || file.status === "deleted" || !file.added.size) {
            continue
        }
        const tree = await parseRust(file.path, pr.read(file.path))
        for (const item of findAll(tree.rootNode, ["function_item", "const_item", "static_item", "struct_item", "enum_item"])) {
            const name = rustName(item)
            const impl = ancestor(item, "impl_item")
            // a trait's methods must exist, and macros like #[rpc_methods] call an impl's methods by name
            const exempt = isPublic(item) || name === "main" || name.startsWith("_") || isTraitImpl(impl) ||
                (impl && attributesOf(impl).some((attribute) => /rpc|method|export|bindgen|py/.test(attribute))) ||
                inRustTest(item) || attributesOf(item).some((attribute) => /no_mangle|export_name|wasm_bindgen|pyfunction|pymethods|derive|allow\(dead_code\)/.test(attribute))
            if (exempt || !file.added.has(lineOf(item))) {
                continue
            }
            const uses = await $`git -C ${pr.worktree} grep -wc ${name} -- ${"*.rs"}`.quiet().noThrow()
            const total = uses.stdout.split("\n").filter(Boolean).reduce((sum, row) => sum + Number(row.split(":").pop()), 0)
            if (total <= 1) {
                found.push({ file: file.path, line: lineOf(item), message: `unused ${item.type.replace("_item", "")} '${name}'`, confidence: 80 })
            }
        }
    }
    return found
}

export default {
    id: "dead_code",
    title: "Dead code added (vulture for Python, unreferenced private items for Rust)",
    tools: ["uvx", "git"],
    async run(pr) {
        const found = [...await pythonDeadCode(pr), ...await rustDeadCode(pr)]
        return {
            data: { found },
            flags: found.map((each) => ({
                key: `${each.file}:${each.message}`,
                file: each.file,
                line: each.line,
                message: `${each.message} at ${each.file}:${each.line} (${each.confidence}% sure): delete it, or if it's needed in a non-obvious way (pickling, called by name, FFI), put that on the exception list`,
            })),
        }
    },
}
