// Python parsing for checks: tree-sitter (deno-tree-sitter), parsed once per file.
import { createParser } from "https://deno.land/x/deno_tree_sitter@1.0.1.2/main/main.js"
import python from "https://esm.sh/gh/jeff-hykin/common_tree_sitter_languages@1.3.2.0/main/python.js"

let parser = null
const trees = new Map()

export async function parsePython(path, text) {
    parser ??= await createParser(python)
    const key = `${path}\0${text.length}`
    if (!trees.has(key)) {
        trees.set(key, parser.parse(text))
    }
    return trees.get(key)
}

/** Real children (deno-tree-sitter adds whitespace nodes). */
export const kids = (node) => node.children.filter((child) => child.type !== "whitespace" && child.type !== "comment")

/** Every node under `node` (itself included) whose type is in `types`. */
export function findAll(node, types) {
    const wanted = new Set(Array.isArray(types) ? types : [types])
    const found = []
    const visit = (current) => {
        if (wanted.has(current.type)) {
            found.push(current)
        }
        for (const child of current.children) {
            visit(child)
        }
    }
    visit(node)
    return found
}

/** 1-based line of a node's start. */
export const lineOf = (node) => node.startPosition.row + 1
export const endLineOf = (node) => node.endPosition.row + 1

/** The nearest ancestor of one of `types`. */
export function ancestor(node, types) {
    const wanted = new Set(Array.isArray(types) ? types : [types])
    let current = node.parent
    while (current) {
        if (wanted.has(current.type)) {
            return current
        }
        current = current.parent
    }
    return null
}

/** `class X(A, b.B)` → ["A", "B"] */
export function baseNames(classNode) {
    const argumentList = kids(classNode).find((child) => child.type === "argument_list")
    if (!argumentList) {
        return []
    }
    return kids(argumentList)
        .filter((child) => child.type === "identifier" || child.type === "attribute" || child.type === "subscript")
        .map((child) => child.text.replace(/\[.*$/s, "").split(".").pop())
}

export function nameOf(definition) {
    return kids(definition).find((child) => child.type === "identifier")?.text ?? "?"
}

/** The called function's last name: `time.sleep(...)` → "sleep" */
export function calleeName(call) {
    const callee = kids(call)[0]
    return callee ? callee.text.split(".").pop() : ""
}

/** Module-level `NAME = value` assignments: name → { line, value } */
export function topLevelAssignments(tree) {
    const found = new Map()
    for (const statement of kids(tree.rootNode)) {
        if (statement.type !== "expression_statement") {
            continue
        }
        const assignment = kids(statement)[0]
        if (assignment?.type !== "assignment") {
            continue
        }
        const [target, , value] = kids(assignment).filter((child) => child.type !== ":" && child.type !== "type")
        if (target?.type === "identifier" && value) {
            found.set(target.text, { line: lineOf(statement), value: value.text })
        }
    }
    return found
}

/** Names imported into the file: name → the module it came from */
export function importedNames(tree) {
    const found = new Map()
    for (const statement of findAll(tree.rootNode, "import_from_statement")) {
        const parts = kids(statement)
        const module = parts.find((child) => child.type === "dotted_name" || child.type === "relative_import")?.text ?? ""
        for (const name of parts.slice(2).filter((child) => child.type === "dotted_name" || child.type === "aliased_import")) {
            found.set(name.text.split(" as ").pop().trim(), module)
        }
    }
    return found
}
