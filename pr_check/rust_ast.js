// Rust parsing for checks: tree-sitter, parsed once per file; the generic tree helpers are in python_ast.js.
import { createParser } from "https://deno.land/x/deno_tree_sitter@1.0.1.2/main/main.js"
import rust from "https://esm.sh/gh/jeff-hykin/common_tree_sitter_languages@1.3.2.0/main/rust.js"
import { kids } from "./python_ast.js"

let parser = null
const trees = new Map()

export async function parseRust(path, text) {
    parser ??= await createParser(rust)
    const key = `${path}\0${text.length}`
    if (!trees.has(key)) {
        trees.set(key, parser.parse(text))
    }
    return trees.get(key)
}

/** The attributes (`#[...]`) written right before an item. */
export function attributesOf(item) {
    const siblings = kids(item.parent ?? { children: [] })
    const found = []
    // node objects are rebuilt on each access, so find the item by position
    const at = siblings.findIndex((sibling) => sibling.startIndex === item.startIndex && sibling.type === item.type)
    for (let index = at - 1; index >= 0 && siblings[index].type === "attribute_item"; index--) {
        found.push(siblings[index].text)
    }
    return found
}

/** Inside a `#[cfg(test)]` module or a `#[test]` function. */
export function inRustTest(node) {
    for (let current = node; current; current = current.parent) {
        if (["mod_item", "function_item"].includes(current.type) && attributesOf(current).some((attribute) => /cfg\(test\)|\btest\b/.test(attribute))) {
            return true
        }
    }
    return false
}

export const isRustTestFunction = (fn) => attributesOf(fn).some((attribute) => /\btest\b/.test(attribute))

/** `impl Trait for Type` (a trait's methods have to exist; they aren't free to inline or remove). */
export const isTraitImpl = (impl) => impl?.type === "impl_item" && kids(impl).some((child) => child.type === "for")

export const rustName = (item) => kids(item).find((child) => ["identifier", "type_identifier"].includes(child.type))?.text ?? "?"

export const isPublic = (item) => kids(item).some((child) => child.type === "visibility_modifier")

/** The called function's last name: `tokio::time::sleep(...)` / `rx.recv_timeout(...)` → its last segment */
export function rustCallee(call) {
    const callee = kids(call)[0]
    return callee ? callee.text.split(/::|\./).pop() : ""
}
