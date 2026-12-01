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

const rustChange = (path) => path.endsWith(".rs") || /(^|\/)Cargo\.(toml|lock)$/.test(path)

function crateOf(pr, path) {
    const parts = path.split("/").slice(0, -1)
    for (let depth = parts.length; depth >= 0; depth--) {
        const dir = parts.slice(0, depth).join("/")
        try {
            Deno.statSync(`${pr.worktree}/${dir ? `${dir}/` : ""}Cargo.toml`)
            return dir
        } catch {
            // keep walking up
        }
    }
    return null
}

/** rustc's dead_code warnings from the background cargo check (started here when missing or for an older head). */
async function cargoDeadCode(pr) {
    const changed = pr.files.filter((file) => rustChange(file.path) && file.status !== "deleted")
    if (!changed.length) {
        return null
    }
    // only Rust source changes can add dead code (a Cargo.toml pin bump can't)
    const crates = [...new Set(changed.filter((file) => file.path.endsWith(".rs")).map((file) => crateOf(pr, file.path)).filter((crate) => crate !== null))]
    if (!crates.length) {
        return null
    }
    const path = `${pr.dir}/rust_dead_code.json`
    let report = null
    try {
        report = JSON.parse(Deno.readTextFileSync(path))
    } catch {
        // not run yet
    }
    const running = report?.status === "running" && report.pid && (await $`kill -0 ${report.pid}`.quiet().noThrow()).code === 0
    if (report?.head === pr.head && (report.status === "done" || running)) {
        return { path, crates, report }
    }
    // its own session, so it outlives this run (a plain child dies with the caller's process group)
    const job = new Deno.Command("perl", {
        args: ["-MPOSIX", "-e", "POSIX::setsid(); exec @ARGV", Deno.execPath(), "run", "--allow-all", new URL("../rust_dead_code.js", import.meta.url).href, pr.dir, pr.worktree, pr.head, ...crates],
        stdin: "null", stdout: "null", stderr: "null",
    }).spawn()
    job.unref()
    return { path, crates, report: { head: pr.head, status: "started", crates: {} } }
}

export default {
    id: "dead_code",
    title: "Dead code added (vulture for Python; rustc via a background cargo check for Rust, a name search until it's done)",
    tools: ["uvx", "git", "cargo"],
    async run(pr) {
        const found = await pythonDeadCode(pr)
        const cargo = await cargoDeadCode(pr)
        const built = new Set(Object.entries(cargo?.report.crates ?? {}).filter(([, state]) => state === "built").map(([crate]) => crate))
        if (cargo?.report.status === "done") {
            const added = new Map(pr.files.map((file) => [file.path, file.added]))
            found.push(...cargo.report.found.filter((each) => added.get(each.file)?.has(each.line)).map((each) => ({ ...each, confidence: 100, source: "rustc" })))
        }
        // crates rustc hasn't checked (still building, or failed to build) fall back to the name search
        found.push(...(await rustDeadCode(pr)).filter((each) => ![...built].some((crate) => each.file.startsWith(crate ? `${crate}/` : ""))))
        const context = cargo && cargo.report.status !== "done"
            ? [`Rust dead-code check (cargo check, rustc's own warnings) is ${cargo.report.status} in the background for ${cargo.crates.join(", ") || "the root crate"}; results go to ${cargo.path}. Rerun \`dtk pr_check ${pr.meta.url} --checks dead_code\` once its status is "done" (Rust dead code below is a name search until then).`]
            : cargo
            ? [`Rust dead code comes from rustc (cargo check); the full report is ${cargo.path}.`]
            : []
        return {
            context,
            data: { found, rust: cargo ? { status: cargo.report.status, file: cargo.path, crates: cargo.report.crates } : null },
            flags: found.map((each) => ({
                key: `${each.file}:${each.message}`,
                file: each.file,
                line: each.line,
                message: `${each.message} at ${each.file}:${each.line} (${each.confidence}% sure): delete it, or if it's needed in a non-obvious way (pickling, called by name, FFI), put that on the exception list`,
            })),
        }
    },
}
