// Background job: rustc's own dead_code warnings (cargo check) for the crates a PR touches, written to <pr dir>/rust_dead_code.json.
// Usage: rust_dead_code.js <pr dir> <checkout> <head sha> <crate dir> [<crate dir> ...]   (pr_check's dead_code checker starts it)
import $ from "jsr:@david/dax@0.42.0"

const [dir, checkout, head, ...crates] = Deno.args
const out = `${dir}/rust_dead_code.json`
// a build dir per PR: a shared one got deleted under a running job when another PR's job finished
const targetDir = `${Deno.env.get("DTK_CACHE") ?? `${Deno.env.get("HOME")}/.cache/dtk`}/cargo_target/${dir.split("/").filter(Boolean).at(-1)}`
const report = { head, status: "running", pid: Deno.pid, started: new Date().toISOString(), targetDir, crates: {}, found: [] }
const save = () => Deno.writeTextFileSync(out, JSON.stringify(report, null, 1))
save()

function resolveInCheckout(crate, fileName) {
    if (fileName.startsWith("/")) {
        return fileName.startsWith(`${checkout}/`) ? fileName.slice(checkout.length + 1) : null
    }
    const parts = crate.split("/")
    for (let depth = parts.length; depth >= 0; depth--) {
        const candidate = [...parts.slice(0, depth), fileName].join("/").replace(/(^|\/)\.\//g, "$1")
        try {
            Deno.statSync(`${checkout}/${candidate}`)
            return candidate
        } catch {
            // try the next directory up
        }
    }
    return null
}

for (const crate of crates) {
    // a crate the PR moved or deleted has no folder in the checkout; cargo can't run there
    try {
        Deno.statSync(`${checkout}/${crate}/Cargo.toml`)
    } catch {
        report.crates[crate] = "missing"
        save()
        continue
    }
    const result = await $`cargo check --all-targets --message-format=json --manifest-path ${`${checkout}/${crate}/Cargo.toml`}`
        .env({ CARGO_TARGET_DIR: targetDir }).cwd(`${checkout}/${crate}`).quiet().noThrow()
    const warnings = []
    for (const line of result.stdout.split("\n")) {
        let message
        try {
            message = JSON.parse(line)
        } catch {
            continue
        }
        const code = message.message?.code?.code
        if (message.reason !== "compiler-message" || !["dead_code", "unused_imports", "unused_variables"].includes(code)) {
            continue
        }
        const span = message.message.spans.find((each) => each.is_primary) ?? message.message.spans[0]
        // spans are relative to the crate's workspace root, which may be above the crate
        const file = resolveInCheckout(crate, span.file_name)
        if (!file) {
            continue
        }
        warnings.push({ file, line: span.line_start, code, message: message.message.message })
    }
    report.crates[crate] = result.code === 0 ? "built" : `failed: ${result.stderr.trim().split("\n").filter((line) => /^error/.test(line)).slice(0, 3).join(" | ").slice(0, 300) || `exit ${result.code}`}`
    report.found.push(...warnings)
    save()
}
report.status = "done"
// the build folder is gigabytes per PR and the disk is shared: a next run starts cold (under a minute) rather than keep it
try {
    Deno.removeSync(targetDir, { recursive: true })
} catch (error) {
    // nothing built (every crate missing); anything else still finishes the report
    if (!(error instanceof Deno.errors.NotFound)) {
        report.cleanupError = String(error)
    }
}
report.finished = new Date().toISOString()
delete report.pid
save()
